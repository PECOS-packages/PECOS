# Copyright 2026 The PECOS Developers
# Licensed under the Apache License, Version 2.0.
# ruff: noqa: INP001 -- standalone verification driver, not a package
"""Run the dense Verus driver with the actual Clifford command bodies.

Verus runs without Cargo and cannot load the generic simulator, SmallVec,
or the external gate types. This adapter is part of the trusted boundary.
Keep method calls, operands, and their order in Rust. Substitute only the
specific idioms below. For adaptive DAGs, pin the wrapper's metadata
mapping and inject invariants into the indexed loops over the same order.
Review the substitutions when the public API changes.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import verify_syndrome

if TYPE_CHECKING:
    from collections.abc import Iterator

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"


def _source(name: str) -> str:
    return (SRC / name).read_text(encoding="utf-8")


def _unique(text: str, pattern: str) -> str:
    matches = list(re.finditer(pattern, text, re.M | re.S))
    if len(matches) != 1:
        msg = f"Expected one match for {pattern!r}, found {len(matches)}"
        raise ValueError(msg)
    return matches[0].group(1)


def _check_measurement() -> None:
    # Machine::measure takes the next u32 from a tape. Pin the production
    # sign test, the branch which consumes it, and the order of results.
    rng = (HERE.parents[1] / "pecos-random/src/rng_ext.rs").read_text(encoding="utf-8")
    draw = _unique(rng, r"^    fn coin_flip\(&mut self\) -> bool \{(.*?)^    \}")
    if re.sub(r"//[^\n]*", "", draw).strip() != "(self.next_u32() as i32) < 0":
        msg = "Review coin_flip and the Verus draw specialization"
        raise ValueError(msg)

    # _check_wrappers checks the ordinary read and both branch bodies.
    # A forced read must use the same mask and ignore its argument on a fixed site.
    forced = _unique(_source("dense_stab.rs"), r"^    pub fn mz_forced\([^\n]+\{(.*?)^    \}")
    if _compact(forced) != _compact(
        "self.check_qubit(qubit); self.deterministic_meas(qubit)"
        ".unwrap_or_else(|| self.nondeterministic_meas(qubit, forced_outcome))",
    ):
        msg = "Review DenseStab::mz_forced"
        raise ValueError(msg)


def _check_adapters() -> None:
    # Text extraction does not evaluate Rust attributes. A release-only
    # alternative with different visibility could evade a signature match.
    # Allow test modules and the three DenseStab test setup helpers.
    for name in (
        "dense_stab.rs",
        "dense_stab/frame.rs",
        "dense_stab/frame/product.rs",
        "dense_stab/frame/product/syndrome.rs",
        "dense_stab/noisy.rs",
        "circuit_executor.rs",
        "circuit_executor/adaptive.rs",
    ):
        code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", _source(name), flags=re.S)
        code = re.sub(r"#\[cfg\(test\)\]\s*(?=mod \w+\s*[;{])", "", code)
        if name == "dense_stab.rs":
            code = re.sub(r"#\[cfg\(test\)\]\s*(?=fn set_(?:bit_row|bit_col|sign)\()", "", code)
        if re.search(r"#\s*!?\s*\[\s*cfg(?:_attr)?\b", code):
            msg = f"Review conditional compilation in {name}"
            raise ValueError(msg)

    _check_measurement()
    # These iterator and capacity idioms have indexed equivalents in Rust.
    # Reject changes here even when the new signature would still match.
    executor = _source("circuit_executor.rs")
    flat = _unique(executor, r"^fn flat_to_pairs\([^\n]+\{(.*?)^\}")
    capacity = _unique(executor, r"^fn check_gate_capacity\([^\n]+\{(.*?)^\}")
    fixed = _unique(_source("quantum_simulator.rs"), r"^    fn qubit_capacity\([^\n]+\{(.*?)^    \}")
    dense = _unique(_source("dense_stab.rs"), r"QuantumSimulator for DenseStab<R> \{(.*?)^\}")
    if "".join(flat.split()) != "qubits.as_chunks::<2>().0.iter().map(|pair|(pair[0],pair[1])).collect()":
        msg = "Review flat_to_pairs"
        raise ValueError(msg)
    if not re.fullmatch(
        r"\s*for qubit in &gate.qubits \{\s*if qubit.index\(\) >= capacity \{\s*"
        r'return Err\(format!\(\s*"[^"]*",\s*gate\.gate_type,\s*qubit\.index\(\),\s*'
        r"crate::qubit_validation::qubit_index_remedy\(qubit\.index\(\), capacity\)\s*"
        r"\)\);\s*\}\s*\}\s*Ok\(\(\)\)\s*",
        capacity,
    ):
        msg = "Review check_gate_capacity"
        raise ValueError(msg)
    if fixed.strip() != "Some(self.num_qubits())" or "qubit_capacity" in dense:
        msg = "Review fixed register capacity"
        raise ValueError(msg)
    # The proof assumes that these checks return for operands inside the
    # register and leave the simulator alone.
    for name, signature, expected in [
        (
            "qubit_validation.rs",
            "pub fn check_qubit(index: usize, num_qubits: usize, simulator: &str)",
            "if index >= num_qubits { reject_qubit(index, num_qubits, simulator); }",
        ),
        (
            "qubit_validation.rs",
            "pub fn check_qubits(qubits: &[QubitId], num_qubits: usize, simulator: &str)",
            "for qubit in qubits { check_qubit(qubit.index(), num_qubits, simulator); }",
        ),
        (
            "clifford_gateable.rs",
            "pub(crate) fn validate_distinct_pairs(pairs: &[(QubitId, QubitId)], gate: &str)",
            "validate_pairs(pairs, gate, |_, _| {});",
        ),
        (
            "clifford_gateable.rs",
            "fn validate_distinct_operands(a: QubitId, b: QubitId, gate: &str, element: &str)",
            (
                'assert_ne!(a, b, "{gate} requires distinct qubits; repeated qubit {} appears twice in a {element}",'
                "a.index());"
            ),
        ),
        (
            "clifford_gateable.rs",
            (
                "pub(crate) fn validate_pairs(\n    pairs: &[(QubitId, QubitId)],\n    gate: &str,\n"
                "    check_bounds: impl Fn(usize, usize),\n)"
            ),
            (
                'for &(a, b) in pairs { validate_distinct_operands(a, b, gate, "pair");'
                "check_bounds(a.index(), b.index()); }"
            ),
        ),
        (
            "dense_stab.rs",
            "    fn check_qubit(&self, qubit: usize)",
            'crate::qubit_validation::check_qubit(qubit, self.num_qubits, "DenseStab");',
        ),
    ]:
        source = _source(name)
        indent = " " * (len(signature) - len(signature.lstrip()))
        body = _unique(source, rf"^{re.escape(signature)} \{{\n(.*?)^{indent}\}}")
        # A second definition would be a conditional alternative. So would an
        # import, but only where an attribute removes the checked definition.
        code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
        visibility, function = re.match(r"\s*(.*?)fn (\w+)", signature).groups()
        before, *after = re.split(rf"\bfn\s+(?:r#)?{function}\b", code)
        prefix = _compact(re.split(r"[;{}]", before)[-1]).removeprefix("#[inline]")
        if len(after) != 1 or prefix != _compact(visibility) or _compact(body) != _compact(expected):
            msg = f"Review {signature}"
            raise ValueError(msg)
    _check_wrappers()


def _compact(text: str) -> str:
    return "".join(re.sub(r"//[^\n]*", "", text).split())


def _check_register_wrappers(source: str, circuit: str) -> None:
    # Machine operates on both generator tables at once. DenseStab passes
    # each table separately for H and CX. Check the same field order on
    # both sides, including CX's separate paths for one and many pairs.
    tables = ("stab", "destab")
    planes = {
        table: ", ".join(f"&mut self.{table}_{field}" for field in ("row_x", "row_z", "col_x", "col_z"))
        for table in tables
    }

    def layout(sign_ref: str) -> str:
        return ", ".join(f"{planes[t]}, {sign_ref}self.{t}_signs_minus, {sign_ref}self.{t}_signs_i" for t in tables)

    mutable = layout("&mut ")
    cx_layout = layout("&")
    for call, args in [
        ("initial::reset", f"self.num_qubits, self.words_per_col, {mutable}"),
        ("check_both_h", f"self.num_qubits, qubits, {mutable}"),
        ("batch::check_batch", f"self.num_qubits, self.words_per_col, pairs, {cx_layout}"),
    ]:
        if _compact(_unique(circuit, rf"{call}\((.*?)\);")) != _compact(args):
            msg = f"Review Machine's {call} wiring"
            raise ValueError(msg)

    h_calls = "".join(f"h::batch({planes[t]}, &mut self.{t}_signs_minus, self.num_qubits, qubits,);" for t in tables)
    widths = "let words_per_row = self.words_per_row; let words_per_col = self.words_per_col;"
    cx_calls = [f"Self::apply_cx_to_gens({planes[t]}, words_per_row, words_per_col, control, target,);" for t in tables]
    passes = "".join(
        "for &(control_q, target_q) in pairs {"
        "let control = control_q.index(); let target = target_q.index();" + call + "}"
        for call in cx_calls
    )
    # Include parameter order for helpers with interchangeable argument types.
    for signature, expected in [
        ("reset(&mut self) -> &mut Self", "self.init_state(); self"),
        ("init_state(&mut self)", f"initialize::initialize(self.num_qubits, self.words_per_row, {mutable},);"),
        (
            "h(&mut self, qubits: &[QubitId]) -> &mut Self",
            "match qubits { [q] => self.apply_h_batch(std::slice::from_ref(q)),"
            "[a, b] => self.apply_h_batch(&[*a, *b]), _ => self.apply_h_batch(qubits), } self",
        ),
        (
            "apply_h_batch(&mut self, qubits: &[QubitId])",
            "for &q in qubits { self.check_qubit(q.index()); } unsafe {" + h_calls + "}",
        ),
        (
            "cx(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self",
            'crate::clifford_gateable::validate_pairs(pairs, "CX", |a, b| self.check_qubit(a.max(b)));'
            f"if pairs.len() > 1 {{ {widths} {passes} }} else {{"
            "for &(control_q, target_q) in pairs { self.apply_cx(control_q.index(), target_q.index()); } } self",
        ),
        ("apply_cx(&mut self, control: usize, target: usize)", widths + "".join(cx_calls)),
        (
            "apply_cx_to_gens(row_x: &mut [u64], row_z: &mut [u64], col_x: &mut [u64], col_z: &mut [u64],"
            "words_per_row: usize, words_per_col: usize, control: usize, target: usize,)",
            "unsafe { cx::apply(row_x, row_z, col_x, col_z, words_per_row, words_per_col, control, target,); }",
        ),
    ]:
        name = signature.split("(", 1)[0]
        actual = _unique(source, rf"^    fn ({name}\(.*?^    \}})")
        if _compact(actual) != _compact(f"{signature} {{ {expected} }}"):
            msg = f"Review DenseStab::{name} and the Verus register specialization"
            raise ValueError(msg)


def _check_wrappers() -> None:
    # dense_circuit.rs models these DenseStab bodies by hand. A change here
    # must be compared with Machine before the pin is updated.
    source = _source("dense_stab.rs")
    for name, expected in [
        ("apply_single", "for &q in qubits { self.apply_phase(q.index(), q.index(), op); } self"),
        (
            "cz",
            (
                'crate::clifford_gateable::validate_pairs(pairs, "CZ", |a, b| self.check_qubit(a.max(b)));'
                "for &(a, b) in pairs { self.apply_phase(a.index(), b.index(), phase::Kind::Cz); } self"
            ),
        ),
        (
            "mz",
            (
                "let mut results = Vec::with_capacity(qubits.len());"
                "for &q in qubits { let qubit = q.index(); self.check_qubit(qubit);"
                "results.push(self.sample_z(qubit)); } results"
            ),
        ),
        (
            "sample_z",
            (
                "self.deterministic_meas(qubit).unwrap_or_else(|| {"
                "let outcome = self.rng.coin_flip(); self.nondeterministic_meas(qubit, outcome) })"
            ),
        ),
        (
            "nondeterministic_meas",
            (
                "let pivot = self.measurement_pivot(qubit); self.collapse_at(qubit, pivot, outcome);"
                "MeasurementResult {outcome, is_deterministic: false,}"
            ),
        ),
        (
            "deterministic_meas",
            (
                "let selected = mz_scan::fixed_mask("
                "&self.stab_col_x, &self.destab_col_x, self.words_per_col, qubit,)?;"
                "let outcome = mz::single_sign(selected, &self.stab_signs_minus).unwrap_or_else(|| {"
                "self.scratch_row.fill(0);"
                "fixed::product_sign(selected, &self.stab_signs_minus, &self.stab_signs_i,"
                "&self.stab_row_x, &self.stab_row_z, &mut self.scratch_row,) });"
                "Some(MeasurementResult { outcome, is_deterministic: true, })"
            ),
        ),
    ]:
        if _compact(_unique(source, rf"^    fn {name}\([^\n]+\{{(.*?)^    \}}")) != _compact(expected):
            msg = f"Review {name}"
            raise ValueError(msg)
    # The model must pass the same fields in the same order. It has one
    # common width for rows and columns.
    circuit = (HERE / "dense_circuit.rs").read_text(encoding="utf-8")
    _check_register_wrappers(source, circuit)
    model = _compact(_unique(circuit, r"phase_kernel::both\((.*?)\);"))
    body = _compact(_unique(source, r"^    fn apply_phase\([^\n]+\{(.*?)^    \}"))
    fields = model.replace("self.words_per_col", "self.words_per_row", 1)
    if body != f"self.check_qubit(q.max(t));unsafe{{phase::both({fields},);}}":
        msg = "Review apply_phase"
        raise ValueError(msg)
    model = _compact(_unique(circuit, r"let repeat = check_measurement\((.*?)\);"))
    body = _compact(_unique(source, r"^    fn collapse_at\([^\n]+\{(.*?)^    \}"))
    fields = model.replace("n,w,q,", "self.num_qubits,self.words_per_col,qubit,pivot,", 1)
    if body != f"collapse::apply({fields},);":
        msg = "Review collapse_at"
        raise ValueError(msg)


def _method_names(block: str) -> list[str]:
    code = re.sub(r"//[^\n]*", "", block)
    names = re.findall(r"^    fn (\w+)\(", code, re.M)
    if names != re.findall(r"\bfn\s+(\w+)", code) or len(names) != len(set(names)):
        msg = "Review method signatures"
        raise ValueError(msg)
    return names


def _methods() -> Iterator[str]:
    trait = _unique(_source("clifford_gateable.rs"), r"^pub trait CliffordGateable: QuantumSimulator \{(.*?)^\}")
    dense = _unique(_source("dense_stab.rs"), r"CliffordGateable for DenseStab<R> \{(.*?)^\}")
    if re.search(r"#\s*\[\s*cfg", trait + dense):
        msg = "Review conditional methods"
        raise ValueError(msg)
    # These methods have checked kernel callers. Every other override and
    # default must appear in the specialization, including the sign of S.
    primitives = {"h", "cx", "cz", "mz"}
    overrides = set(_method_names(dense))
    if overrides != primitives | {"validate_qubits", "x", "y", "z", "sz", "szdg"}:
        msg = f"Review DenseStab overrides: {overrides}"
        raise ValueError(msg)
    # DenseStab inherits the default permission to branch on absolute readouts.
    feedback = _unique(trait, r"^    fn supports_measurement_feedback\(&self\) -> bool \{(.*?)^    \}")
    if feedback.strip() != "true":
        msg = "Review the DenseStab measurement feedback capability"
        raise ValueError(msg)
    # The hook may only reject operands that the preconditions below exclude.
    if _unique(dense, r"^    fn validate_qubits\(&self, qubits: &\[QubitId\]\) \{(.*?)^    \}").strip() != (
        'crate::qubit_validation::check_qubits(qubits, self.num_qubits, "DenseStab");'
    ):
        msg = "Review bounds hook"
        raise ValueError(msg)
    if _unique(
        trait,
        r"^    fn apply_global_phase\(&mut self, _phase: Angle64, qubits: &\[QubitId\]\) -> &mut Self \{\n(.*?)^    \}",
    ).split() != [
        "self.validate_qubits(qubits);",
        "self",
    ]:
        msg = "Review global phase hook"
        raise ValueError(msg)
    yield "use phase_kernel as phase;\nverus! {\nimpl Machine {"
    # Also specialize the five defaults shadowed by direct kernels.
    # Their internal calls use defaults recursively down to H, SZ and CX.
    defaults = overrides - {"h", "sz", "cx", "mz", "validate_qubits"}
    skipped = primitives | {"validate_qubits", "apply_global_phase", "supports_measurement_feedback"}
    methods = [(name, False) for name in _method_names(trait) if name not in skipped]
    methods.extend((name, True) for name in sorted(defaults))
    for method, use_default in methods:
        signature, body = _unique(
            dense if method in overrides and not use_default else trait,
            rf"^    fn {method}\(&mut self, ([^\n]+? \{{\n.*?)^    \}}",
        ).split(" {\n", 1)
        name = f"default_{method}" if use_default else method
        if use_default:
            for other in sorted(defaults):
                body = body.replace(f".{other}(", f".default_{other}(")
        args, result = signature.split(") -> ")
        if args == "qubits: &[QubitId]":
            requires = "sites_ok(qubits@, old(self).num_qubits as int)"
        elif args == "pairs: &[(QubitId, QubitId)]":
            requires = "pairs_ok(pairs@, old(self).num_qubits as int)"
        else:
            raise ValueError(signature)
        if result == "&mut Self":
            ensures = "preserves(*old(self), *out), *final(self) == *final(out)"
        elif result == "Vec<MeasurementResult>":
            ensures = "preserves(*old(self), *final(self)), out.len() == qubits.len()"
        else:
            raise ValueError(signature)
        if result == "&mut Self" and name not in {"px", "pnx", "py", "pny", "pz", "pnz"}:
            operand = args.split(":")[0]
            ensures += f", out.eighths@ == old(self).eighths@ + unitary::turns::{name}() * {operand}.len()"
            ensures += f", actions(out.history@) == plan::{name}(actions(old(self).history@), {operand}@)"
        if name == "pz":
            ensures += ", plan::prepared(actions(old(self).history@), qubits@, actions(out.history@), false)"
        if name in {"sz", "szdg", "sx", "sxdg"}:
            ensures += ", out.choices@ == old(self).choices@"
        if name in {"mx", "my"}:
            ensures += ", sampled(old(self).choices@, final(self).choices@, out@)"
        if name in {"mpz", "mx", "my"}:
            ensures += f", actions(final(self).history@) == plan::{name}(actions(old(self).history@), qubits@, out@)"
            # A batched H emits one frame. SX emits H, one S per site, then H.
            shift = {"mpz": "", "mx": " + 1", "my": " + qubits@.len() + 2"}[name]
            offset = "old(self).history@.len() as int" + shift
            ensures += f", reports(final(self).history@, {offset}, qubits@, out@)"
            body = body.replace(
                "let results = self.mz(qubits);",
                "let results = self.mz(qubits);\n        let ghost after_read = self.history@;",
            )
            body = body.replace(
                "        results\n",
                f"""        proof {{
            keep_reports(after_read, self.history@, {offset}, qubits@, results@);
        }}
        results
""",
            )
        body = _adapt_default(body)
        yield f"""    fn {name}(&mut self, {args}) -> (out: {result})
        requires old(self).ready(), {requires},
        ensures {ensures},
    {{
{body}    }}"""
    yield "}\n}"


def _adapt_default(body: str) -> str:
    # Operands already satisfy the public preconditions, so the bounds hook
    # checked above returns. The projective DenseStab backend inherits the
    # no-op global phase hook.
    body = body.replace("        self.validate_qubits(qubits);\n", "")
    body = re.sub(r'        crate::clifford_gateable::validate_distinct_pairs\(pairs, "[A-Z0-9]+"\);\n', "", body)
    body = body.replace(
        """        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
""",
        "",
    )
    # Preserve phase requests in ghost state for exact matrix equality.
    for scalar, eighths in [
        ("Angle64::HALF_TURN", 4),
        ("Angle64::QUARTER_TURN", 2),
        ("-Angle64::QUARTER_TURN", -2),
        ("Angle64::QUARTER_TURN / 2u64", 1),
        ("-(Angle64::QUARTER_TURN / 2u64)", -1),
    ]:
        body = body.replace(f".apply_global_phase({scalar}, qubits)", f".track_phase({eighths}, qubits)")
    for pattern, helper in [
        ("pairs.iter().map(|&(q1, _)| q1).collect()", "side(pairs, false, self.num_qubits)"),
        ("pairs.iter().map(|&(_, q2)| q2).collect()", "side(pairs, true, self.num_qubits)"),
        ("pairs.iter().map(|&(a, b)| (b, a)).collect()", "reverse(pairs, self.num_qubits)"),
        (
            """qubits
            .iter()
            .zip(results.iter())
            .filter(|(_, r)| r.outcome)
            .map(|(&q, _)| q)
            .collect()""",
            "select(qubits, &results, self.num_qubits)",
        ),
    ]:
        body = body.replace(pattern, helper)
    return body.replace(": QubitBuf =", " =").replace(": PairBuf =", " =")


def _gate_types() -> str:
    tags = _unique(_source("../../pecos-core/src/gate_type.rs"), r"^pub enum GateType \{(.*?)^\}")
    # No serialization in the simulator. Retain the variant names.
    tags = re.sub(r"//[^\n]*", "", tags)
    tags = re.sub(r" = (?:0b[01]+|[0-9]+),", ",", tags)
    return "verus! { #[derive(Clone, Copy)] enum GateType {" + tags + "} }"


def _errors(body: str) -> str:
    # Diagnostics do not change the state or result category.
    return re.sub(r'Err\(format!\(\s*"[^"]*"\s*\)\)', "Err(())", body)


def _rotation_dispatch() -> Iterator[str]:
    for kind, arg, arg_type, check in [
        ("single", "qubits", "QubitId", "sites_ok"),
        ("two", "pairs", "Pair", "pairs_ok"),
    ]:
        name = f"dispatch_{kind}_qubit_clifford"
        admits = "one" if kind == "single" else "pair_step"
        operands = "qubits@, Seq::empty()" if kind == "single" else "Seq::empty(), pairs@"
        body = _unique(_source("clifford_rotation.rs"), rf"^fn {name}<[^{{]+?\{{(.*?)^\}}")
        yield f"""fn {name}(sim: &mut Machine, gate: GateType, {arg}: &[{arg_type}]) -> (res: Result<(), ()>)
    requires old(sim).ready(), {check}({arg}@, old(sim).num_qubits as int),
    ensures
        preserves(*old(sim), *final(sim)), res.is_err() ==> *final(sim) == *old(sim),
        res.is_ok() == {admits}(Component::Named(gate)),
        res.is_ok() ==> scheduled(gate, {operands}, actions(old(sim).history@), actions(final(sim).history@)),
{{{_errors(body)}}}
"""


def _command_dispatch() -> str:
    body = _unique(_source("circuit_executor.rs"), r"^fn dispatch_gate_command<[^{}]+\{(.*?)^\}")
    body = _errors(body).replace("other @ (GateType::T", "_other @ (GateType::T")
    body = body.replace("        other =>", "        _other =>")
    body = body.replace("flat_to_pairs(qubits)", "flat_to_pairs(qubits, sim.num_qubits)")
    body = body.replace("measurements.extend(", "extend(measurements, ")
    body = body.replace(
        "sim.pz(qubits);\n            sim.h(qubits);",
        "sim.pz(qubits);\n            proof { plan::plus(actions(old(sim).history@), qubits@, actions(sim.history@)); }"
        "\n            sim.h(qubits);",
    )
    # Each symbolic angle carries the named result of simplification for
    # this component. For RXY1Q, the result depends on both raw angles.
    for axis in "xyz":
        body = body.replace(f"sim.try_r{axis}(gate.angles[0],", "sim.single(gate.angles[0].forward,")
        body = body.replace(f"sim.try_r{axis}{axis}(gate.angles[0],", "sim.two(gate.angles[0].forward,")
    body = body.replace("sim.try_rxy1q(gate.angles[0], gate.angles[1],", "sim.single(gate.angles[0].forward,")
    # Split the common Ok return across arms so the SMT solver need
    # not merge all possible mutable borrows at one program point.
    arms, rest = body.split("        // `try_apply_any_gate`")
    if not rest.rstrip().endswith("    }\n    Ok(())"):
        msg = "Review dispatch return"
        raise ValueError(msg)
    rest = rest.rsplit("    Ok(())", 1)[0]
    arms = arms.replace("GateType::Idle => {}", "GateType::Idle => {\n        }")
    finish = "\n            proof { recover_prefix(*old(sim), *sim); }\n            return Ok(());\n        }"
    body = re.sub(r"\n        }(?=\n)", finish, arms) + "        // `try_apply_any_gate`" + rest
    return """#[verifier::spinoff_prover]
fn dispatch_gate_command(
    sim: &mut Machine, gate: &Command, measurements: &mut Vec<MeasurementResult>,
) -> (res: Result<(), ()>)
    requires
        old(sim).ready(), well_formed(*gate),
        sites_ok(gate.qubits@, old(sim).num_qubits as int),
    ensures
        preserves(*old(sim), *final(sim)),
        res.is_err() ==> *old(sim) == *final(sim) && *old(measurements) == *final(measurements),
        old(measurements)@.is_prefix_of(final(measurements)@),
        fixed(gate.gate_type) ==> res.is_ok(),
        res.is_ok() ==> recorded(*gate, final(sim).history@, old(sim).history@.len() as int,
            final(measurements)@, old(measurements).len() as int),
        final(measurements).len() == old(measurements).len() + if res.is_ok() { count(*gate) } else { 0int },
{
    hide(Machine::ready); hide(chain); hide(transition); hide(legal); hide(result); hide(batch::paired_run);
    hide(actions); hide(plan::single); hide(plan::pairs);
    hide(one); hide(pair_step); hide(local); hide(coupled);
    hide(plan::mx); hide(plan::mz); hide(plan::mpz); hide(plan::prepared);
    hide(plan::sxx); hide(plan::syy); hide(plan::szz); hide(plan::cy); hide(plan::swap);
    hide(plan::sx); hide(plan::sxdg); hide(plan::sy); hide(plan::sydg);
""" + body + "}\n"


def _checked_callers() -> Iterator[str]:
    executor = _source("circuit_executor.rs")
    for name, indent, arg in [
        ("execute_gate_command", "", "gate"),
        ("execute_gate_batch", "    ", "batch"),
        ("try_apply_gate", "", "gate"),
    ]:
        body = _unique(executor, rf"^{indent}(?:pub )?fn {name}<[^{{]+?\{{(.*?)^{indent}\}}")
        bounds = "" if name == "try_apply_gate" else f"sites_ok({arg}.qubits@, old(sim).num_qubits as int),"
        yield f"""fn {name}(
    sim: &mut Machine, {arg}: &Command, measurements: &mut Vec<MeasurementResult>,
) -> (res: Result<(), ()>)
    requires old(sim).ready(), {arg}.valid ==> well_formed(*{arg}), {bounds}
    ensures
        preserves(*old(sim), *final(sim)),
        {arg}.valid && sites_ok({arg}.qubits@, old(sim).num_qubits as int) && fixed({arg}.gate_type) ==> res.is_ok(),
        !{arg}.valid || !sites_ok({arg}.qubits@, old(sim).num_qubits as int) ==>
            res.is_err() && *old(sim) == *final(sim) && *old(measurements) == *final(measurements),
        res.is_err() ==> *old(sim) == *final(sim) && *old(measurements) == *final(measurements),
        old(measurements)@.is_prefix_of(final(measurements)@),
        res.is_ok() ==> {arg}.valid && recorded(*{arg}, final(sim).history@, old(sim).history@.len() as int,
            final(measurements)@, old(measurements).len() as int),
        final(measurements).len() == old(measurements).len() + if res.is_ok() {{ count(*{arg}) }} else {{ 0int }},
{{{body}}}
"""
    # Replace precisely the two nested iterations over the same
    # TickCircuit by checked indexed passes over their encounter order.
    body = _unique(executor, r"^    pub fn run<S: CliffordGateable>[^{}]+\{(.*?)^    \}")
    body = body.replace(
        """            for (_, tick) in self.circuit.iter_ticks() {
                for batch in tick.iter_gate_batches() {
                    check_gate_capacity(batch.as_gate(), capacity)?;
                }
            }""",
        "            preflight(c, capacity)?;",
    )
    body = body.replace(
        """        for (_tick_idx, tick) in self.circuit.iter_ticks() {
            for batch in tick.iter_gate_batches() {
                Self::execute_gate_batch(sim, batch.as_gate(), &mut measurements)?;
            }
        }""",
        "        execute_batches(sim, c, &mut measurements)?;",
    )
    yield ("""pub(super) fn run(sim: &mut Machine, c: &[Command]) -> (res: Result<Vec<MeasurementResult>, ()>)
    requires old(sim).ready(), validated(c@),
    ensures
        preserves(*old(sim), *final(sim)),
        fits(c@, old(sim).num_qubits as int) && supported(c@) ==> res.is_ok(),
        fits(c@, old(sim).num_qubits as int) && res.is_err() ==> stopped(c@, *old(sim), *final(sim)),
        !fits(c@, old(sim).num_qubits as int) ==> res.is_err() && *old(sim) == *final(sim),
        res.is_ok() ==> completed(c@, *old(sim), *final(sim), res.unwrap()@),
{""" + body + "}\n")


def _adaptive_steps() -> str:
    """Specialize the borrowed gate, diagnostic strings and Boolean record predicate."""
    src = _source("circuit_executor/adaptive.rs")
    fixed = _unique(src, r"^fn fixed_gate\([^{]+\{(.*?)^\}")
    validate = _unique(src, r"^fn validate_step\([^{]+\{(.*?)^\}")
    apply = _unique(src, r"^fn apply_step<[^{]+\{(.*?)^\}")

    # Pin the shared predicate to the exact Boolean measurement tags.
    types = _source("../../pecos-core/src/gate_type.rs")
    record = _unique(types, r"^    pub const fn consumes_measurement_record\([^{]+\{(.*?)^    \}")
    measured = _unique(types, r"^    pub const fn measured_pauli\([^{]+\{(.*?)^    \}")
    expected = """match self {
        Self::MX => Some(crate::Pauli::X),
        Self::MZ | Self::MeasureFree | Self::MPZ => Some(crate::Pauli::Z),
        _ => None,
    }"""
    if record.strip() != "self.measured_pauli().is_some()" or measured.split() != expected.split():
        msg = "Review the adaptive measurement destinations"
        raise ValueError(msg)

    validate = _errors(validate).replace("let gate = step.gate;", "let gate = &step.gate;")
    validate = validate.replace(
        "gate.gate_type.consumes_measurement_record()",
        "matches!(gate.gate_type, GateType::MX | GateType::MZ | GateType::MeasureFree | GateType::MPZ)",
    )
    validate = re.sub(r'Err\(format!\(\s*"[^"]*",\s*gate.gate_type\s*\)\)', "Err(())", validate)
    apply = _errors(apply).replace("sim, step.gate,", "sim, &step.gate,")
    dispatch = "dispatch_gate_command(sim, &step.gate, measurements)?;"
    apply = apply.replace(
        dispatch,
        dispatch + """
    assert(sim.history@.take(sim.history@.len() as int) =~= sim.history@);
    assert(measurements@.take(measurements@.len() as int) =~= measurements@);""",
    )
    return f"""
fn fixed_gate(kind: GateType) -> (ok: bool)
    ensures ok == fixed(kind),
{{{fixed}}}

pub(super) fn validate_step(step: &Step, width: usize, capacity: Option<usize>) -> (res: Result<(), ()>)
    requires capacity is Some,
    ensures res.is_ok() == admissible(*step, width as int, capacity.unwrap() as int),
{{{validate}}}

pub(super) fn apply_step(sim: &mut Machine, step: &Step, measurements: &mut Vec<MeasurementResult>,
    bits: &mut [bool]) -> (res: Result<(), ()>)
    requires
        old(sim).ready(), proper(*step),
        admissible(*step, old(bits).len() as int, old(sim).num_qubits as int),
    ensures
        res.is_ok(), controlled(*step, *old(sim), *final(sim), old(measurements)@, final(measurements)@,
            old(bits)@, final(bits)@),
{{{apply}}}
"""


def _deferred_loop(body: str) -> str:
    """Add proof calls at the three branches and the measurement boundary."""
    body = body.replace(
        "=> continue,",
        """=> {
                proof { bypass(steps@, j as int, n, s, view(a, before), m, x); }
                continue;
            },""",
    )
    body = body.replace(
        "sim.defer(&mut frame, kind, &step.gate.qubits);",
        """sim.defer(&mut frame, kind, &step.gate.qubits, Ghost(current(steps@, j as int, n, s)));
            proof {
                unitary_step(steps@, j as int, n, s, a, *sim, before, frame.mask(), m, x);
            }""",
    )
    body = body.replace(
        "sim.read_framed(&mut frame, kind, &step.gate.qubits);",
        "sim.read_framed(&mut frame, kind, &step.gate.qubits, Ghost(execute(code(steps@,j as int),n,s)));",
    )
    body = body.replace(
        "if let Some(bit) = step.target {",
        """proof {
                reads::result_count(*step,width as int,n,execute(code(steps@,j as int),n,s),
                    *sim,frame.mask(),results@);
            }
            if let Some(bit) = step.target {""",
    )
    body = body.replace(
        "measurements.extend(results);",
        """commands::extend(&mut measurements, results);
            proof {
                assert(m.is_prefix_of(measurements@));
                reads::commit(steps@,j as int,n,s,view(a,before),*sim,frame.mask(),
                    m,measurements@,x,classical_bits@);
            }""",
    )
    call = "apply_step(sim, step, &mut measurements, &mut classical_bits)?;"
    return body.replace(
        call,
        call + """
            proof {
                through(*step, a, *sim, m, measurements@, x, classical_bits@,
                    before, current(steps@, j as int, n, s));
                unitary_step(steps@, j as int, n, s, a, *sim, before, frame.mask(), m, x);
            }""",
    )


def _adaptive_plan(*, deferred: bool = False) -> str:
    """Check DAG field wiring and verify the two loops over its ordered steps."""
    src = _source("circuit_executor/adaptive.rs")
    for public, plan in (("run_adaptive", "run_plan"), ("run_adaptive_deferred", "run_deferred_plan")):
        call = _unique(src, rf"^pub fn {public}<[^{{]+\{{(.*?)^\}}")
        guard = ""
        if public == "run_adaptive":
            guard = """if !sim.supports_measurement_feedback() {
                return Err("Adaptive execution requires absolute measurement outcomes".into());
            }"""
        if _compact(call) != _compact(guard + f"{plan}(sim, &ordered_steps(circuit)?, circuit.num_cbits())"):
            msg = f"Review plan selection for {public}"
            raise ValueError(msg)
    wrapper = _unique(src, r"^fn ordered_steps\([^{]+\{(.*?)^\}")
    expected = """let mut steps = Vec::with_capacity(circuit.gate_node_count());
    for node in circuit.insertion_stable_topological_order() {
        let gate = circuit.gate(node).ok_or_else(|| format!("Missing gate {node}"))?;
        steps.push(Step {
            gate,
            condition: circuit.condition(node).map(|(bit, value)| (bit.index(), value)),
            target: circuit.measurement_target(node).map(pecos_core::ClassicalBitId::index),
        });
    }
    Ok(steps)"""
    if re.sub(r"\s+", "", wrapper) != re.sub(r"\s+", "", expected):
        msg = "Review the ordered DAG specialization"
        raise ValueError(msg)

    # As with other vector allocations, the proof assumes allocation
    # succeeds. The native error path exits before any gate can run.
    register = _unique(src, r"^fn classical_register\(width: usize\) -> Result<Vec<bool>, String> \{(.*?)^\}")
    expected = """let mut bits = Vec::new();
    bits.try_reserve_exact(width)
        .map_err(|_| format!("Cannot allocate a classical register of width {width}"))?;
    bits.resize(width, false);
    Ok(bits)"""
    if _compact(register) != _compact(expected):
        msg = "Review the zero-initialized classical register"
        raise ValueError(msg)

    name = "run_deferred_plan" if deferred else "run_plan"
    body = _unique(src, rf"^fn {name}<[^{{]+\{{(.*?)^\}}")
    body = body.replace("classical_register(width)?", "vec![false; width]")
    body = body.replace(
        "for step in steps {",
        """for j in 0..steps.len()
        invariant
            j <= steps.len(), *sim == *old(sim), n == sim.num_qubits,
            forall|i: int| 0 <= i < j ==> #[trigger] commands::admissible(steps@[i], width as int, n),
    {
        let step = &steps[j];""",
        1,
    )
    maintained = "preserves(*old(sim), *sim)"
    last = "sim.history@.last()"
    prepare = ""
    if deferred:
        maintained = "sim.ready(), frame.ready(n)"
        last = "view(*sim, frame.mask())"
        prepare = """
        let ghost before = frame.mask();
        proof {
            frame.size(n);
            commands::control_fields(*step, width as int, n);
        }"""
    body = body.replace(
        "for step in steps {",
        f"""assert(accepted(steps@, width as int, n));
    assert(classical_bits@ =~= s.state.memory);
    for j in 0..steps.len()
        invariant
            j <= steps.len(), {maintained}, classical_bits.len() == width,
            n == sim.num_qubits, commands::shapes(steps@), accepted(steps@, width as int, n),
            progress(steps@, j as int, n, s, {last}, measurements@, classical_bits@),
    {{
        let step = &steps[j];
        let ghost a = *sim;
        let ghost m = measurements@;
        let ghost x = classical_bits@;
        proof {{ commands::shape(steps@, j as int, width as int, n); }}{prepare}""",
    )
    post = "preserves(*old(sim), *final(sim))"
    visibility = "pub(super)"
    if deferred:
        body = _deferred_loop(body)
        post = "final(sim).ready() && old(sim).num_qubits == final(sim).num_qubits"
        visibility = "pub(in super::super)"
    else:
        call = "apply_step(sim, step, &mut measurements, &mut classical_bits)?;"
        body = body.replace(
            call,
            call + """
        proof {
            advance(steps@, j as int, n, s, a, *sim, m, measurements@, x, classical_bits@);
        }""",
        )
    body = body.replace(
        "Ok(AdaptiveResult {",
        "proof { finish(steps@, n, s, *sim, AdaptiveResult { measurements, classical_bits }); }\n"
        "    Ok(AdaptiveResult {",
    )
    return f"""verus! {{
{visibility} fn {name}(sim: &mut Machine, steps: &[Step], width: usize, Ghost(f): Ghost<Ket>)
    -> (res: Result<AdaptiveResult, ()>)
    requires old(sim).ready(), represents(old(sim).model(), f), commands::shapes(steps@),
    ensures
        res.is_ok() == accepted(steps@, width as int, old(sim).num_qubits as int),
        res.is_err() ==> *old(sim) == *final(sim),
        res.is_ok() ==> {post} &&
            correct(steps@, old(sim).num_qubits as int, initial_cursor(*old(sim), f, width as nat),
                *final(sim), res.unwrap()),
{{
    let ghost n = sim.num_qubits as int;
    let ghost s = initial_cursor(*sim, f, width as nat);
{body}
}}
}}
"""


def _pauli_frame() -> str:
    """Keep all field accesses, masks, dirty checks and writes from DenseStab."""
    src = _source("dense_stab/frame.rs")
    pending = _unique(src, r"^pub\(crate\) struct Pending \{(.*?)^\}")
    # Keep parameter order, too. In particular x and z have the same Rust type.
    accumulate_sig = _unique(src, r"^(fn accumulate\([^{]+\)) \{")
    drain_sig = _unique(src, r"^(fn drain\([^{]+\)) \{")
    accumulate = _unique(src, r"^fn accumulate\([^{]+\{(.*?)^\}")
    drain = _unique(src, r"^fn drain\([^{]+\{(.*?)^\}")
    empty = _unique(src, r"^    pub\(crate\) fn empty_frame\([^{]+\{(.*?)^    \}")
    defer = _unique(src, r"^    pub\(crate\) fn defer\([^{]+\{(.*?)^    \}")
    flush = _unique(src, r"^    pub\(crate\) fn flush_frame\([^{]+\{(.*?)^    \}")

    loop = "for j in 0..mask.len()"
    accumulate = accumulate.replace(
        loop,
        loop + """
        invariant
            base + mask.len() <= x.len() == z.len(), j <= mask.len() == old(mask).len(),
            forall|k:int| 0 <= k < mask.len() ==> #[trigger] mask@[k] == if k < j {
                old(mask)@[k] ^ delta(kind, x@[base+k], z@[base+k])
            } else { old(mask)@[k] },
        """,
    )
    drain = drain.replace(
        loop,
        loop + """
        invariant
            j <= mask.len() == signs.len() == old(mask).len() == old(signs).len(),
            forall|k:int| 0 <= k < mask.len() ==> #[trigger] mask@[k] ==
                if k < j { 0 } else { old(mask)@[k] },
            forall|k:int| 0 <= k < signs.len() ==> #[trigger] signs@[k] ==
                if k < j { old(signs)@[k] ^ old(mask)@[k] } else { old(signs)@[k] },
        """,
    )
    defer = defer.replace(
        "for &id in qubits {",
        """let ghost w = plan::single(seq![], qubits@, op(kind));
        for j in 0..qubits.len()
            invariant
                j <= qubits.len(), self.ready(), pauli(kind), sites_ok(qubits@, self.num_qubits as int),
                fits(frame.mask(), self.num_qubits as int), w == plan::single(seq![], qubits@, op(kind)),
                j == 0 ==> *frame == *old(frame),
                represents(corrected(self.model(), frame.mask()), evolve(f, w, j as int)),
                norm(evolve(f, w, j as int), self.num_qubits as int) == norm(f, self.num_qubits as int),
        {
            let ghost before = frame.mask();
            let id = qubits[j];
            proof { layout(self.num_qubits, self.words_per_col, id.0, self.stab_col_x.len()); }""",
    ).replace("id.index()", "id.0")
    defer = defer.replace(
        "        }\n        frame.dirty",
        """            proof {
                queue(self.history@.last(), before, frame.mask(), q as int, kind, evolve(f, w, j as int));
                assert(w[j as int] == Effect::Unitary(gate(op(kind), q as int, q as int)));
            }
        }
        frame.dirty""",
    )
    return f"""verus! {{
pub(super) struct Pending {{{pending}}}

{accumulate_sig}
    requires q * old(mask).len() + old(mask).len() <= x.len() == z.len(),
    ensures final(mask)@ == updated(old(mask)@, x@, z@, q as int, kind),
{{{accumulate}
    assert(mask@ =~= updated(old(mask)@, x@, z@, q as int, kind));
}}

{drain_sig}
    requires old(mask).len() == old(signs).len(),
    ensures final(signs)@ == xor(old(signs)@, old(mask)@),
        clear(final(mask)@), final(mask).len() == old(mask).len(),
{{{drain}
    assert(signs@ =~= xor(old(signs)@, old(mask)@));
}}

impl Machine {{
    pub(super) fn empty_frame(&self) -> (frame: Pending)
        requires self.ready(),
        ensures frame.ready(self.num_qubits as int), frame.clean_frame(),
            corrected(self.model(), frame.mask()) == self.model(),
    {{
        let frame = {{{empty}}};
        proof {{ identity(self.model(), frame.mask()); }}
        frame
    }}

    pub(super) fn defer(&self, frame: &mut Pending, kind: GateType, qubits: &[QubitId], Ghost(f): Ghost<Ket>)
        requires
            self.ready(), old(frame).ready(self.num_qubits as int), pauli(kind),
            sites_ok(qubits@, self.num_qubits as int), represents(corrected(self.model(), old(frame).mask()), f),
        ensures
            final(frame).ready(self.num_qubits as int),
            qubits.len() == 0 ==> *final(frame) == *old(frame),
            queued(self.model(), final(frame).mask(), kind, qubits@, f),
            sound(corrected(self.model(), final(frame).mask())),
    {{
        assert(qubits@.len() == plan::single(seq![], qubits@, op(kind)).len());
        {defer}
        proof {{ coherent(self.model(), self.stabs(), self.duals(), frame.mask()); }}
        assert(commands::expansion(kind, qubits@, plan::pairs(qubits@), seq![]).unwrap() == w);
    }}

    pub(super) fn flush_frame(&mut self, frame: &mut Pending)
        requires old(self).ready(), old(frame).ready(old(self).num_qubits as int),
        ensures
            final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            final(self).choices@ == old(self).choices@, final(frame).ready(old(self).num_qubits as int),
            final(self).model() == corrected(old(self).model(), old(frame).mask()),
            clear(final(frame).mask().0), clear(final(frame).mask().1),
            corrected(final(self).model(), final(frame).mask()) == final(self).model(),
    {{
        proof {{
            coherent(self.model(), self.stabs(), self.duals(), frame.mask());
            if !frame.dirty {{ identity(self.model(), frame.mask()); }}
        }}
        {flush}
        proof {{
            self.history@ = seq![self.frame(Effect::Start)];
            identity(self.model(), frame.mask());
        }}
    }}
}}
}}
"""


def _frame_read() -> str:
    """Use the raw kernels on the selected branch, and the same high-bit tape."""
    src = _source("dense_stab.rs")
    pivot = _unique(src, r"^    fn measurement_pivot\(&self, qubit: usize\) -> usize \{(.*?)^    \}")
    collapse = _unique(
        src,
        r"^    fn collapse_at\(&mut self, qubit: usize, pivot: usize, outcome: bool\) \{(.*?)^    \}",
    )
    body = _unique(_source("dense_stab/frame.rs"), r"^    fn measure_framed\([^{]+\{(.*?)^    \}")
    body = body.replace(
        "return self.sample_z(q);",
        """let r = self.measure(q);
            proof {
                identity(a, m);
                identity(self.model(), m);
                decode::empty(tableau(a), m);
                decode::empty(tableau(self.model()), m);
                assert(!target(a.n,a.n)[q as int].x);
            }
            return r;""",
    )
    body = body.replace(
        "let flip =",
        """assert(sx@ == column(a.s.x, a.n, q as int));
        assert(dx@ == column(a.d.x, a.n, q as int));
        let flip =""",
    )
    body = body.replace(
        "result.outcome",
        "proof { relabel::fixed(a, m, q as int, result.outcome); } result.outcome",
    )
    body = body.replace(
        "self.rng.coin_flip()",
        "(match self.choices.pop() { Some(word) => draw(word), None => false })",
    )
    call = "self.collapse_at(q, p, outcome);"
    body = body.replace(
        call,
        "proof { self.history@ = seq![self.frame(Effect::Start)]; }\n            " + call + """
            proof {
                rebase::random(a,self.model(),m,frame.mask(),q as int,p as int,outcome);
            }""",
    )
    return f"""verus! {{
impl Machine {{
    fn measurement_pivot(&self, qubit: usize) -> (p: usize)
        requires self.ready(), qubit < self.num_qubits,
            !clear(column(self.stab_col_x@, self.num_qubits as int, qubit as int)),
        ensures chosen(self.num_qubits as int, qubit as int, self.stab_col_x@, self.stab_col_z@, p as int),
    {{{pivot.replace("collapse::", "production::")}}}

    fn collapse_at(&mut self, qubit: usize, pivot: usize, outcome: bool)
        requires
            old(self).ready(), qubit < old(self).num_qubits,
            !clear(column(old(self).stab_col_x@, old(self).num_qubits as int, qubit as int)),
            chosen(old(self).num_qubits as int, qubit as int, old(self).stab_col_x@,
                old(self).stab_col_z@, pivot as int),
        ensures
            final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            final(self).choices@ == old(self).choices@,
            collapsed(old(self).model(), final(self).model(), qubit as int, pivot as int, outcome),
    {{{collapse.replace("collapse::", "production::")}
        proof {{ self.history@ = seq![self.frame(Effect::Start)]; }}
    }}

    pub(super) fn measure_framed(&mut self, frame: &mut Pending, q: usize) -> (r: MeasurementResult)
        requires old(self).ready(), old(frame).ready(old(self).num_qubits as int), q < old(self).num_qubits,
        ensures
            final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            final(frame).ready(old(self).num_qubits as int),
            follows(old(self).choices@, final(self).choices@, r),
            old(frame).clean_frame() ==> *final(frame) == *old(frame),
            framed_read(old(self).model(), final(self).model(), old(frame).mask(), final(frame).mask(), q as int, r),
    {{
        let ghost a = self.model();
        let ghost m = frame.mask();
        proof {{
            layout(self.num_qubits,self.words_per_col,q,self.stab_col_x.len());
            relabel::label_bit(a,m,q as int);
        }}
        {body}
    }}
}}
}}
"""


def _frame_batch() -> str:
    """Expose the actual basis changes, reset filter and public destination."""
    src = _source("dense_stab/frame.rs")
    body = _unique(src, r"^    pub\(crate\) fn read_framed\([^{]+\{(.*?)^    \}")
    body = body.replace(
        "for &q in qubits {",
        """assert(prefix(kind,qubits@,0) =~= initial(kind,qubits@));
        assert(s.state.log+results@ =~= s.state.log);
        assert(s.state.reported+results@ =~= s.state.reported);
        for j in 0..qubits.len()
            invariant
                j <= qubits.len(), results.len() == j, self.ready(), self.num_qubits == n,
                sites_ok(qubits@,n), barrier(kind), frame.ready(n),
                matches_log(s,n,view(*self,frame.mask()),prefix(kind,qubits@,j as int),results@,visible(kind)),
        {
            let ghost a = *self;
            let ghost m = frame.mask();
            let ghost r = results@;
            let q = qubits[j];""",
    ).replace("q.index()", "q.0")
    push = "results.push(self.measure_framed(frame, q.0));"
    body = body.replace(
        push,
        push + """
            proof {
                frame.size(n);
                next(a,*self,m,frame.mask(),kind,qubits@,n,s,r,results@.last());
                assert(results@ =~= r.push(results@.last()));
            }""",
    )
    # Match the same positive-outcome filter as CliffordGateable::mpz.
    body = body.replace(
        """let corrections: Vec<_> = qubits
                .iter()
                .zip(results.iter())
                .filter(|(_, r)| r.outcome)
                .map(|(&q, _)| q)
                .collect();""",
        "let corrections = select(qubits, &results, self.num_qubits);",
    )
    body = body.replace(
        "self.defer(frame, GateType::X, &corrections);",
        """let ghost m = frame.mask();
            let ghost w = prefix(kind,qubits@,qubits@.len() as int);
            self.defer(frame, GateType::X, &corrections, Ghost(execute(w,n,s).state.ket));
            proof { correct_ones(*self,m,frame.mask(),kind,qubits@,n,s,results@); }""",
    )
    # Require exactly two H call sites and annotate each incoming prefix.
    first, middle, last = body.split("self.h(qubits);")
    rotation = """let ghost a = *self;
            self.h(qubits);
            proof {
                frame.size(n);
                rotate(a,*self,frame.mask(),qubits@,s,n,PRIOR);
            }"""
    body = (
        first
        + rotation.replace("PRIOR", "seq![]")
        + middle
        + rotation.replace("PRIOR", "prepared(kind,qubits@)")
        + last
    )
    body = body.replace(
        "results.clear();",
        "results.clear();\n            assert(s.state.reported+results@ =~= s.state.reported);",
    )
    return f"""verus! {{
impl Machine {{
    pub(super) fn read_framed(&mut self, frame: &mut Pending, kind: GateType,
        qubits: &[QubitId], Ghost(s): Ghost<Cursor>)
        -> (r: Vec<MeasurementResult>)
        requires
            old(self).ready(), old(frame).ready(old(self).num_qubits as int), barrier(kind),
            sites_ok(qubits@,old(self).num_qubits as int),
            aligned(view(*old(self),old(frame).mask()),old(self).num_qubits as int,s),
        ensures
            final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            final(frame).ready(old(self).num_qubits as int),
            measured(kind,qubits@,old(self).num_qubits as int,s,*final(self),final(frame).mask(),r@),
    {{
        let ghost n = self.num_qubits as int;
        {body}
    }}
}}
}}
"""


def _product() -> str:
    """Keep the sparse plan and both passes over its gates in production order."""
    src = _source("dense_stab/frame/product.rs")
    pulse = _unique(src, r"^enum Pulse \{(.*?)^\}")
    plan = _unique(src, r"^fn gather\(terms: &\[\(Pauli, QubitId\)\]\) -> Vec<Pulse> \{(.*?)^\}")
    plan = plan.replace(
        "for (j, &(axis, q)) in terms.iter().enumerate() {",
        """proof { gather::begin(terms@,n); }
        for j in 0..terms.len()
            invariant j <= terms.len(), valid(terms@,n), terms.len() > 0, pivot == terms[0].1,
                gather::built(terms@,n,gates@,j as int)
        {
            let ghost w = gates@;
            let (axis,q) = terms[j];""",
    ).replace(
        "    }\n    gates",
        """        proof { gather::next(terms@,n,w,gates@,j as int); }
    }
    proof { gather::finish(terms@,n,gates@); }
    gates""",
    )
    gate = _unique(src, r"^    fn product_gate\(&mut self, pulse: Pulse, back: bool\) \{(.*?)^    \}")
    gate = (
        gate.replace("q.index()", "q.0")
        .replace(
            "self.h(&[q]);",
            """let wires: &[QubitId] = &[q];
                assert(wires@ =~= seq![q]);
                assert(sites_ok(wires@, self.num_qubits as int));
                self.h(wires);""",
        )
        .replace(
            "self.cx(&[(c, t)]);",
            """let pairs: &[Pair] = &[(c,t)];
                assert(pairs@ =~= seq![(c,t)]);
                self.cx(pairs);
                proof { singleton(old(self).history@.last(),self.history@.last(),c,t); }""",
        )
    )
    read = _unique(src, r"^    fn product_read\([^{]+\{(.*?)^    \}")
    read = read.replace(
        "if terms.is_empty() {",
        """if terms.is_empty() {
            proof {
                identity_read(a,m);
                sign(a.a,a.a,m,m,terms@,negative,MeasurementResult {outcome:false,is_deterministic:true});
            }""",
    ).replace("gather(terms)", "gather(terms,Ghost(n))")
    read = read.replace(
        "for &gate in &gates {",
        """let ghost mut s = seq![a];
        assert(trace(gates@,s,0,n)) by { reveal(trace); }
        for j in 0..gates.len()
            invariant
                j <= gates.len(), self.ready(), self.num_qubits == n, self.choices@ == old(self).choices@,
                ready_plan(terms@,n,gates@), trace(gates@,s,j as int,n),
                s.len() == j + 1, s[0] == a, s[j as int] == self.history@.last()
        {
            assert(permitted(gates@[j as int],n));
            let gate = gates[j];""",
    ).replace(
        "self.product_gate(gate, false);",
        """self.product_gate(gate, false);
            proof {
                extend_trace(gates@,s,self.history@.last(),j as int,n);
                s = s.push(self.history@.last());
            }""",
    )
    read = read.replace("terms[0].1.index()", "terms[0].1.0").replace(
        "let mut j = gates.len();",
        """proof {
            center(s.last(),self.history@.last(),m,frame.mask(),terms@[0].1.0 as int,r);
            frame.size(n);
        }
        let mut j = gates.len();""",
    )
    read = read.replace(
        "while j > 0 {",
        """while j > 0
            invariant
                j <= gates.len(), self.ready(), self.num_qubits == n,
                ready_plan(terms@,n,gates@), trace(gates@,s,gates.len() as int,n),
                s.len() == gates.len()+1, s[0] == a,
                fits(m,n), fits(frame.mask(),n), p.0.len() == n,
                follows(old(self).choices@,self.choices@,r),
                instrument(s[j as int].a,self.model(),m,frame.mask(),walk(gates@,p,j as int),r),
            decreases j,
        {
            let ghost y = self.history@.last();""",
    ).replace(
        "self.product_gate(gates[j], true);",
        """assert(permitted(gates@[j as int],n));
            self.product_gate(gates[j], true);
            proof { uncompute(gates@,s,y,self.history@.last(),m,frame.mask(),j as int,p,r); }""",
    )
    read = read.replace(
        "        MeasurementResult {\n            outcome: r.outcome",
        """        proof { sign(a.a,self.model(),m,frame.mask(),terms@,negative,r); }
        MeasurementResult {
            outcome: r.outcome""",
    )
    return f"""verus! {{
#[derive(Clone, Copy)]
enum Pulse {{{pulse}}}

fn gather(terms: &[(Pauli,QubitId)], Ghost(n): Ghost<int>) -> (out: Vec<Pulse>)
    requires valid(terms@,n), terms.len() > 0, n > 0,
    ensures ready_plan(terms@,n,out@),
{{{plan}}}

impl Machine {{
    fn product_gate(&mut self, pulse: Pulse, back: bool)
        requires old(self).ready(), permitted(pulse,old(self).model().n),
        ensures
            final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            final(self).choices@ == old(self).choices@,
            acted(old(self).history@.last(),final(self).history@.last(),primitive(pulse,back)),
    {{{gate}}}

    fn product_read(&mut self, frame: &mut Pending, terms: &[(Pauli,QubitId)], negative: bool)
        -> (r: MeasurementResult)
        requires old(self).ready(), old(frame).ready(old(self).model().n), valid(terms@,old(self).model().n),
        ensures
            final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            final(frame).ready(old(self).model().n), old(frame).clean_frame() ==> *final(frame) == *old(frame),
            follows(old(self).choices@,final(self).choices@,relabel(r,negative)),
            instrument(old(self).model(),final(self).model(),old(frame).mask(),final(frame).mask(),
                signed_product(terms@,old(self).model().n,negative),r),
    {{
        hide(instrument);
        hide(trace);
        let ghost n = self.model().n;
        let ghost a = self.history@.last();
        let ghost p = observable(terms@,n);
        let ghost m = frame.mask();
        proof {{ frame.size(n); gather::begin(terms@,n); }}
        {read}
    }}
}}
}}
"""


def _product_api() -> str:
    """Specialize successful calls with canonical, in-range PECOS Pauli strings."""
    src = _source("dense_stab/frame/product.rs")
    single = _unique(src, r"^    pub fn measure_pauli_product\([^{]+\{(.*?)^    \}")
    batch = _unique(src, r"^    pub fn measure_pauli_products_with_frame\([^{]+\{(.*?)^    \}")
    # The external type, width validator and error conversion remain trusted.
    # Pin all validation before mutation. Verify the remaining Rust on valid inputs.
    check = _unique(src, r"^    fn check_observable\([^{]+\{(.*?)^    \}")
    width = ".validate_width(self.num_qubits).map_err(|e|e.to_string())?;"
    if "".join(check.split()) != (
        "observable" + width + "ifmatches!(observable.phase(),QuarterPhase::PlusI|QuarterPhase::MinusI)"
        '{returnErr("PaulimeasurementrequiresaHermitianobservable".into());}Ok(())'
    ):
        msg = "Review DenseStab Pauli observable validation"
        raise ValueError(msg)
    first, single = single.split("let mut frame = self.empty_frame();")
    before, batch = batch.split("let mut frame = self.empty_frame();")
    if first.strip() != "self.check_observable(observable)?;" or "".join(before.split()) != (
        "correction" + width + "forcheckinchecks{self.check_observable(check)?;}"
    ):
        msg = "Review DenseStab Pauli product preflight"
        raise ValueError(msg)
    defer = _unique(src, r"^    fn defer_product\([^{]+\{(.*?)^    \}")
    defer = defer.replace(
        "for &(axis, q) in correction.paulis() {",
        """let terms = correction.paulis();
        for j in 0..terms.len()
            invariant
                j <= terms.len(), terms@ == t, valid(t,n), self.ready(), self.num_qubits == n,
                frame.ready(n), represents(corrected(self.model(),frame.mask()),prepare(f,t,j as int)),
                norm(prepare(f,t,j as int),n) == norm(f,n),
        {
            let (axis,q) = terms[j];""",
    ).replace(
        "self.defer(frame, kind, &[q]);",
        """let wires: &[QubitId] = &[q];
            assert(wires@ =~= seq![q]);
            self.defer(frame, kind, wires, Ghost(prepare(f,t,j as int)));
            proof { correction_step(self.model(),frame.mask(),f,t,j as int,kind); }""",
    )
    batch = (
        batch.replace(
            "self.defer_product(&mut frame, correction);",
            "self.defer_product(&mut frame, correction, Ghost(f));",
        )
        .replace(
            "for check in checks {",
            """let ghost g = prepare(f,t,t.len() as int);
        let ghost tape = self.choices@;
        proof { begin(corrected(self.model(),frame.mask()),g,checks@,tape); }
        for j in 0..checks.len()
            invariant
                j <= checks.len(), results.len() == j, self.ready(), self.num_qubits == n,
                frame.ready(n), accepted(checks@,n), norm(g,n) > 0real,
                joint(corrected(self.model(),frame.mask()),g,checks@,results@,tape,self.choices@),
        {
            let check = &checks[j];
            let ghost a = corrected(self.model(),frame.mask());
            let ghost before = self.choices@;
            let ghost r = results@;""",
        )
        .replace(
            "results.push(self.product_read(&mut frame, check.paulis(), negative));",
            """results.push(self.product_read(&mut frame, check.paulis(), negative));
            proof {
                record(a,corrected(self.model(),frame.mask()),g,checks@,r,tape,before,
                    self.choices@,results@.last());
            }""",
        )
    )
    return f"""verus! {{
impl Machine {{
    fn defer_product(&self, frame:&mut Pending, correction:&PauliString, Ghost(f):Ghost<Ket>)
        requires self.ready(), old(frame).ready(self.model().n), valid(correction.paulis@,self.model().n),
            represents(corrected(self.model(),old(frame).mask()),f),
        ensures final(frame).ready(self.model().n),
            ({{
                let t = correction.paulis@;
                let g = prepare(f,t,t.len() as int);
                &&& norm(g,self.model().n) == norm(f,self.model().n)
                &&& represents(corrected(self.model(),final(frame).mask()),g)
            }}),
    {{
        let ghost t = correction.paulis@;
        let ghost n = self.model().n;
        {defer}
    }}

    fn measure_pauli_product(&mut self, observable: &PauliString) -> (r:Result<MeasurementResult,()>)
        requires old(self).ready(), admissible(*observable,old(self).model().n),
        ensures final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            r is Ok, law(old(self).model(),final(self).model(),operator(*observable,old(self).model().n),r.unwrap()),
            follows(old(self).choices@,final(self).choices@,relabel(r.unwrap(),observable.phase is MinusOne)),
    {{
        let mut frame = self.empty_frame();
        let result = {{ {single} }};
        proof {{ identity(self.model(),frame.mask()); }}
        result
    }}

    fn measure_pauli_products_with_frame(&mut self, correction:&PauliString, checks:&[PauliString],
        Ghost(f):Ghost<Ket>) -> (out:Result<Vec<MeasurementResult>,()>)
        requires old(self).ready(), represents(old(self).model(),f),
            valid(correction.paulis@,old(self).model().n), accepted(checks@,old(self).model().n),
        ensures final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            out is Ok, out.unwrap().len() == checks.len(),
            ({{
                let t = correction.paulis@;
                let g = prepare(f,t,t.len() as int);
                &&& norm(g,old(self).model().n) == norm(f,old(self).model().n)
                &&& joint(final(self).model(),g,checks@,out.unwrap()@,old(self).choices@,final(self).choices@)
            }}),
    {{
        let ghost t = correction.paulis@;
        let ghost n = self.model().n;
        let mut frame = self.empty_frame();
        {batch}
    }}
}}
}}
"""


def main() -> int:
    """Verify the production specializations and the dense kernel driver together."""
    _check_adapters()
    with tempfile.TemporaryDirectory(prefix="pecos-verus-") as folder:
        path = Path(folder) / "commands.rs"
        path.write_text("\n".join([_gate_types(), *_methods()]) + "\n", encoding="utf-8")
        dispatch = Path(folder) / "dispatch.rs"
        dispatch.write_text(
            "verus! {\n"
            + "\n".join(_rotation_dispatch())
            + _command_dispatch()
            + "".join(_checked_callers())
            + _adaptive_steps()
            + "}\n",
            encoding="utf-8",
        )
        adaptive = Path(folder) / "plan.rs"
        adaptive.write_text(_adaptive_plan(), encoding="utf-8")
        deferred = Path(folder) / "deferred.rs"
        deferred.write_text(_adaptive_plan(deferred=True), encoding="utf-8")
        frame = Path(folder) / "frame.rs"
        frame.write_text(_pauli_frame(), encoding="utf-8")
        read = Path(folder) / "read.rs"
        read.write_text(_frame_read(), encoding="utf-8")
        batch = Path(folder) / "batch.rs"
        batch.write_text(_frame_batch(), encoding="utf-8")
        product = Path(folder) / "product.rs"
        product.write_text(_product(), encoding="utf-8")
        product_api = Path(folder) / "product_api.rs"
        product_api.write_text(_product_api(), encoding="utf-8")
        syndrome = Path(folder) / "syndrome.rs"
        syndrome_src = _source("dense_stab/frame/product/syndrome.rs")
        syndrome.write_text(verify_syndrome.specialize(syndrome_src), encoding="utf-8")
        rounds = Path(folder) / "rounds.rs"
        rounds.write_text(verify_syndrome.rounds(syndrome_src), encoding="utf-8")
        noisy = Path(folder) / "noisy.rs"
        noisy.write_text(verify_syndrome.noisy(_source("dense_stab/noisy.rs")), encoding="utf-8")
        command = [
            "verus",
            "--crate-type=lib",
            "--cfg",
            "pecos_verus_dispatch",
            *sys.argv[1:],
            str(HERE / "dense_mz.rs"),
        ]
        env = {
            **os.environ,
            "PECOS_DENSE_COMMANDS": str(path),
            "PECOS_DENSE_DISPATCH": str(dispatch),
            "PECOS_ADAPTIVE_PLAN": str(adaptive),
            "PECOS_PAULI_FRAME": str(frame),
            "PECOS_FRAME_READ": str(read),
            "PECOS_FRAME_BATCH": str(batch),
            "PECOS_PRODUCT": str(product),
            "PECOS_PRODUCT_API": str(product_api),
            "PECOS_SYNDROME": str(syndrome),
            "PECOS_SYNDROME_ROUNDS": str(rounds),
            "PECOS_NOISY": str(noisy),
            "PECOS_DEFERRED_PLAN": str(deferred),
        }
        return subprocess.run(command, env=env, check=False).returncode  # noqa: S603 -- same local Verus CLI as just


if __name__ == "__main__":
    sys.exit(main())
