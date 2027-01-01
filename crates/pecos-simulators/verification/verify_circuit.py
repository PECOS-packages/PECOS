# Copyright 2026 The PECOS Developers
# Licensed under the Apache License, Version 2.0.
# ruff: noqa: INP001 -- standalone verification driver, not a package
"""Run the dense Verus driver with the actual Clifford command bodies.

Verus runs without Cargo and cannot load the generic simulator, SmallVec,
or the external gate types. This adapter is part of the trusted boundary.
Keep method calls, operands, and their order in Rust. Substitute only the
specific idioms below. The indexed loops live in dense_circuit.rs and
dense_commands.rs. Review the substitutions when the public API changes.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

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
                "let result = self.deterministic_meas(qubit).unwrap_or_else(|| {"
                "let outcome = self.rng.coin_flip(); self.nondeterministic_meas(qubit, outcome) });"
                "results.push(result); } results"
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
    body = _compact(_unique(source, r"^    fn nondeterministic_meas\([^\n]+\{(.*?)^    \}"))
    fields = model.replace("n,w,q,", "self.num_qubits,self.words_per_col,qubit,", 1)
    if body != f"collapse::apply({fields},);MeasurementResult{{outcome,is_deterministic:false,}}":
        msg = "Review nondeterministic_meas"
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
    skipped = primitives | {"validate_qubits", "apply_global_phase"}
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


def main() -> int:
    """Verify the production specializations and the dense kernel driver together."""
    _check_adapters()
    with tempfile.TemporaryDirectory(prefix="pecos-verus-") as folder:
        path = Path(folder) / "commands.rs"
        path.write_text("\n".join([_gate_types(), *_methods()]) + "\n", encoding="utf-8")
        dispatch = Path(folder) / "dispatch.rs"
        dispatch.write_text(
            "verus! {\n" + "\n".join(_rotation_dispatch()) + _command_dispatch() + "".join(_checked_callers()) + "}\n",
            encoding="utf-8",
        )
        command = [
            "verus",
            "--crate-type=lib",
            "--cfg",
            "pecos_verus_dispatch",
            *sys.argv[1:],
            str(HERE / "dense_mz.rs"),
        ]
        env = {**os.environ, "PECOS_DENSE_COMMANDS": str(path), "PECOS_DENSE_DISPATCH": str(dispatch)}
        return subprocess.run(command, env=env, check=False).returncode  # noqa: S603 -- same local Verus CLI as just


if __name__ == "__main__":
    sys.exit(main())
