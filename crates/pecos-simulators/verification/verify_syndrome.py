# Copyright 2026 The PECOS Developers
# Licensed under the Apache License, Version 2.0.
# ruff: noqa: INP001 -- standalone Verus driver
"""Specialize DenseStab's serial syndrome circuit for verify_circuit.py.

Use the same Machine, PauliString, checked product gates and high-bit
tape as the direct product proof. Keep the executable calls in Rust.
"""

from __future__ import annotations

import re


def _body(src: str, signature: str) -> str:
    # Ghost arguments change the generated signatures. Check the Rust ones
    # before replacing them, especially operands and slices of the same type.
    name = signature.partition("(")[0].split()[-1]
    matches = re.findall(rf"^    ((?:pub )?fn {name}\([^\{{]+)\{{(.*?)^    \}}", src, re.M | re.S)
    if len(matches) != 1 or "".join(matches[0][0].split()) != "".join(signature.split()):
        msg = f"Review DenseStab::{name} specialization"
        raise ValueError(msg)
    return matches[0][1].replace(".index()", ".0")


def _control(src: str) -> str:
    """Attach one corrected-state transition to each of the controlled factors."""
    body = _body(src, "fn controlled_factor(&mut self, a: QubitId, q: QubitId, axis: Pauli)")
    # S-dagger, CX, S on Y. Save the two intermediate frames.
    first = "self.product_gate(Pulse::Phase(q), false);"
    second = "self.product_gate(Pulse::Parity(a, q), false);"
    last = "self.product_gate(Pulse::Phase(q), true);"
    body = body.replace(first, first + "\n                let ghost v = self.history@.last();")
    body = body.replace(second, second + "\n                let ghost w = self.history@.last();")
    body = body.replace(
        last,
        last + """
                proof {
                    let s = Gate::S(j,true);
                    let x = Gate::Cx(i,j);
                    control::forward(start,v,m,s,f);
                    control::forward(v,w,m,x,apply(f,s));
                    control::forward(w,self.history@.last(),m,Gate::S(j,false),apply(apply(f,s),x));
                }""",
    )
    return f"""
    fn controlled_factor(&mut self, a:QubitId, q:QubitId, axis:Pauli, Ghost(m):Ghost<Mask>, Ghost(f):Ghost<Ket>)
        requires old(self).ready(), a.0 < old(self).num_qubits, q.0 < old(self).num_qubits,
            a.0 != q.0, !(axis is I), fits(m,old(self).model().n),
            represents(corrected(old(self).model(),m),f),
        ensures final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            final(self).choices@ == old(self).choices@, sound(corrected(final(self).model(),m)),
            ({{
                let h = control::controlled(f,a.0 as int,q.0 as int,axis);
                &&& represents(corrected(final(self).model(),m),h)
                &&& norm(h,final(self).model().n) == norm(f,final(self).model().n)
            }}),
    {{
        let ghost i = a.0 as int;
        let ghost j = q.0 as int;
        let ghost start = self.history@.last();
        {body}
        proof {{
            if axis is X {{ control::forward(start,self.history@.last(),m,Gate::Cx(i,j),f); }}
            if axis is Z {{ control::forward(start,self.history@.last(),m,Gate::Cz(i,j),f); }}
        }}
    }}
"""


def _read(src: str) -> str:
    """Index the same sparse factors in reverse order, then read and reset."""
    body = _body(
        src,
        "fn syndrome_read(&mut self, frame: &mut Pending, a: QubitId, check: &PauliString,) -> MeasurementResult",
    )
    body = body.replace(
        "for &(axis, q) in check.paulis().iter().rev() {",
        """let terms = check.paulis();
        let mut k = terms.len();
        proof {
            control::forward(old(self).history@.last(),self.history@.last(),m,g,f);
            control::start(h,t,n,i,corrected(self.model(),m));
        }
        while k > 0
            invariant
                k <= terms.len(), terms@ == t, valid(t,n), separate(t,i), a.0 == i < n,
                self.ready(), self.num_qubits == n, self.choices@ == old(self).choices@, fits(m,n),
                represents(corrected(self.model(),m),control::sector(h,i,gather::tail(t,n,k as int))),
                norm(control::sector(h,i,gather::tail(t,n,k as int)),n) == norm(f,n),
            decreases k,
        {
            k -= 1;
            let (axis,q) = terms[k];""",
    ).replace(
        "self.controlled_factor(a, q, axis);",
        """self.controlled_factor(a,q,axis,Ghost(m),Ghost(control::sector(h,i,gather::tail(t,n,k as int+1))));
            proof { control::grow(h,t,n,i,k as int,corrected(self.model(),m)); }""",
    )
    undo = "self.product_gate(Pulse::H(a), true);"
    body = body.replace(
        undo,
        "let ghost y = self.history@.last();\n        " + undo + """
        let ghost before = self.history@.last();
        let ghost z = split(f,i,observable(t,n));
        proof { read_basis(y,before,m,f,a,t); }""",
    )
    body = body.replace(
        "if bit.outcome {",
        """proof {
            measured(before,self.history@.last(),m,frame.mask(),z,i,bit);
        }
        if bit.outcome {""",
    ).replace(
        "self.defer(frame, GateType::X, &[a]);",
        """let wires: &[QubitId] = &[a];
            assert(wires@ =~= seq![a]);
            self.defer(frame, GateType::X, wires, Ghost(project(z,i,bit.outcome)));
            proof { reset_one(self.model(),frame.mask(),project(z,i,bit.outcome),a); }""",
    )
    body = body.replace(
        "        MeasurementResult {",
        """        proof {
            frame.size(n);
            finish(self.history@.last(),frame.mask(),f,i,*check,bit);
        }
        MeasurementResult {""",
    )
    return f"""
    fn syndrome_read(&mut self, frame:&mut Pending, a:QubitId, check:&PauliString, Ghost(f):Ghost<Ket>)
        -> (r:MeasurementResult)
        requires old(self).ready(), old(frame).ready(old(self).model().n), a.0 < old(self).num_qubits,
            admissible(*check,old(self).model().n), separate(check.paulis@,a.0 as int),
            represents(corrected(old(self).model(),old(frame).mask()),f),
            clean_wire(f,old(self).model().n,a.0 as int),
        ensures final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            final(frame).ready(final(self).model().n),
            follows(old(self).choices@,final(self).choices@,relabel(r,check.phase is MinusOne)),
            ({{
                let n = final(self).model().n;
                let p = operator(*check,n);
                &&& branch(corrected(final(self).model(),final(frame).mask()),p,f,r)
                &&& clean_wire(projected(p,f,r.outcome),n,a.0 as int)
            }}),
    {{
        let ghost i = a.0 as int;
        let ghost n = self.model().n;
        let ghost m = frame.mask();
        let ghost t = check.paulis@;
        let ghost g = primitive(Pulse::H(a),false);
        let ghost h = apply(f,g);
        proof {{ frame.size(n); }}
        {body}
    }}
"""


def specialize(src: str) -> str:
    """Build the extracted methods in the product verification module."""
    return "verus! {\nimpl Machine {\n" + _control(src) + _read(src) + "}\n}\n"


def _guard(src: str) -> str:
    body = _body(src, "fn ancilla_is_zero(&mut self, q: usize) -> bool").replace(
        "!result.outcome",
        "{ proof { fixed_result(self.model(),f,q as int,result); } !result.outcome }",
    )
    return f"""
    fn ancilla_is_zero(&mut self, q:usize, Ghost(f):Ghost<Ket>) -> (ok:bool)
        requires old(self).ready(), represents(old(self).model(),f), q < old(self).num_qubits,
        ensures final(self).ready(), final(self).model() == old(self).model(),
            final(self).choices@ == old(self).choices@, final(self).num_qubits == old(self).num_qubits,
            ok == fresh(f,old(self).model().n,q as int),
    {{
        proof {{
            if fresh(f,self.model().n,q as int) {{ fixed_zero(self.model(),f,q as int); }}
        }}
        {body}
    }}
"""


def _round(src: str) -> str:
    body = _body(
        src,
        "fn syndrome_round(&mut self, frame: &mut Pending, a: QubitId, checks: &[PauliString],"
        " correction: &PauliString,) -> Vec<MeasurementResult>",
    )
    body = body.replace("self.defer_product(frame, correction);", "self.defer_product(frame, correction, Ghost(f));")
    body = body.replace(
        "for check in checks {",
        """proof {
            untouched(correction.paulis@,n,i,f,correction.paulis@.len() as int);
            begin(corrected(self.model(),frame.mask()),g,checks@,tape);
        }
        for j in 0..checks.len()
            invariant
                j <= checks.len(), results.len() == j, self.ready(), self.num_qubits == n,
                frame.ready(n), accepted(checks@,n), data(checks@,i), norm(g,n) > 0real, i == a.0,
                joint(corrected(self.model(),frame.mask()),g,checks@,results@,tape,self.choices@),
                fresh(posterior(g,checks@,n,results@),n,i),
        {
            let check = &checks[j];
            let ghost b = corrected(self.model(),frame.mask());
            let ghost before = self.choices@;
            let ghost r = results@;""",
    ).replace(
        "results.push(self.syndrome_read(frame, a, check));",
        """results.push(self.syndrome_read(frame,a,check,Ghost(posterior(g,checks@,n,r))));
            proof {
                one(b,corrected(self.model(),frame.mask()),g,checks@,r,tape,before,
                    self.choices@,results@.last(),i);
            }""",
    )
    return f"""
    fn syndrome_round(&mut self, frame:&mut Pending, a:QubitId, checks:&[PauliString],
        correction:&PauliString, Ghost(f):Ghost<Ket>) -> (out:Vec<MeasurementResult>)
        requires old(self).ready(), old(frame).ready(old(self).model().n),
            represents(corrected(old(self).model(),old(frame).mask()),f),
            fresh(f,old(self).model().n,a.0 as int), accepted(checks@,old(self).model().n),
            data(checks@,a.0 as int), valid(correction.paulis@,old(self).model().n),
            separate(correction.paulis@,a.0 as int),
        ensures final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            final(frame).ready(final(self).model().n), out.len() == checks.len(),
            ({{
                let n = final(self).model().n;
                let g = corrected_input(f,*correction);
                &&& norm(g,n) == norm(f,n)
                &&& joint(corrected(final(self).model(),final(frame).mask()),g,checks@,out@,
                    old(self).choices@,final(self).choices@)
                &&& fresh(posterior(g,checks@,n,out@),n,a.0 as int)
            }}),
    {{
        let ghost n = self.model().n;
        let ghost i = a.0 as int;
        let ghost g = corrected_input(f,*correction);
        let ghost tape = self.choices@;
        {body}
    }}
"""


def rounds(src: str) -> str:
    """Extract the non-consuming guard and the round loops."""
    return "verus! {\nimpl Machine {\n" + _guard(src) + _round(src) + _public(src) + "}\n}\n"


def _public(src: str) -> str:
    """Pin external metadata checks, then verify the guard, all rounds and the final flush."""
    body = _body(
        src,
        "pub fn extract_syndrome_rounds(&mut self, ancilla: QubitId, checks: &[PauliString],"
        " corrections: &[PauliString],) -> Result<Vec<Vec<MeasurementResult>>, String>",
    )
    checks, loop = body.split("let mut frame = self.empty_frame();")
    # As for direct products, trust external PauliString accessors, width
    # validation and error conversion. The quantum state guard is proved.
    prefix, guard = checks.split("if !self.ancilla_is_zero(ancilla.0)")
    if (
        "".join(prefix.split())
        != (
            'ifancilla.0>=self.num_qubits{returnErr("Syndromeancillaisoutofrange".into());}'
            "forcheckinchecks{self.check_observable(check)?;}"
            "forcorrectionincorrections{correction.validate_width(self.num_qubits).map_err(|e|e.to_string())?;}"
            "ifchecks.iter().chain(corrections).any(|p|p.get(ancilla.0)!=Pauli::I)"
            '{returnErr("Syndromeancillaoverlapsacheckorcorrection".into());}'
        )
        or "".join(guard.split()) != '{returnErr("Syndromeancillamuststartin|0⟩".into());}'
    ):
        msg = "Review DenseStab syndrome preflight"
        raise ValueError(msg)
    loop = loop.replace(
        "for correction in corrections {",
        """proof {
            assert(reports_of(log@) =~= Seq::<Log>::empty());
            initial_run(self.model(),f,checks@,corrections@,tape);
        }
        for j in 0..corrections.len()
            invariant
                j <= corrections.len(), log.len() == j, self.ready(), self.num_qubits == n,
                frame.ready(n), inputs(checks@,corrections@,n,i), i == ancilla.0,
                run(corrected(self.model(),frame.mask()),f,checks@,corrections@,reports_of(log@),tape,self.choices@),
                fresh(state_after(f,n,checks@,corrections@,reports_of(log@)),n,i),
        {
            let correction = &corrections[j];
            let ghost h = state_after(f,n,checks@,corrections@,reports_of(log@));
            let ghost b = corrected(self.model(),frame.mask());
            let ghost before = self.choices@;
            let ghost prev = log@;""",
    ).replace(
        "log.push(self.syndrome_round(&mut frame, ancilla, checks, correction));",
        """log.push(self.syndrome_round(&mut frame,ancilla,checks,correction,Ghost(h)));
            proof {
                assert(log@.take(j as int) =~= prev);
                extend_run(b,corrected(self.model(),frame.mask()),f,checks@,corrections@,
                    prev,log@,tape,before,self.choices@);
            }""",
    )
    return f"""
    fn extract_syndrome_rounds(&mut self, ancilla:QubitId, checks:&[PauliString], corrections:&[PauliString],
        Ghost(f):Ghost<Ket>) -> (out:Result<Vec<Vec<MeasurementResult>>,()>)
        requires old(self).ready(), represents(old(self).model(),f),
            inputs(checks@,corrections@,old(self).model().n,ancilla.0 as int),
        ensures final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            out.is_ok() == fresh(f,old(self).model().n,ancilla.0 as int),
            out.is_err() ==> final(self).model() == old(self).model() && final(self).choices@ == old(self).choices@,
            out.is_ok() ==> ({{
                let n = final(self).model().n;
                let r = reports_of(out.unwrap()@);
                &&& r.len() == corrections.len()
                &&& run(final(self).model(),f,checks@,corrections@,r,old(self).choices@,final(self).choices@)
                &&& fresh(state_after(f,n,checks@,corrections@,r),n,ancilla.0 as int)
            }}),
    {{
        let ghost n = self.model().n;
        let ghost i = ancilla.0 as int;
        let ghost tape = self.choices@;
        if !self.ancilla_is_zero(ancilla.0,Ghost(f)) {{ return Err(()); }}
        let mut frame = self.empty_frame();
        {loop}
    }}
"""


def noisy(src: str) -> str:
    """Verify the calls on admissible histories, pinning the external metadata checks."""
    # The external constructor consumes a dense slice in register order.
    # Verus checks axis() itself and the simulator applies the label directly.
    if "".join(_body(src, "pub fn data_error(&self) -> PauliString").split()) != (
        "letaxes:Vec<_>=self.residual.iter().copied().map(kernel::axis).collect();PauliString::from_paulis(&axes)"
    ):
        msg = "Review DenseStab residual Pauli conversion"
        raise ValueError(msg)
    compile_body = _body(
        src,
        "pub fn compile(n: usize, ancilla: QubitId, checks: &[PauliString],"
        " faults: &[Vec<SyndromeFaults>],) -> Result<Self, String>",
    )
    before, rest = compile_body.split("let plans = kernel::schedules(checks);")
    rows, allocation = rest.split("let mut residual = Vec::new();")
    reserve, tail = allocation.split("Ok(kernel::compile_valid")
    # Assume successful reservation. The verified kernel initializes every site.
    if "".join(reserve.split()) != (
        'residual.try_reserve_exact(n).map_err(|_|format!("Cannotallocateasyndromeregisterofwidth{n}"))?;'
    ):
        msg = "Review syndrome register allocation"
        raise ValueError(msg)
    if "".join((before + rows).split()) != (
        'ifancilla.0>=n{returnErr("Syndromeancillaisoutofrange".into());}'
        "forcheckinchecks{check.validate_width(n).map_err(|e|e.to_string())?;"
        "ifcheck.get(ancilla.0)!=Pauli::I||matches!(check.phase(),QuarterPhase::PlusI|QuarterPhase::MinusI)"
        '{returnErr("SyndromechecksmustbeHermitiandataoperators".into());}}'
        'forrowinfaults{ifrow.len()!=checks.len(){returnErr("Expectedonefaulthistorypercheck".into());}'
        "for(b,w)inrow.iter().zip(&plans){ifb.paulis.len()>w.len()+1{"
        'returnErr("PaulifaultispasttheclosingHadamard".into());}'
        "forfaultin&b.paulis{fault.validate_width(n).map_err(|e|e.to_string())?;}}}"
    ):
        msg = "Review DenseStab noisy schedule validation"
        raise ValueError(msg)
    residual = (
        _body(src, "fn apply_residual(&mut self, residual: &[Site])")
        .replace(
            "for (q, &site) in residual.iter().enumerate() {",
            """proof { begin_image(self.model(),f,residual@); }
        for q in 0..residual.len()
            invariant q <= residual.len(), self.ready(), self.num_qubits == residual.len(),
                self.choices@ == old(self).choices@, image(self.model(),f,partial(residual@,q as int)),
        {
            let ghost s = self.model();
            let site = residual[q];""",
        )
        .replace("match kernel::axis(site) {", "let axis = kernel::axis(site);\n            match axis {")
    )
    residual = residual.rstrip().removesuffix("}") + """
            proof { progress(s,self.history@.last(),f,residual@,q,axis); }
        }
        proof { assert(partial(residual@,residual.len() as int) =~= residual@); }
    """
    body = _body(
        src,
        "pub fn extract_noisy_syndrome_rounds(&mut self, ancilla: QubitId, checks: &[PauliString],"
        " corrections: &[PauliString], faults: &[Vec<SyndromeFaults>],) -> Result<Vec<Vec<MeasurementResult>>, String>",
    )
    guard, call = body.split("let effect = ")
    if "".join(guard.split()) != (
        'iffaults.len()!=corrections.len(){returnErr("Expectedonefaultrowpersyndromeround".into());}'
    ):
        msg = "Review DenseStab noisy round count"
        raise ValueError(msg)
    call = (
        ("let effect = " + call)
        .replace(
            "self.extract_syndrome_rounds(ancilla, checks, corrections)?;",
            """self.extract_syndrome_rounds(ancilla,checks,corrections,Ghost(f)).unwrap();
        let ghost r = reports_of(log@);
        let ghost g = state_after(f,n,checks@,corrections@,r);
        proof {
            histories::dimensions(f,n,checks@,corrections@,r,tape,self.choices@);
            assert forall|i:int| 0 <= i < effect.flips.len() implies
                (#[trigger] log@[i]).len() == effect.flips@[i].len() by { assert(r[i].len() == checks.len()); }
        }""",
        )
        .replace(
            "self.apply_residual(&effect.residual);",
            """self.apply_residual(&effect.residual,Ghost(g));
        proof {
            finish_run(self.model(),f,ancilla,checks@,corrections@,faults@,r,tape,self.choices@);
        }""",
        )
        .replace("faults)?;", "faults).unwrap();")
    )
    return f"""verus! {{
impl SyndromeEffect {{
    fn compile(n:usize, ancilla:QubitId, checks:&[PauliString], faults:&[Vec<SyndromeFaults>])
        -> (out:Result<Self,()>)
        requires ready_noise(checks@, faults@, n as int, ancilla),
        ensures out.is_ok(), out.unwrap().residual.len() == n, out.unwrap().flips.len() == faults.len(),
            (out.unwrap().residual@,bits(out.unwrap().flips@)) ==
                track(n as int,ancilla,checks@,faults@,faults.len() as int),
            forall|i:int| 0 <= i < faults.len() ==> (#[trigger] out.unwrap().flips@[i]).len() == checks.len(),
    {{
        let plans = kernel::schedules(checks);
        let residual = Vec::new();
        Ok(kernel::compile_valid{tail}
    }}
}}

impl Machine {{
    fn apply_residual(&mut self, residual:&[Site], Ghost(f):Ghost<Ket>)
        requires old(self).ready(), residual.len() == old(self).num_qubits, represents(old(self).model(),f),
        ensures final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            final(self).choices@ == old(self).choices@, image(final(self).model(),f,residual@),
    {{
        {residual}
    }}

    fn extract_noisy_syndrome_rounds(&mut self, ancilla:QubitId, checks:&[PauliString],
        corrections:&[PauliString], faults:&[Vec<SyndromeFaults>], Ghost(f):Ghost<Ket>)
        -> (out:Result<Vec<Vec<MeasurementResult>>,()>)
        requires
            old(self).ready(), represents(old(self).model(),f), corrections.len() == faults.len(),
            fresh(f,old(self).model().n,ancilla.0 as int),
            inputs(checks@,corrections@,old(self).model().n,ancilla.0 as int),
            ready_noise(checks@,faults@,old(self).model().n,ancilla),
        ensures
            final(self).ready(), final(self).num_qubits == old(self).num_qubits,
            out.is_ok(), certified(final(self).model(),f,ancilla,checks@,corrections@,faults@,
                reports_of(out.unwrap()@),old(self).choices@,final(self).choices@),
    {{
        let ghost n = self.model().n;
        let ghost tape = self.choices@;
        {call}
    }}
}}
}}"""
