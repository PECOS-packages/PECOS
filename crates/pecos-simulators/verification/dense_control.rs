// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
// Classical conditions on the DAG in insertion-stable topological order.
// Included in commands so dispatch, validation and result counts are shared.
verus! {

pub(super) struct Step {
    pub(super) gate: Command,
    pub(super) condition: Option<(usize, bool)>,
    pub(super) target: Option<usize>,
}

pub(super) closed spec fn shapes(p: Seq<Step>) -> bool {
    forall|i: int| 0 <= i < p.len() && (#[trigger] p[i]).gate.valid ==> well_formed(p[i].gate)
}

pub(super) closed spec fn admissible(d: Step, width: int, n: int) -> bool {
    &&& d.gate.valid && fixed(d.gate.gate_type) && sites_ok(d.gate.qubits@, n)
    &&& d.condition is Some ==> d.condition.unwrap().0 < width
    &&& d.target is Some ==> d.target.unwrap() < width && count(d.gate) == 1
}

pub(super) proof fn shape(p: Seq<Step>, j: int, width: int, n: int)
    requires shapes(p), 0 <= j < p.len(), admissible(p[j], width, n),
    ensures fixed(tag(p[j].gate)), proper(p[j]),
{}

pub(super) closed spec fn proper(d: Step) -> bool {
    well_formed(d.gate)
}

// Classical effects are shared by the eager and framed executors.
pub(super) open spec fn recorded_step(d: Step, m: Seq<MeasurementResult>, r: Seq<MeasurementResult>,
    x: Seq<bool>, y: Seq<bool>) -> bool {
    &&& m.is_prefix_of(r) && y.len() == x.len()
    &&& if d.condition is Some && x[d.condition.unwrap().0 as int] != d.condition.unwrap().1 {
        r == m && y == x
    } else {
        &&& r.len() == m.len()+count(d.gate)
        &&& match d.target {
            Some(j) => j < x.len() && r.len() == m.len()+1
                && y == x.update(j as int, r[m.len() as int].outcome),
            None => y == x,
        }
    }
}

// The store reads the new result at the OLD log length. A skipped
// command leaves even scratch space and the entire word tape untouched.
pub(super) open spec fn controlled(d: Step, a: Machine, b: Machine, m: Seq<MeasurementResult>,
    r: Seq<MeasurementResult>, x: Seq<bool>, y: Seq<bool>) -> bool {
    let lo = (a.history@.len() as int, m.len() as int);
    let hi = (b.history@.len() as int, r.len() as int);
    &&& preserves(a, b) && recorded_step(d,m,r,x,y)
    &&& if d.condition is Some && x[d.condition.unwrap().0 as int] != d.condition.unwrap().1 {
        a == b
    } else {
        window(d.gate, b.history@, r, lo, hi)
    }
}


pub(super) proof fn control_fields(d: Step, width: int, n: int)
    requires admissible(d, width, n),
    ensures
        fixed(tag(d.gate)), tag(d.gate) == d.gate.gate_type,
        operands(d.gate) == d.gate.qubits@, sites_ok(operands(d.gate), n),
        d.condition is Some ==> d.condition.unwrap().0 < width,
        d.target is Some ==> d.target.unwrap() < width && count(d.gate) == 1,
        matches!(tag(d.gate), GateType::MX | GateType::MZ | GateType::MPZ | GateType::MeasureFree)
            ==> count(d.gate) == operands(d.gate).len(),
        !matches!(tag(d.gate), GateType::MX | GateType::MZ | GateType::MPZ | GateType::MeasureFree)
            ==> count(d.gate) == 0 && d.target is None,
{}
} // verus!
