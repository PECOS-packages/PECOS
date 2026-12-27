// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Compile circuit-level Pauli histories into a data Pauli and a
//! deterministic XOR mask on the ideal record. No stochastic assumptions.
use super::*;

#[path = "../src/dense_stab/syndrome_faults.rs"]
mod kernel;
#[path = "dense_noise_gate.rs"]
mod transport;
use transport::{linked, related, clean, physical, weight_eq};
#[path = "dense_noise_read.rs"]
mod readout;
#[path = "dense_noise_path.rs"]
mod histories;
#[path = "dense_noise_linear.rs"]
mod linear;
#[path = "dense_noise_apply.rs"]
mod materialize;
use kernel::{SyndromeEffect, SyndromeFaults, PulseOp};

verus! {

type Circuit = Seq<PulseOp>;
type Faults = Seq<Vec<SyndromeFaults>>;

spec fn extend(w: Circuit, p: Pauli, q: QubitId) -> Circuit {
    match p {
        Pauli::X => w.push(PulseOp::Cx(q)),
        Pauli::Y => w.push(PulseOp::Sdg(q)).push(PulseOp::Cx(q)).push(PulseOp::S(q)),
        Pauli::Z => w.push(PulseOp::Cz(q)),
        Pauli::I => w,
    }
}

spec fn prefix(t: Terms, k: int) -> Circuit
    decreases t.len() - k,
{
    if k >= t.len() { seq![PulseOp::Open] }
    else { extend(prefix(t, k+1), t[k].0, t[k].1) }
}

spec fn circuit(t: Terms) -> Circuit { prefix(t, 0).push(PulseOp::Close) }

spec fn unit(u: PulseOp, a: QubitId) -> Gate {
    let i = a.0 as int;
    match u {
        PulseOp::Open | PulseOp::Close => Gate::H(seq![a]),
        PulseOp::Sdg(q) => Gate::S(q.0 as int, true),
        PulseOp::S(q) => Gate::S(q.0 as int, false),
        PulseOp::Cx(q) => Gate::Cx(i, q.0 as int),
        PulseOp::Cz(q) => Gate::Cz(i, q.0 as int),
    }
}

spec fn safe(w: Circuit, a: QubitId, n: int) -> bool {
    a.0 < n && forall|j: int| 0 <= j < w.len() ==> legal(unit(#[trigger] w[j], a), n)
}

proof fn extend_safe(w: Circuit, a: QubitId, n: int, p: Pauli, q: QubitId)
    requires safe(w, a, n), q.0 < n, q != a,
    ensures safe(extend(w, p, q), a, n),
{
    let v = extend(w, p, q);
    assert forall|j: int| 0 <= j < v.len() implies legal(unit(#[trigger] v[j], a), n) by {
        if j < w.len() { assert(w[j] == v[j]); }
    }
}

proof fn safe_plan(t: Terms, a: QubitId, n: int, k: int)
    requires a.0 < n, valid(t, n), separate(t, a.0 as int), 0 <= k <= t.len(),
    ensures safe(prefix(t, k), a, n),
    decreases t.len()-k,
{
    if k < t.len() {
        safe_plan(t, a, n, k+1);
        extend_safe(prefix(t, k+1), a, n, t[k].0, t[k].1);
    } else { assert(seq![a][0] == a); }
}

proof fn safe_check(t: Terms, a: QubitId, n: int)
    requires a.0 < n, valid(t, n), separate(t, a.0 as int),
    ensures safe(circuit(t), a, n),
{
    safe_plan(t, a, n, 0);
    let w = circuit(t);
    assert forall|j: int| 0 <= j < w.len() implies legal(unit(#[trigger] w[j], a), n) by {
        if j < w.len()-1 { assert(w[j] == prefix(t, 0)[j]); }
        else { assert(seq![a][0] == a); }
    }
}

spec fn insert(p: Label, r: (Pauli, QubitId)) -> Label {
    let (s, q) = r;
    let j = q.0 as int;
    p.update(j, Site { x: p[j].x != (s is X || s is Y), z: p[j].z != (s is Z || s is Y) })
}

spec fn inject(p: Label, t: Terms, k: int) -> Label
    decreases k,
{
    if k <= 0 { p } else { insert(inject(p, t, k-1), t[k-1]) }
}

spec fn slot(b: SyndromeFaults, j: int) -> Terms {
    if 0 <= j < b.paulis.len() { b.paulis@[j].paulis@ } else { seq![] }
}

spec fn well_formed(b: SyndromeFaults, w: Circuit, n: int) -> bool {
    b.paulis.len() <= w.len()+1 && forall|j: int| 0 <= j < b.paulis.len() ==>
        valid((#[trigger] b.paulis@[j]).paulis@, n)
}

// Slot k acts immediately after the first k elementary gates.
spec fn propagate(p: Label, w: Circuit, a: QubitId, b: SyndromeFaults, k: int) -> Label
    decreases k,
{
    let h = if k <= 0 { p } else { act(unit(w[k-1], a), propagate(p, w, a, b, k-1)) };
    inject(h, slot(b, k), slot(b, k).len() as int)
}

spec fn at_read(p: Label, a: QubitId, c: PauliString, b: SyndromeFaults) -> Label {
    let w = circuit(c.paulis@);
    propagate(p, w, a, b, w.len() as int)
}

spec fn discard(p: Label, a: QubitId) -> Label { p.update(a.0 as int, empty()) }

spec fn valid_row(c: Checks, b: Seq<SyndromeFaults>, n: int) -> bool {
    b.len() == c.len() && forall|j: int| 0 <= j < c.len() ==>
        well_formed(#[trigger] b[j], circuit(c[j].paulis@), n)
}

spec fn ready_noise(c: Checks, z: Faults, n: int, a: QubitId) -> bool {
    &&& a.0 < n && accepted(c, n) && data(c, a.0 as int)
    &&& forall|i: int| 0 <= i < z.len() ==> valid_row(c, (#[trigger] z[i])@, n)
}

spec fn row(p: Label, a: QubitId, c: Checks, b: Seq<SyndromeFaults>, k: int) -> (Label, Bits)
    decreases k,
{
    if k <= 0 { (p, seq![]) } else {
        let (e, r) = row(p, a, c, b, k-1);
        let h = at_read(e, a, c[k-1], b[k-1]);
        (discard(h, a), r.push(h[a.0 as int].x != b[k-1].readout_flip))
    }
}

spec fn track(n: int, a: QubitId, c: Checks, z: Faults, k: int) -> (Label, Seq<Bits>)
    decreases k,
{
    if k <= 0 { (target(n, n), seq![]) } else {
        let (p, r) = track(n, a, c, z, k-1);
        let (e, v) = row(p, a, c, z[k-1]@, c.len() as int);
        (e, r.push(v))
    }
}

spec fn bits(v: Seq<Vec<bool>>) -> Seq<Bits> { Seq::new(v.len(), |j:int| v[j]@) }


spec fn plans_for(plans: Seq<Vec<PulseOp>>, c: Checks) -> bool {
    plans.len() == c.len() && forall|i: int| 0 <= i < c.len() ==>
        (#[trigger] plans[i])@ == circuit(c[i].paulis@)
}

fn snapshot_flips(v: &Vec<Vec<bool>>) -> (out: Ghost<Seq<Vec<bool>>>)
    ensures out@ == v@,
{ Ghost(v@) }

} // verus!
