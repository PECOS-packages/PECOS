// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Ordered joint checks. The reference ket is a product of projectors
//! applied to the physically corrected input, with no conjugating circuit.
use super::*;
#[path = "dense_syndrome.rs"]
mod syndrome;
include!(env!("PECOS_PRODUCT_API"));

verus! {

#[derive(Clone, Copy)]
enum QuarterPhase { PlusOne, MinusOne, PlusI, MinusI }

struct PauliString {
    phase: QuarterPhase,
    paulis: Vec<(Pauli, QubitId)>,
}

impl PauliString {
    fn phase(&self) -> (p: QuarterPhase)
        ensures p == self.phase,
    { self.phase }

    fn paulis(&self) -> (p:&[(Pauli, QubitId)])
        ensures p@ == self.paulis@,
    { &self.paulis }
}

type Checks = Seq<PauliString>;

spec fn admissible(p: PauliString, n: int) -> bool {
    valid(p.paulis@, n) && (p.phase is PlusOne || p.phase is MinusOne)
}

spec fn accepted(c: Checks, n: int) -> bool {
    forall|j: int| 0 <= j < c.len() ==> admissible(#[trigger] c[j], n)
}

spec fn operator(p: PauliString, n: int) -> Signed {
    signed_product(p.paulis@, n, p.phase is MinusOne)
}

// Physical correction, in sparse order, modulo its global scalar.
spec fn prepare(f: Ket, t: Terms, k: int) -> Ket
    decreases k,
{
    if k <= 0 { f } else {
        let (a, q) = t[k-1];
        apply(prepare(f, t, k-1), Gate::Pauli(q.0 as int, a is X || a is Y, a is Y || a is Z))
    }
}

proof fn correction_step(a: State, m: Mask, f: Ket, t: Terms, k: int, kind: GateType)
    requires
        0 <= k < t.len(), valid(t, a.n),
        kind == match t[k].0 { Pauli::X => GateType::X, Pauli::Y => GateType::Y, _ => GateType::Z },
        queued(a, m, kind, seq![t[k].1], prepare(f, t, k)),
    ensures represents(corrected(a, m), prepare(f, t, k+1)),
        norm(prepare(f, t, k+1), a.n) == norm(prepare(f, t, k), a.n),
{
    let (axis, q) = t[k];
    let qs = seq![q];
    let w = commands::expansion(kind, qs, plan::pairs(qs), seq![]).unwrap();
    let g = Gate::Pauli(q.0 as int, axis is X || axis is Y, axis is Y || axis is Z);
    assert(w.len() == 1 && w[0] == Effect::Unitary(g));
    reveal_with_fuel(evolve, 2);
}

spec fn posterior(f: Ket, c: Checks, n: int, r: Log) -> Ket
    decreases r.len(),
{
    if r.len() == 0 { f } else {
        let p = operator(c[r.len()-1], n);
        projected(p, posterior(f, c, n, r.drop_last()), r.last().outcome)
    }
}

spec fn unsigned(c: Checks, r: Log) -> Log
    decreases r.len(),
{
    if r.len() == 0 { seq![] } else {
        unsigned(c, r.drop_last()).push(relabel(r.last(), c[r.len()-1].phase is MinusOne))
    }
}

spec fn conditional(f: Ket, c: Checks, n: int, r: Log) -> bool
    decreases r.len(),
{
    if r.len() == 0 { true } else {
        let prev = r.drop_last();
        let g = posterior(f, c, n, prev);
        let p = operator(c[prev.len() as int], n);
        conditional(f, c, n, prev) && forall|v: bool| #[trigger] norm(projected(p, g, v), n)/norm(g, n)
            == probability(r.last(), v)
    }
}

spec fn joint(a: State, f: Ket, c: Checks, r: Log, tape: Seq<u32>, left: Seq<u32>) -> bool {
    let g = posterior(f, c, a.n, r);
    &&& represents(a, g)
    &&& conditional(f, c, a.n, r)
    &&& norm(g, a.n)/norm(f, a.n) == sample::likelihood(r, r.len() as int)
    &&& sampled(tape, left, unsigned(c, r))
}

proof fn begin(a: State, f: Ket, c: Checks, tape: Seq<u32>)
    requires represents(a, f),
    ensures joint(a, f, c, seq![], tape, tape),
{
    let x = norm(f, a.n);
    sample::chain_rule(x, x, x);
}

spec fn branch(b: State, p: Signed, f: Ket, value: MeasurementResult) -> bool {
    &&& represents(b, projected(p, f, value.outcome))
    &&& forall|v: bool| #[trigger] norm(projected(p, f, v), b.n)/norm(f, b.n) == probability(value, v)
}

proof fn record(a: State, b: State, f: Ket, c: Checks, r: Log, tape: Seq<u32>, before: Seq<u32>, left: Seq<u32>,
    value: MeasurementResult)
    requires
        a.n == b.n, norm(f, a.n) > 0real, r.len() < c.len(), joint(a, f, c, r, tape, before),
        follows(before, left, relabel(value, c[r.len() as int].phase is MinusOne)),
        branch(b, operator(c[r.len() as int], a.n), posterior(f, c, a.n, r), value),
    ensures joint(b, f, c, r.push(value), tape, left),
{
    let n = a.n;
    let p = operator(c[r.len() as int], n);
    let g = posterior(f, c, n, r);
    let h = projected(p, g, value.outcome);
    let z = r.push(value);
    assert(z.drop_last() =~= r);
    assert(norm(h, n)/norm(g, n) == probability(value, value.outcome));
    sample::chain_rule(norm(f, n), norm(g, n), norm(h, n));
    assert(z.take(r.len() as int) =~= r);
    likelihood_prefix(z, r, r.len() as int);
    let u = unsigned(c, z);
    assert(u.drop_last() =~= unsigned(c, r));
    assert(follows(before, left, u.last()));
    assert(sampled(tape, before, u.drop_last()));
}
} // verus!
