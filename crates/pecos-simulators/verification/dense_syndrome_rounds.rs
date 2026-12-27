// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Relate each round to the direct product executor and compose the rounds.
use super::*;
#[path = "dense_noise.rs"]
mod noise;
#[path = "dense_syndrome_repeat.rs"]
mod repeat;
use crate::mz_selection::column as x_column;
include!(env!("PECOS_SYNDROME_ROUNDS"));

verus! {

spec fn data(c: Checks, a: int) -> bool {
    forall|j: int| 0 <= j < c.len() ==> separate((#[trigger] c[j]).paulis@, a)
}

spec fn fresh(f: Ket, n: int, a: int) -> bool {
    0 <= a < n && clean_wire(f, n, a)
}

// A clean ancilla cannot admit a random read. Prove this direction
// as well, so a check that always rejects would fail verification.
proof fn fixed_zero(s: State, f: Ket, a: int)
    requires sound(s), represents(s, f), fresh(f, s.n, a),
    ensures clear(x_column(s.s.x, s.n, a)), norm(project(f, a, false), s.n) == norm(f, s.n),
{
    let n = s.n;
    let m = x_column(s.s.x, n, a);
    assert forall|x: Bits| x.len() == n implies #[trigger] project(f, a, false)(x) == f(x) by {}
    projector::replace(s, project(f, a, false), f);
    packed_column(s.s.x, n, a);
    assert forall|j: int| 0 <= j < n implies !#[trigger] selected(m, j) by {
        column_bit(s.s.x, n, a, j);
        if selected(m, j) {
            let p = generator(s, j, false);
            assert(p.0[a].x);
            mass::half(f, p, a, false);
        }
    }
    crate::mz_selection::zero_column(m, n);
}

proof fn fixed_result(s: State, f: Ket, a: int, r: MeasurementResult)
    requires sound(s), represents(s, f), read(s, s, a, r), r.is_deterministic,
    ensures fresh(f, s.n, a) == !r.outcome,
{
    acc::fixed(s, f, a, r);
    mass::certain(f, s.n, a, r.outcome);
    if r.outcome {
        if fresh(f, s.n, a) { fixed_zero(s, f, a); }
    } else {
        assert forall|x: Bits| x.len() == s.n && x[a] implies #[trigger] f(x) == zero() by {
            assert(project(f, a, false)(x) == f(x));
        }
    }
}

// Corrections may affect any data wire, including entangled spectators.
proof fn untouched(t: Terms, n: int, a: int, f: Ket, k: int)
    requires valid(t, n), separate(t, a), fresh(f, n, a), 0 <= k <= t.len(),
    ensures fresh(prepare(f, t, k), n, a),
    decreases k,
{
    if k > 0 {
        untouched(t, n, a, f, k-1);
        let (p, q) = t[k-1];
        let g = Gate::Pauli(q.0 as int, p is X || p is Y, p is Y || p is Z);
        assert forall|x: Bits| x.len() == n && x[a] implies #[trigger] prepare(f, t, k)(x) == zero() by {
            mono::inverse_at(g, x);
            assert(perm(g, x)[a]);
            assert(prepare(f, t, k-1)(perm(g, x)) == zero());
        }
    }
}

spec fn corrected_input(f: Ket, d: PauliString) -> Ket {
    prepare(f, d.paulis@, d.paulis@.len() as int)
}

proof fn one(a: State, b: State, f: Ket, c: Checks, r: Log, tape: Seq<u32>, before: Seq<u32>, left: Seq<u32>,
    value: MeasurementResult, j: int)
    requires
        a.n == b.n, norm(f, a.n) > 0real, r.len() < c.len(), joint(a, f, c, r, tape, before),
        follows(before, left, relabel(value, c[r.len() as int].phase is MinusOne)),
        branch(b, operator(c[r.len() as int], a.n), posterior(f, c, a.n, r), value),
        fresh(projected(operator(c[r.len() as int], a.n), posterior(f, c, a.n, r), value.outcome), a.n, j),
    ensures joint(b, f, c, r.push(value), tape, left), fresh(posterior(f, c, a.n, r.push(value)), a.n, j),
{
    record(a, b, f, c, r, tape, before, left, value);
    assert(r.push(value).drop_last() =~= r);
}

type Rounds = Seq<Log>;
type Words = Seq<u32>;

spec fn reports_of(rows: Seq<Vec<MeasurementResult>>) -> Rounds {
    Seq::new(rows.len(), |k: int| rows[k]@)
}

spec fn inputs(c: Checks, d: Checks, n: int, a: int) -> bool {
    &&& 0 <= a < n && accepted(c, n) && data(c, a) && data(d, a)
    &&& forall|j: int| 0 <= j < d.len() ==> valid((#[trigger] d[j]).paulis@, n)
}

// Only physical single-site Paulis and direct projectors occur here.
spec fn state_after(f: Ket, n: int, c: Checks, d: Checks, r: Rounds) -> Ket
    decreases r.len(),
{
    if r.len() == 0 { f } else {
        let prev = state_after(f, n, c, d, r.drop_last());
        posterior(corrected_input(prev, d[r.len()-1]), c, n, r.last())
    }
}

spec fn weight(r: Rounds) -> real
    decreases r.len(),
{
    if r.len() == 0 { 1real } else {
        weight(r.drop_last()) * sample::likelihood(r.last(), r.last().len() as int)
    }
}

spec fn path(f: Ket, n: int, c: Checks, d: Checks, r: Rounds, tape: Words, left: Words) -> bool
    decreases r.len(),
{
    if r.len() == 0 { tape == left } else {
        let prev = r.drop_last();
        let g = corrected_input(state_after(f, n, c, d, prev), d[r.len()-1]);
        &&& r.last().len() == c.len()
        &&& 0real < norm(g, n)
        &&& conditional(g, c, n, r.last())
        &&& exists|mid: Words| path(f, n, c, d, prev, tape, mid)
            && #[trigger] sampled(mid, left, unsigned(c, r.last()))
    }
}

spec fn run(a: State, f: Ket, c: Checks, d: Checks, r: Rounds, tape: Words, left: Words) -> bool {
    let h = state_after(f, a.n, c, d, r);
    &&& represents(a, h)
    &&& norm(f, a.n) > 0real
    &&& norm(h, a.n)/norm(f, a.n) == weight(r)
    &&& path(f, a.n, c, d, r, tape, left)
}

proof fn initial_run(a: State, f: Ket, c: Checks, d: Checks, tape: Words)
    requires represents(a, f),
    ensures run(a, f, c, d, seq![], tape, tape),
{
    sample::chain_rule(norm(f, a.n), norm(f, a.n), norm(f, a.n));
}

proof fn extend_run(a: State, b: State, f: Ket, c: Checks, d: Checks, rows: Seq<Vec<MeasurementResult>>,
    more: Seq<Vec<MeasurementResult>>, tape: Words, before: Words, after: Words)
    requires
        a.n == b.n, rows.len() < d.len(), more.len() == rows.len()+1,
        more.take(rows.len() as int) == rows, more.last()@.len() == c.len(),
        run(a, f, c, d, reports_of(rows), tape, before),
        ({
            let h = state_after(f, a.n, c, d, reports_of(rows));
            let g = corrected_input(h, d[rows.len() as int]);
            &&& norm(g, a.n) == norm(h, a.n)
            &&& joint(b, g, c, more.last()@, before, after)
        }),
    ensures
        run(b, f, c, d, reports_of(more), tape, after),
        state_after(f, a.n, c, d, reports_of(more)) ==
            posterior(corrected_input(state_after(f, a.n, c, d, reports_of(rows)), d[rows.len() as int]),
                c, a.n, more.last()@),
{
    let n = a.n;
    let r = reports_of(rows);
    let z = reports_of(more);
    assert(z.drop_last() =~= r);
    assert(z.last() == more.last()@);
    let h = state_after(f, n, c, d, r);
    let g = corrected_input(h, d[r.len() as int]);
    let v = posterior(g, c, n, z.last());
    sample::chain_rule(norm(f, n), norm(h, n), norm(v, n));
    assert(exists|mid: Words| path(f, n, c, d, r, tape, mid)
        && #[trigger] sampled(mid, after, unsigned(c, z.last()))) by {
        assert(sampled(before, after, unsigned(c, z.last())));
    }
}

// Probability of the positive eigenspace distinguishes the two fixed
// answers and the random case. In the last case the same word selects
// the same unsigned result, even for a negative observable.
proof fn unique_bit(x: MeasurementResult, y: MeasurementResult, d: bool, w: Words, u: Words, v: Words)
    requires
        probability(x, false) == probability(y, false),
        follows(w, u, relabel(x, d)), follows(w, v, relabel(y, d)),
    ensures x == y, u == v,
{
    if x.is_deterministic {} else if w.len() == 0 {}
}

proof fn unique_log(f: Ket, c: Checks, n: int, x: Log, y: Log, tape: Words, u: Words, v: Words)
    requires
        x.len() == y.len() <= c.len(), conditional(f, c, n, x), conditional(f, c, n, y),
        sampled(tape, u, unsigned(c, x)), sampled(tape, v, unsigned(c, y)),
    ensures x == y, u == v,
    decreases x.len(),
{
    if x.len() > 0 {
        let l = unsigned(c, x);
        let r = unsigned(c, y);
        let a = choose|mid: Words| #[trigger] follows(mid, u, l.last()) && sampled(tape, mid, l.drop_last());
        let b = choose|mid: Words| #[trigger] follows(mid, v, r.last()) && sampled(tape, mid, r.drop_last());
        assert(l.drop_last() =~= unsigned(c, x.drop_last()));
        assert(r.drop_last() =~= unsigned(c, y.drop_last()));
        unique_log(f, c, n, x.drop_last(), y.drop_last(), tape, a, b);
        let g = posterior(f, c, n, x.drop_last());
        let p = operator(c[x.len()-1], n);
        assert(norm(projected(p, g, false), n)/norm(g, n) == probability(x.last(), false));
        assert(norm(projected(p, g, false), n)/norm(g, n) == probability(y.last(), false));
        unique_bit(x.last(), y.last(), c[x.len()-1].phase is MinusOne, a, u, v);
        assert(x.drop_last().push(x.last()) =~= x);
        assert(y.drop_last().push(y.last()) =~= y);
    } else { assert(x =~= y); }
}

proof fn unique_path(f: Ket, n: int, c: Checks, d: Checks, x: Rounds, y: Rounds, tape: Words, u: Words, v: Words)
    requires x.len() == y.len() <= d.len(),
        path(f, n, c, d, x, tape, u), path(f, n, c, d, y, tape, v),
    ensures x == y, u == v,
    decreases x.len(),
{
    if x.len() > 0 {
        let a = choose|mid: Words| path(f, n, c, d, x.drop_last(), tape, mid)
            && #[trigger] sampled(mid, u, unsigned(c, x.last()));
        let b = choose|mid: Words| path(f, n, c, d, y.drop_last(), tape, mid)
            && #[trigger] sampled(mid, v, unsigned(c, y.last()));
        unique_path(f, n, c, d, x.drop_last(), y.drop_last(), tape, a, b);
        let h = state_after(f, n, c, d, x.drop_last());
        unique_log(corrected_input(h, d[x.len()-1]), c, n, x.last(), y.last(), a, u, v);
        assert(x.drop_last().push(x.last()) =~= x);
        assert(y.drop_last().push(y.last()) =~= y);
    } else { assert(x =~= y); }
}

// Execute the extracted public direct batch once per correction. It
// starts and flushes a fresh frame every round and never uses the ancilla.
fn direct_rounds(sim: &mut Machine, checks: &[PauliString], corrections: &[PauliString],
    Ghost(f): Ghost<Ket>) -> (log: Vec<Vec<MeasurementResult>>)
    requires
        old(sim).ready(), represents(old(sim).model(), f), accepted(checks@, old(sim).model().n),
        forall|i: int| 0 <= i < corrections.len() ==>
            valid((#[trigger] corrections@[i]).paulis@, old(sim).model().n),
    ensures
        final(sim).ready(), final(sim).num_qubits == old(sim).num_qubits, log.len() == corrections.len(),
        run(final(sim).model(), f, checks@, corrections@, reports_of(log@), old(sim).choices@, final(sim).choices@),
{
    let ghost n = sim.model().n;
    let ghost tape = sim.choices@;
    let mut result: Vec<Vec<MeasurementResult>> = Vec::new();
    proof {
        assert(reports_of(result@) =~= Seq::<Log>::empty());
        initial_run(sim.model(), f, checks@, corrections@, tape);
    }
    for j in 0..corrections.len()
        invariant
            j <= corrections.len(), result.len() == j, sim.ready(), sim.num_qubits == n,
            accepted(checks@, n),
            forall|i: int| 0 <= i < corrections.len() ==> valid((#[trigger] corrections@[i]).paulis@, n),
            run(sim.model(), f, checks@, corrections@, reports_of(result@), tape, sim.choices@),
    {
        let ghost a = sim.model();
        let ghost prev = result@;
        let ghost before = sim.choices@;
        let ghost h = state_after(f, n, checks@, corrections@, reports_of(prev));
        let row = sim.measure_pauli_products_with_frame(&corrections[j], checks, Ghost(h)).unwrap();
        result.push(row);
        proof {
            assert(result@.take(j as int) =~= prev);
            extend_run(a, sim.model(), f, checks@, corrections@, prev, result@, tape, before, sim.choices@);
        }
    }
    result
}

proof fn equal_density(a: State, b: State, f: Ket)
    requires sound(a), sound(b), a.n == b.n, represents(a, f), represents(b, f),
    ensures forall|x: Bits, y: Bits| x.len() == y.len() == a.n ==>
        #[trigger] post::density(a, x, y) == post::density(b, x, y),
{
    assert forall|x: Bits, y: Bits| x.len() == y.len() == a.n implies
        #[trigger] post::density(a, x, y) == post::density(b, x, y) by {
        post::well_defined(a, f, x, y);
        post::well_defined(b, f, x, y);
    }
}

// Compare actual calls from any two representations of the same
// register, including a shared clean ancilla. No fairness premise.
fn compare(extract: &mut Machine, direct: &mut Machine, ancilla: QubitId,
    checks: &[PauliString], corrections: &[PauliString], Ghost(f): Ghost<Ket>)
    -> (out: (Vec<Vec<MeasurementResult>>, Vec<Vec<MeasurementResult>>))
    requires
        old(extract).ready(), old(direct).ready(), old(extract).num_qubits == old(direct).num_qubits,
        old(extract).choices@ == old(direct).choices@,
        represents(old(extract).model(), f), represents(old(direct).model(), f),
        fresh(f, old(extract).model().n, ancilla.0 as int),
        inputs(checks@, corrections@, old(extract).model().n, ancilla.0 as int),
    ensures ({
        let n = old(extract).model().n;
        let r = reports_of(out.0@);
        let g = state_after(f, n, checks@, corrections@, r);
        &&& final(extract).ready() && final(direct).ready()
        &&& final(extract).model().n == final(direct).model().n == n
        &&& r.len() == corrections.len() && r == reports_of(out.1@)
        &&& final(extract).choices@ == final(direct).choices@
        &&& fresh(g, n, ancilla.0 as int)
        &&& norm(g, n)/norm(f, n) == weight(r)
        &&& represents(final(extract).model(), g) && represents(final(direct).model(), g)
        &&& forall|x: Bits, y: Bits| x.len() == y.len() == n ==>
            #[trigger] post::density(final(extract).model(), x, y) == post::density(final(direct).model(), x, y)
    }),
{
    let ghost n = extract.model().n;
    let ghost tape = extract.choices@;
    let a = extract.extract_syndrome_rounds(ancilla, checks, corrections, Ghost(f)).unwrap();
    let b = direct_rounds(direct, checks, corrections, Ghost(f));
    proof {
        let r = reports_of(a@);
        unique_path(f, n, checks@, corrections@, r, reports_of(b@), tape, extract.choices@, direct.choices@);
        equal_density(extract.model(), direct.model(), state_after(f, n, checks@, corrections@, r));
    }
    (a, b)
}
} // verus!
