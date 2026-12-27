// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Tie the original-basis statement to the methods extracted from
//! CliffordGateable and to the executor's public MX result slice.
use super::*;

verus! {

spec fn plan_for(t: Word, qs: Sites, ms: Seq<MeasurementResult>, y: bool) -> Word {
    if y { plan::my(t, qs, ms) } else { plan::mx(t, qs, ms) }
}

proof fn append_schedule(t: Word, qs: Sites, y: bool, dg: bool)
    ensures
        schedule(t, qs, y, dg) == t + schedule(seq![], qs, y, dg),
        schedule(seq![], qs, y, dg).len() == width_of(qs, y),
{
    assert(schedule(t, qs, y, dg) =~= t + schedule(seq![], qs, y, dg));
}

proof fn decompose(h: Seq<Frame>, start: int, stop: int, qs: Sites, ms: Seq<MeasurementResult>, y: bool)
    requires
        chain(h), 1 <= start <= stop <= h.len(), distinct(qs), sites_ok(qs, h[start-1].a.n),
        reports(h, start+width_of(qs, y), qs, ms),
        actions(h.take(stop)) == plan_for(actions(h.take(start)), qs, ms, y),
    ensures window(h, start, qs, ms, y), end(start, qs, y) == stop,
{
    hide(chain); hide(reports);
    let t = actions(h.take(start));
    let p = schedule(t, qs, y, false);
    let r = plan::mz(p, qs, ms);
    let a = actions(h.take(stop));
    append_schedule(t, qs, y, false);
    append_schedule(r, qs, y, true);
    assert(a == schedule(r, qs, y, true));
    assert(a =~= actions(h).take(stop));
    let j = start+width_of(qs, y);
    assert(p.len() == j && r.len() == j+qs.len());
    assert(a.take(j+qs.len()) =~= r);
    assert(r.take(j) =~= p);
    assert(actions(h).take(j) =~= p);
    assert(p.skip(start) =~= schedule(seq![], qs, y, false));
    assert(a.skip(j+qs.len()) =~= schedule(seq![], qs, y, true));
    assert(actions(h).subrange(start, j) =~= p.skip(start));
    assert(actions(h).subrange(j+qs.len(), stop) =~= a.skip(j+qs.len()));
}

// An observable statement in terms of the two endpoint states, the
// original Pauli projectors, and the returned bits and flags alone.
spec fn law(a: State, t: State, qs: Sites, ms: Seq<MeasurementResult>, y: bool) -> bool {
    let f = post::vector(a);
    let k = qs.len() as int;
    let p = sample::likelihood(ms, k);
    let g = projected(f, qs, ms, y, k);
    &&& qs.len() == ms.len() && t.n == a.n
    &&& represents(a, f) && represents(t, g)
    &&& p > 0real && p == norm(g, a.n) / norm(f, a.n)
    &&& forall|j: int| 0 <= j < k ==>
        norm(#[trigger] projected(f, qs, ms, y, j), a.n) > 0real
    &&& forall|j: int, b: bool| 0 <= j < k ==>
        #[trigger] weight_at(projected(f, qs, ms, y, j), a.n, y, qs[j].0 as int, b) == probability(ms[j], b)
    &&& forall|x: Bits, z: Bits| x.len() == z.len() == a.n ==>
        #[trigger] post::density(t, x, z) == post::divide(density::filtered(a, qs, ms, y, k, x, z), p)
}

proof fn conclude(h: Seq<Frame>, start: int, qs: Sites, ms: Seq<MeasurementResult>, y: bool)
    requires window(h, start, qs, ms, y),
    ensures law(h[start-1].a, h[end(start, qs, y)-1].a, qs, ms, y),
{
    hide(projected); hide(weight_at); hide(post::density); hide(sample::likelihood);
    let a = h[start-1].a;
    let t = h[end(start, qs, y)-1].a;
    let f = post::vector(a);
    let k = qs.len() as int;
    density::input(h, start);
    collapse_batch(h, start, qs, ms, y, f);
    assert forall|j: int| 0 <= j < k implies
        norm(#[trigger] projected(f, qs, ms, y, j), a.n) > 0real by {
        prefix_state(h, start, qs, ms, y, f, j);
    }
    assert forall|j: int, b: bool| 0 <= j < k implies
        #[trigger] weight_at(projected(f, qs, ms, y, j), a.n, y, qs[j].0 as int, b) == probability(ms[j], b) by {
        conditional(h, start, qs, ms, y, f, j, b);
    }
    assert forall|x: Bits, z: Bits| x.len() == z.len() == a.n implies
        #[trigger] post::density(t, x, z) ==
            post::divide(density::filtered(a, qs, ms, y, k, x, z), sample::likelihood(ms, k)) by {
        density::posterior(h, start, qs, ms, y, x, z);
    }
}

fn measure(sim: &mut Machine, qs: &[QubitId], y: bool) -> (ms: Vec<MeasurementResult>)
    requires old(sim).ready(), distinct(qs@), sites_ok(qs@, old(sim).num_qubits as int),
    ensures
        preserves(*old(sim), *final(sim)),
        law(old(sim).model(), final(sim).model(), qs@, ms@, y),
        sampled(old(sim).choices@, final(sim).choices@, ms@),
        qs.len() <= old(sim).choices@.len() ==> sample::likelihood(ms@, ms.len() as int) ==
            sample::fair_draws(old(sim).choices@.len()-final(sim).choices@.len()),
{
    let ms = if y { sim.my(qs) } else { sim.mx(qs) };
    proof {
        let h = sim.history@;
        let start = old(sim).history@.len() as int;
        assert(h.take(start) =~= old(sim).history@);
        assert(h.take(h.len() as int) =~= h);
        decompose(h, start, h.len() as int, qs@, ms@, y);
        conclude(h, start, qs@, ms@, y);
        if qs.len() <= old(sim).choices@.len() {
            sample::draws(old(sim).choices@, sim.choices@, ms@);
        }
    }
    ms
}

proof fn executor_mx(c: commands::Command, h: Seq<Frame>, ms: Seq<MeasurementResult>,
    lo: commands::Cut, hi: commands::Cut, qs: Sites)
    requires
        chain(h), commands::window(c, h, ms, lo, hi), 1 <= lo.0,
        commands::describes(c, GateType::MX, qs), distinct(qs), sites_ok(qs, h[lo.0-1].a.n),
    ensures
        0 <= lo.1 <= hi.1 <= ms.len(), hi.0 <= h.len(),
        law(h[lo.0-1].a, h[hi.0-1].a, qs, ms.subrange(lo.1, hi.1), false),
{
    hide(law); hide(chain);
    commands::measurement_interval(c, h, ms, lo, hi, GateType::MX, qs);
    let r = ms.subrange(lo.1, hi.1);
    decompose(h, lo.0, hi.0, qs, r, false);
    conclude(h, lo.0, qs, r, false);
}

} // verus!
