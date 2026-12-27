// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Sampling and joint probabilities of MZ result sequences.
use super::*;

verus! {

// On a fixed branch the word is hypothetical and both choices agree.
// Otherwise pair every u32 with its high-bit complement. This involution
// partitions the sample space into equiprobable pairs for a uniform word.
spec fn pick(m: MeasurementResult, w: u32) -> bool {
    if m.is_deterministic { m.outcome } else { high(w) }
}

spec fn mate(w: u32) -> u32 { w ^ 0x8000_0000u32 }

spec fn hit_weight(v: bool, b: bool) -> real {
    if v == b { 1real / 2real } else { 0real }
}

proof fn uniform(m: MeasurementResult, w: u32, b: bool)
    ensures
        mate(mate(w)) == w, mate(w) != w,
        hit_weight(pick(m, w), b) + hit_weight(pick(m, mate(w)), b) == probability(m, b),
{
    assert((w ^ 0x8000_0000u32) ^ 0x8000_0000u32 == w) by (bit_vector);
    assert(((w & 0x8000_0000u32) == 0) ==
        (((w ^ 0x8000_0000u32) & 0x8000_0000u32) != 0)) by (bit_vector);
    assert(high(w) != high(mate(w)));
    assert(1real/2real + 1real/2real == 1real) by (nonlinear_arith);
}

// The contract of Machine::measure gives read and follows together.
// A random read needs a fresh uniform word for a sampling interpretation.
proof fn sampled_read(a: State, t: State, q: int, m: MeasurementResult,
    before: Seq<u32>, after: Seq<u32>, f: Ket, w: u32, b: bool)
    requires
        sound(a), represents(a, f), read(a, t, q, m), follows(before, after, m),
        !m.is_deterministic ==> before.len() > 0 && before.last() == w,
    ensures
        m.outcome == pick(m, w),
        hit_weight(pick(m, w), b) + hit_weight(pick(m, mate(w)), b) == born(f, a.n, q, b),
        represents(t, project(f, q, m.outcome)),
{
    measurement(a, t, q, m, f);
    uniform(m, w, b);
}

pub(super) proof fn frame(h: Seq<Frame>, i: int, q: int, m: MeasurementResult)
    requires chain(h), 1 <= i < h.len(), h[i].effect == Effect::Read(q, m),
    ensures
        sound(h[i-1].a), read(h[i-1].a, h[i].a, q, m),
        exists|f: Ket| #[trigger] represents(h[i-1].a, f),
{
    if i > 1 { assert(transition(h[(i-1)-1].a, h[i-1])); }
    assert(transition(h[i-1].a, h[i]));
    exist::exists_ket(h[i-1].a);
}

// Apply the unnormalized projectors in the recorded order. Repeated
// sites are permitted. An empty measurement is the identity.
pub(super) open spec fn projected(f: Ket, qs: Seq<QubitId>, ms: Seq<MeasurementResult>, k: int) -> Ket
    decreases k,
{
    if k <= 0 { f } else {
        project(projected(f, qs, ms, k-1), qs[k-1].0 as int, ms[k-1].outcome)
    }
}

pub(super) open spec fn likelihood(ms: Seq<MeasurementResult>, k: int) -> real
    decreases k,
{
    if k <= 0 { 1real } else {
        likelihood(ms, k-1) * probability(ms[k-1], ms[k-1].outcome)
    }
}

#[verifier::nonlinear]
pub(super) proof fn chain_rule(x: real, y: real, z: real)
    requires x > 0real, y > 0real, z > 0real,
    ensures (y/x)*(z/y) == z/x, x/x == 1real, z/x > 0real,
{}

pub(super) proof fn sequence(h: Seq<Frame>, start: int, qs: Seq<QubitId>, ms: Seq<MeasurementResult>, f: Ket, k: int)
    requires
        chain(h), reports(h, start, qs, ms), 1 <= start, 0 <= k <= ms.len(),
        represents(h[start-1].a, f),
    ensures ({
        let n = h[start-1].a.n;
        let t = h[start+k-1].a;
        let g = projected(f, qs, ms, k);
        &&& t.n == n && sound(t) && represents(t, g)
        &&& likelihood(ms, k) == norm(g, n) / norm(f, n)
        &&& likelihood(ms, k) > 0real
        &&& forall|u: Ket| #[trigger] represents(t, u) ==> ray::same_ray(u, g, n)
    }),
    decreases k,
{
    let n = h[start-1].a.n;
    let t = h[start+k-1].a;
    let g = projected(f, qs, ms, k);
    if k == 0 {
        if start > 1 { assert(transition(h[start-2].a, h[start-1])); }
        chain_rule(norm(f, n), norm(f, n), norm(f, n));
        assert forall|u: Ket| #[trigger] represents(t, u) implies ray::same_ray(u, g, n) by {
            ray::unique(t, u, g);
        }
    } else {
        sequence(h, start, qs, ms, f, k-1);
        let i = start+k-1;
        let q = qs[k-1].0 as int;
        let m = ms[k-1];
        let v = projected(f, qs, ms, k-1);
        assert(h[start+(k-1)].effect == Effect::Read(q, m));
        frame(h, i, q, m);
        measurement(h[i-1].a, t, q, m, v);
        assert(born(v, n, q, m.outcome) == probability(m, m.outcome));
        chain_rule(norm(f, n), norm(v, n), norm(g, n));
    }
}


// Compare actual runs from the same state on opposite members of
// an input pair. A fixed read must give the same sign in both runs.
proof fn paired_reads(a: State, t: State, u: State, q: int, m: MeasurementResult, r: MeasurementResult,
    prefix: Seq<u32>, left: Seq<u32>, right: Seq<u32>, f: Ket, w: u32, b: bool)
    requires
        sound(a), represents(a, f),
        read(a, t, q, m), follows(prefix.push(w), left, m),
        read(a, u, q, r), follows(prefix.push(mate(w)), right, r),
    ensures
        hit_weight(m.outcome, b) + hit_weight(r.outcome, b) == born(f, a.n, q, b),
        represents(t, project(f, q, m.outcome)), represents(u, project(f, q, r.outcome)),
{
    sampled_read(a, t, q, m, prefix.push(w), left, f, w, b);
    sampled_read(a, u, q, r, prefix.push(mate(w)), right, f, mate(w), b);
    assert(pick(m, mate(w)) == r.outcome);
}

pub(super) open spec fn fair_draws(k: int) -> real
    decreases k,
{
    if k <= 0 { 1real } else { fair_draws(k-1) * (1real/2real) }
}

pub(super) proof fn draws(before: Seq<u32>, after: Seq<u32>, ms: Seq<MeasurementResult>)
    requires sampled(before, after, ms), ms.len() <= before.len(),
    ensures
        after.len() <= before.len() <= after.len()+ms.len(),
        likelihood(ms, ms.len() as int) == fair_draws(before.len()-after.len()),
    decreases ms.len(),
{
    if ms.len() > 0 {
        let p = choose|p: Seq<u32>| #[trigger] follows(p, after, ms.last())
            && sampled(before, p, ms.drop_last());
        draws(before, p, ms.drop_last());
        let k = ms.len()-1;
        prefix(ms, k);
        assert(ms.take(k) =~= ms.drop_last());
        assert(p.len() > 0);
        if ms.last().is_deterministic {
            let v = likelihood(ms, k);
            assert(v*1real == v) by (nonlinear_arith);
        }
    }
}

proof fn prefix(ms: Seq<MeasurementResult>, k: int)
    requires 0 <= k <= ms.len(),
    ensures likelihood(ms.take(k), k) == likelihood(ms, k),
    decreases k,
{
    if k > 0 {
        prefix(ms, k-1);
        prefix(ms.take(k), k-1);
        assert(ms.take(k).take(k-1) =~= ms.take(k-1));
        assert(ms.take(k)[k-1] == ms[k-1]);
    }
}

// Specialize to Machine::mz with enough words for every site, even
// if every result is random. Each consumed word costs exactly one half.
proof fn batch(h: Seq<Frame>, start: int, qs: Seq<QubitId>, ms: Seq<MeasurementResult>,
    before: Seq<u32>, after: Seq<u32>, f: Ket)
    requires
        chain(h), reports(h, start, qs, ms), 1 <= start, h.len() == start+ms.len(),
        sampled(before, after, ms), ms.len() <= before.len(), represents(h[start-1].a, f),
    ensures ({
        let n = h[start-1].a.n;
        let g = projected(f, qs, ms, ms.len() as int);
        &&& represents(h.last().a, g)
        &&& norm(g, n) / norm(f, n) == fair_draws(before.len()-after.len())
        &&& forall|u: Ket| #[trigger] represents(h.last().a, u) ==> ray::same_ray(u, g, n)
    }),
{
    sequence(h, start, qs, ms, f, ms.len() as int);
    draws(before, after, ms);
}


// Apply the joint law to the slice of results returned by the public
// executor. For MX this is in the rotated basis. For MPZ it is before
// reset. For MZ and MeasureFree it spans the whole command.
#[cfg(pecos_verus_dispatch)]
proof fn public_reads(c: commands::Command, h: Seq<Frame>, ms: Seq<MeasurementResult>,
    lo: commands::Cut, hi: commands::Cut, tag: GateType, qs: Seq<QubitId>, start: int, f: Ket)
    requires
        chain(h), commands::window(c, h, ms, lo, hi), 1 <= lo.0,
        commands::describes(c, tag, qs),
        matches!(tag, GateType::MZ | GateType::MeasureFree | GateType::MX | GateType::MPZ),
        start == (if tag is MX { lo.0+1 } else { lo.0 }), represents(h[start-1].a, f),
    ensures ({
        let n = h[start-1].a.n;
        let r = ms.subrange(lo.1, hi.1);
        let g = projected(f, qs, r, qs.len() as int);
        let t = h[start+qs.len()-1].a;
        &&& 0 <= lo.1 <= hi.1 <= ms.len() && r.len() == qs.len()
        &&& start + qs.len() <= h.len()
        &&& matches!(tag, GateType::MZ | GateType::MeasureFree) ==> start + qs.len() == hi.0
        &&& represents(t, g)
        &&& likelihood(r, qs.len() as int) == norm(g, n) / norm(f, n)
        &&& forall|u: Ket| #[trigger] represents(t, u) ==> ray::same_ray(u, g, n)
    }),
{
    commands::measurement_interval(c, h, ms, lo, hi, tag, qs);
    sequence(h, start, qs, ms.subrange(lo.1, hi.1), f, qs.len() as int);
}

} // verus!
