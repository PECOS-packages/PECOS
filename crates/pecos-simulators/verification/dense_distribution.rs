// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Average over independent fair high bits. Read the last bit first,
//! as in Machine. Deterministic measurements leave the tape untouched.
//! The reference sum branches on projections, never on an RNG tape.
use super::*;

verus! {

pub(super) type Reward = spec_fn(Branch) -> real;
pub(super) type Statistic = spec_fn(Bits) -> real;

pub(super) open spec fn average(k: int, f: Statistic) -> real
    decreases k,
{
    if k <= 0 { f(seq![]) } else {
        (average(k-1, |t: Bits| f(t.push(false))) + average(k-1, |t: Bits| f(t.push(true)))) / 2real
    }
}

pub(super) proof fn ext(k: int, f: Statistic, g: Statistic)
    requires 0 <= k, forall|t: Bits| t.len() == k ==> #[trigger] f(t) == #[trigger] g(t),
    ensures average(k, f) == average(k, g),
    decreases k,
{
    if k > 0 {
        ext(k-1, |t: Bits| f(t.push(false)), |t: Bits| g(t.push(false)));
        ext(k-1, |t: Bits| f(t.push(true)), |t: Bits| g(t.push(true)));
    }
}

pub(super) proof fn bounds(k: int, f: Statistic, lo: real, hi: real)
    requires 0 <= k, forall|t: Bits| t.len() == k ==> lo <= #[trigger] f(t) <= hi,
    ensures lo <= average(k, f) <= hi,
    decreases k,
{
    if k > 0 {
        bounds(k-1, |t: Bits| f(t.push(false)), lo, hi);
        bounds(k-1, |t: Bits| f(t.push(true)), lo, hi);
    }
}

// A sufficient budget. A deterministic read will not actually draw.
pub(super) open spec fn budget(p: Script) -> nat
    decreases p.len(),
{
    if p.len() == 0 { 0nat } else {
        budget(p.skip(1)) + if p[0] is Read { 1nat } else { 0nat }
    }
}

pub(super) open spec fn observe(p: Script, n: int, b: Branch, r: Reward) -> Statistic {
    |t: Bits| r(execute(p, n, Cursor { state: b, bits: t }).state)
}

// Sum over every joint history. A zero-norm prefix contributes zero
// without requiring a posterior state, even when the suffix is nonempty.
pub(super) open spec fn ideal(p: Script, n: int, b: Branch, r: Reward) -> real
    decreases p.len(),
{
    if norm(b.ket, n) == 0real { 0real }
    else if p.len() == 0 { norm(b.ket, n)*r(b) }
    else {
        let left = ideal(p.skip(1), n, force(p[0], n, b, false), r);
        if active_read(p[0], b) {
            left + ideal(p.skip(1), n, force(p[0], n, b, true), r)
        } else { left }
    }
}

pub(super) open spec fn checked(p: Script, n: int, b: Branch, k: int) -> bool {
    forall|t: Bits| t.len() == k ==> #[trigger] certified(p, n, Cursor { state: b, bits: t })
}

proof fn fork(p: Script, n: int, b: Branch, k: int, r: Reward, v: bool)
    requires p.len() > 0, random_read(p[0], n, b), checked(p, n, b, k), k >= 1,
    ensures
        checked(p.skip(1), n, force(p[0], n, b, v), k-1),
        (|t: Bits| observe(p, n, b, r)(t.push(v))) ==
            observe(p.skip(1), n, force(p[0], n, b, v), r),
{
    let a = force(p[0], n, b, v);
    assert forall|t: Bits| tick_step(p[0], n, Cursor { state: b, bits: #[trigger] t.push(v) })
        == (Cursor { state: a, bits: t }) by {
        assert(t.push(v).drop_last() =~= t);
    }
    assert forall|t: Bits| t.len() == k-1 implies
        #[trigger] certified(p.skip(1), n, Cursor { state: a, bits: t }) by {
        assert(certified(p, n, Cursor { state: b, bits: t.push(v) }));
    }
    assert((|t: Bits| observe(p, n, b, r)(t.push(v))) =~= observe(p.skip(1), n, a, r));
}

proof fn straight(p: Script, n: int, b: Branch, k: int, r: Reward)
    requires p.len() > 0, !random_read(p[0], n, b), checked(p, n, b, k),
    ensures ({
        let a = force(p[0], n, b, fixed_value(p[0], n, b));
        &&& checked(p.skip(1), n, a, k)
        &&& observe(p, n, b, r) == observe(p.skip(1), n, a, r)
    }),
{
    let a = force(p[0], n, b, fixed_value(p[0], n, b));
    assert forall|t: Bits| t.len() == k implies
        #[trigger] certified(p.skip(1), n, Cursor { state: a, bits: t }) by {
        assert(certified(p, n, Cursor { state: b, bits: t }));
    }
    assert(observe(p, n, b, r) =~= observe(p.skip(1), n, a, r));
}

#[verifier::nonlinear]
proof fn distribute(d: real, l: real, r: real, a: real, b: real)
    requires l == r, l+r == d,
    ensures d*((a+b)/2real) == l*a + r*b,
{}

pub(super) proof fn distribution(p: Script, n: int, b: Branch, k: int, r: Reward)
    requires k >= budget(p), checked(p, n, b, k),
    ensures norm(b.ket, n) * average(k, observe(p, n, b, r)) == ideal(p, n, b, r),
    decreases p.len(),
{
    let t = Seq::new(k as nat, |_: int| false);
    assert(certified(p, n, Cursor { state: b, bits: t }));
    if p.len() == 0 {
        bounds(k, observe(p, n, b, r), r(b), r(b));
    } else {
        let i = p[0];
        let tail = p.skip(1);
        let l = force(i, n, b, false);
        let u = force(i, n, b, true);
        assert(balanced(i, n, b));
        if random_read(i, n, b) {
            fork(p, n, b, k, r, false);
            fork(p, n, b, k, r, true);
            distribution(tail, n, l, k-1, r);
            distribution(tail, n, u, k-1, r);
            distribute(norm(b.ket, n), norm(l.ket, n), norm(u.ket, n),
                average(k-1, observe(tail, n, l, r)), average(k-1, observe(tail, n, u, r)));
        } else {
            straight(p, n, b, k, r);
            if fixed_value(i, n, b) {
                assert(ideal(tail, n, l, r) == 0real);
                distribution(tail, n, u, k, r);
            } else {
                if active_read(i, b) { assert(ideal(tail, n, u, r) == 0real); }
                distribution(tail, n, l, k, r);
            }
        }
    }
}

} // verus!
