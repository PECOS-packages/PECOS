// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Repeated commuting syndrome checks are deterministic after the
//! first round. Each intervening data Pauli toggles just the checks
//! with an odd number of local anticommutations.
use super::*;
use projector::negate_label;

verus! {

proof fn overlap_step(p: Label, r: Label, q: int, k: int)
    requires 0 <= q < p.len() == r.len(), 0 <= k <= p.len(),
        p == r.update(q, p[q]), !r[q].x,
    ensures overlap(p, k) == (overlap(r, k) != (q < k && p[q].x && p[q].z)),
    decreases k,
{
    if k > 0 {
        overlap_step(p, r, q, k-1);
        if q != k-1 { assert(p[k-1] == r[k-1]); }
    }
}

proof fn no_y(n: int, k: int)
    requires 0 <= k <= n,
    ensures !overlap(target(n, n), k),
    decreases k,
{
    if k > 0 { no_y(n, k-1); }
}

proof fn hermitian(t: Terms, n: int, k: int)
    requires valid(t, n), n >= 0, 0 <= k <= t.len(),
    ensures ({
        let p = gather::tail(t, n, k);
        p.0.len() == n && p.1.1 == overlap(p.0, n)
    }),
    decreases t.len()-k,
{
    if k == t.len() {
        gather::empty_tail(t, n);
        no_y(n, n);
    } else {
        hermitian(t, n, k+1);
        gather::prepend(t, n, k);
        let p = gather::tail(t, n, k);
        let r = gather::tail(t, n, k+1);
        overlap_step(p.0, r.0, t[k].1.0 as int, n);
    }
}

proof fn acquired(f: Ket, p: Signed, v: bool)
    requires p.1.1 == overlap(p.0, p.0.len() as int),
    ensures fixes(projected(p, f, v), negate_label(p, v)),
{
    let s = negate_label(p, v);
    let g = projected(p, f, v);
    projector::sign_swap(p, f, v);
    assert(projected(s, f, false) == g);
    exist::involution(s, f);
    let h = exist::grow(s, f);
    assert forall|x: Bits| x.len() == s.0.len() implies #[trigger] eigen(g, s, x) by {
        assert(eigen(h, s, x));
        let y = basis_flip(s, x);
        assert(g(x) == half(h(x)) && g(y) == half(h(y)));
    }
}

proof fn fixed_action(f: Ket, s: Signed, x: Bits)
    requires fixes(f, s), s.0.len() == x.len(),
    ensures exist::apply(s, f)(x) == f(x),
{
    exist::permute(s, f, x);
    assert(eigen(f, s, basis_flip(s, x)));
}

// Commuting measurements preserve previously acquired eigenvalues
// even if some of the other measurements do not commute with each other.
proof fn survives(f: Ket, s: Signed, p: Signed, v: bool)
    requires fixes(f, s), s.0.len() == p.0.len(), !pair(s.0, p.0, p.0.len() as int),
    ensures fixes(projected(p, f, v), s),
{
    let h = projected(p, f, v);
    assert forall|x: Bits| x.len() == s.0.len() implies #[trigger] eigen(h, s, x) by {
        let y = basis_flip(s, x);
        exist::permute(s, h, x);
        fixed_action(f, s, y);
        fixed_action(f, s, basis_flip(p, y));
        projector::through_frame(p, s, f, v, y);
        assert(projected(p, exist::apply(s, f), v)(y) == h(y));
    }
}

pub(super) open spec fn compatible(c: Checks, n: int, j: int) -> bool {
    let s = operator(c[j], n);
    forall|i: int| 0 <= i < c.len() && i != j ==>
        !pair(s.0, operator(#[trigger] c[i], n).0, n)
}

proof fn retained(f: Ket, c: Checks, n: int, r: Log, j: int)
    requires accepted(c, n), compatible(c, n, j), 0 <= j < r.len() <= c.len(), n > 0,
    ensures fixes(posterior(f, c, n, r), negate_label(operator(c[j], n), r[j].outcome)),
    decreases r.len(),
{
    let k = r.len() - 1;
    let p = operator(c[k], n);
    let prev = r.drop_last();
    let g = posterior(f, c, n, prev);
    hermitian(c[k].paulis@, n, 0);
    if j == k {
        acquired(g, p, r.last().outcome);
    } else {
        retained(f, c, n, prev, j);
        hermitian(c[j].paulis@, n, 0);
        assert(prev[j] == r[j]);
        survives(g, negate_label(operator(c[j], n), r[j].outcome), p, r.last().outcome);
    }
}

pub(super) open spec fn anti(p: Signed, t: Terms, k: int) -> bool
    decreases k,
{
    if k <= 0 { false } else {
        let (axis, q) = t[k-1];
        let s = p.0[q.0 as int];
        let x = axis is X || axis is Y;
        let z = axis is Y || axis is Z;
        anti(p, t, k-1) != ((x && s.z) != (z && s.x))
    }
}

proof fn correct(f: Ket, p: Signed, v: bool, t: Terms, k: int)
    requires fixes(f, negate_label(p, v)), 0 <= k <= t.len(), valid(t, p.0.len() as int),
    ensures fixes(prepare(f, t, k), negate_label(p, v != anti(p, t, k))),
    decreases k,
{
    if k > 0 {
        correct(f, p, v, t, k-1);
        let (axis, q) = t[k-1];
        let g = Gate::Pauli(q.0 as int, axis is X || axis is Y, axis is Y || axis is Z);
        let s = negate_label(p, v != anti(p, t, k-1));
        mono::transfer(prepare(f, t, k-1), g, s);
        assert(act(g, p.0) =~= p.0);
    }
}

#[verifier::nonlinear]
proof fn positive_ratio(x: real, y: real)
    requires y > 0real, x/y > 0real,
    ensures x > 0real,
{}

// The observed prefix always has positive probability, so its state
// can be used as the denominator of the next conditional probability.
pub(super) proof fn positive(f: Ket, c: Checks, n: int, r: Log)
    requires norm(f, n) > 0real, r.len() <= c.len(), conditional(f, c, n, r),
    ensures norm(posterior(f, c, n, r), n) > 0real,
    decreases r.len(),
{
    if r.len() > 0 {
        positive(f, c, n, r.drop_last());
        let g = posterior(f, c, n, r.drop_last());
        let p = operator(c[r.len()-1], n);
        let h = projected(p, g, r.last().outcome);
        assert(norm(h, n)/norm(g, n) == probability(r.last(), r.last().outcome));
        positive_ratio(norm(h, n), norm(g, n));
    }
}

proof fn certain(f: Ket, p: Signed, v: bool)
    requires fixes(f, negate_label(p, v)), norm(f, p.0.len() as int) > 0real,
    ensures norm(projected(p, f, v), p.0.len() as int)/norm(f, p.0.len() as int) == 1real,
{
    let n = p.0.len() as int;
    let s = negate_label(p, v);
    projector::sign_swap(p, f, v);
    assert(projected(s, f, false) == projected(p, f, v));
    assert forall|x: Bits| x.len() == n implies #[trigger] projected(p, f, v)(x) == f(x) by {
        fixed_action(f, s, x);
    }
    projector::sum_equal(projected(p, f, v), f, n, seq![]);
    ratio(norm(f, n), norm(f, n));
}

proof fn known(f: Ket, c: Checks, n: int, r: Log, j: int, v: bool)
    requires accepted(c, n), compatible(c, n, j), r.len() <= j < c.len(), n > 0,
        fixes(f, negate_label(operator(c[j], n), v)),
    ensures fixes(posterior(f, c, n, r), negate_label(operator(c[j], n), v)),
    decreases r.len(),
{
    if r.len() > 0 {
        let k = r.len()-1;
        known(f, c, n, r.drop_last(), j, v);
        hermitian(c[j].paulis@, n, 0);
        hermitian(c[k].paulis@, n, 0);
        survives(posterior(f, c, n, r.drop_last()), negate_label(operator(c[j], n), v),
            operator(c[k], n), r.last().outcome);
    }
}

proof fn determined(f: Ket, c: Checks, n: int, r: Log, j: int, v: bool)
    requires accepted(c, n), compatible(c, n, j), 0 <= j < r.len() <= c.len(), n > 0,
        fixes(f, negate_label(operator(c[j], n), v)), norm(f, n) > 0real, conditional(f, c, n, r),
    ensures r[j].is_deterministic && r[j].outcome == v,
    decreases r.len(),
{
    let prev = r.drop_last();
    if j < prev.len() {
        determined(f, c, n, prev, j, v);
        assert(prev[j] == r[j]);
    } else {
        known(f, c, n, prev, j, v);
        positive(f, c, n, prev);
        let p = operator(c[j], n);
        let g = posterior(f, c, n, prev);
        hermitian(c[j].paulis@, n, 0);
        certain(g, p, v);
        assert(norm(projected(p, g, v), n)/norm(g, n) == probability(r.last(), v));
    }
}

// Both implementations establish path. In either record a check
// commuting with every other check changes iff the correction flips it.
pub(super) proof fn repeats(f: Ket, n: int, c: Checks, d: Checks, r: Rounds, tape: Words, left: Words, j: int, k: int)
    requires n > 0, accepted(c, n), compatible(c, n, j), 0 <= j < c.len(),
        forall|i: int| 0 <= i < d.len() ==> valid((#[trigger] d[i]).paulis@, n),
        1 <= k < r.len() <= d.len(), path(f, n, c, d, r, tape, left),
    ensures r[k-1].len() == r[k].len() == c.len(), r[k][j].is_deterministic,
        r[k][j].outcome == (r[k-1][j].outcome !=
            anti(operator(c[j], n), d[k].paulis@, d[k].paulis@.len() as int)),
    decreases r.len(),
{
    let prev = r.drop_last();
    let mid = choose|mid: Words| path(f, n, c, d, prev, tape, mid)
        && #[trigger] sampled(mid, left, unsigned(c, r.last()));
    if k < prev.len() {
        repeats(f, n, c, d, prev, tape, mid, j, k);
        assert(prev[k] == r[k] && prev[k-1] == r[k-1]);
    } else {
        let p = operator(c[j], n);
        let h = state_after(f, n, c, d, prev);
        let g = corrected_input(h, d[k]);
        let x = corrected_input(state_after(f, n, c, d, prev.drop_last()), d[k-1]);
        let v = prev.last()[j].outcome;
        assert(prev.last() == r[k-1]);
        retained(x, c, n, prev.last(), j);
        hermitian(c[j].paulis@, n, 0);
        let t = d[k].paulis@;
        correct(h, p, v, t, t.len() as int);
        determined(g, c, n, r.last(), j, v != anti(p, t, t.len() as int));
    }
}
} // verus!
