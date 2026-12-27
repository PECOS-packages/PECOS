// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! A complete signed tableau determines one ray. A diagonal Pauli
//! separating two basis strings would force one of the amplitudes to
//! vanish. Construct such a separator if the two kets disagree.
use super::*;

verus! {

spec fn diagonal(p: Signed) -> bool {
    forall|j: int| 0 <= j < p.0.len() ==> !#[trigger] p.0[j].x
}

spec fn distinguishes(p: Signed, x: Bits, y: Bits) -> bool {
    parity(p, x, x.len() as int) != parity(p, y, y.len() as int)
}

spec fn commutes(a: State, z: Signed, k: int) -> bool {
    forall|j: int| 0 <= j < k ==> !#[trigger] pair(z.0, row(tableau(a), j, false), a.n)
}

spec fn separator(a: State, z: Signed, k: int, x: Bits, y: Bits) -> bool {
    &&& z.0.len() == a.n
    &&& diagonal(z)
    &&& distinguishes(z, x, y)
    &&& commutes(a, z, k)
}

proof fn no_x(p: Signed, x: Bits)
    requires diagonal(p), x.len() == p.0.len(),
    ensures flip(p, x) == x,
{
    assert(flip(p, x) =~= x);
}

proof fn shift_sign(z: Signed, p: Signed, x: Bits)
    requires diagonal(z), x.len() == p.0.len() == z.0.len(),
    ensures ({
        let n = x.len() as int;
        parity(z, flip(p, x), n) == (parity(z, x, n) != pair(z.0, p.0, n))
    }),
{
    let n = x.len() as int;
    no_x(z, x);
    ket::signs(z, p, x, n);
    ket::signs(p, z, x, n);
    exist::crossing(z.0, p.0, n);
}

proof fn combine(a: State, l: Signed, r: Signed, x: Bits, y: Bits, k: int)
    requires
        0 <= k < a.n, x.len() == y.len() == a.n, separator(a, l, k, x, y),
        separator(a, r, k, x, flip(generator(a, k, false), y)),
        pair(l.0, row(tableau(a), k, false), a.n), pair(r.0, row(tableau(a), k, false), a.n),
    ensures separator(a, multiply(l, r), k+1, x, y),
{
    let z = multiply(l, r);
    shift_sign(r, generator(a, k, false), y);
    assert(!distinguishes(r, x, y));
    no_x(r, x);
    no_x(r, y);
    ket::signs(l, r, x, a.n);
    ket::signs(l, r, y, a.n);
    assert forall|i: int| 0 <= i < a.n implies !#[trigger] z.0[i].x by {
        assert(!l.0[i].x && !r.0[i].x);
    }
    assert forall|j: int| 0 <= j <= k implies
        !#[trigger] pair(z.0, row(tableau(a), j, false), a.n) by {
        linear(r.0, l.0, row(tableau(a), j, false), a.n);
    }
}

// The same phase must relate the amplitudes of both kets on any
// orbit of the stabilizers' X permutations.
pub(super) open spec fn related(f: Ket, g: Ket, x: Bits, y: Bits) -> bool {
    exists|s: Phase| #[trigger] turn(s, f(x)) == f(y) && turn(s, g(x)) == g(y)
}

proof fn separate(a: State, f: Ket, g: Ket, x: Bits, y: Bits, k: int) -> (z: Signed)
    requires
        sound(a), stabilized(a, f, a.n), stabilized(a, g, a.n), x.len() == y.len() == a.n,
        !related(f, g, x, y), 0 <= k <= a.n,
    ensures separator(a, z, k, x, y),
    decreases k,
{
    if k == 0 {
        assert(turn((false, false), f(x)) == f(x));
        assert(x != y);
        assert(exists|q: int| 0 <= q < a.n && #[trigger] x[q] != y[q]) by {
            if forall|q: int| 0 <= q < a.n ==> #[trigger] x[q] == y[q] { assert(x =~= y); }
        }
        let q = choose|q: int| 0 <= q < a.n && #[trigger] x[q] != y[q];
        ket::diagonal(a.n, q, false, x, a.n);
        ket::diagonal(a.n, q, false, y, a.n);
        z_at(a.n, q, false)
    } else {
        let i = k-1;
        let l = separate(a, f, g, x, y, i);
        let p = generator(a, i, false);
        if !pair(l.0, p.0, a.n) { return l; }
        let u = flip(p, y);
        if related(f, g, x, u) {
            let s = choose|s: Phase| #[trigger] turn(s, f(x)) == f(u) && turn(s, g(x)) == g(u);
            assert(fixes(f, p) && fixes(g, p));
            assert(eigen(f, p, u) && eigen(g, p, u));
            assert(flip(p, u) =~= y);
            ket::turns(factor(p, u), s, f(x));
            ket::turns(factor(p, u), s, g(x));
            assert(related(f, g, x, y));
        }
        let r = separate(a, f, g, x, u, i);
        if !pair(r.0, p.0, a.n) {
            shift_sign(r, p, y);
            r
        } else {
            combine(a, l, r, x, y, i);
            multiply(l, r)
        }
    }
}


// A Pauli commuting with all stabilizers is their product up to
// phase. Its pairings with the destabilizers give the coefficients.
proof fn expand(a: State, f: Ket, g: Ket, z: Signed, k: int) -> (p: Signed)
    requires
        sound(a), z.0.len() == a.n, stabilized(a, f, a.n), stabilized(a, g, a.n),
        0 <= k <= a.n,
    ensures
        p.0.len() == a.n, fixes(f, p), fixes(g, p),
        forall|j: int, d: bool| 0 <= j < a.n ==>
            #[trigger] pair(p.0, row(tableau(a), j, d), a.n) ==
                (d && j < k && pair(z.0, row(tableau(a), j, d), a.n)),
    decreases k,
{
    if k == 0 {
        ket::identity(a.n, f);
        ket::identity(a.n, g);
        assert forall|j: int, d: bool| 0 <= j < a.n implies
            !#[trigger] pair(target(a.n, a.n), row(tableau(a), j, d), a.n) by {
            pair_z(a.n, a.n, row(tableau(a), j, d), a.n);
        }
        z_at(a.n, a.n, false)
    } else {
        let p = expand(a, f, g, z, k-1);
        if !pair(z.0, row(tableau(a), k-1, true), a.n) { return p; }
        let r = generator(a, k-1, false);
        ket::both(f, r, p);
        ket::both(g, r, p);
        let u = multiply(r, p);
        assert forall|j: int, d: bool| 0 <= j < a.n implies
            #[trigger] pair(u.0, row(tableau(a), j, d), a.n) ==
                (d && j < k && pair(z.0, row(tableau(a), j, d), a.n)) by {
            linear(p.0, r.0, row(tableau(a), j, d), a.n);
        }
        u
    }
}

proof fn single_sign(p: Signed, f: Ket, x: Bits)
    requires diagonal(p), x.len() == p.0.len(), fixes(f, p), f(x) != zero(),
    ensures parity(p, x, x.len() as int) == p.1.0,
{
    no_x(p, x);
    assert(eigen(f, p, x));
}

pub(super) proof fn common(a: State, f: Ket, g: Ket, x: Bits, y: Bits)
    requires
        sound(a), stabilized(a, f, a.n), stabilized(a, g, a.n), x.len() == y.len() == a.n,
        f(x) != zero() || g(x) != zero(), f(y) != zero() || g(y) != zero(),
    ensures related(f, g, x, y),
{
    if !related(f, g, x, y) {
        let z = separate(a, f, g, x, y, a.n);
        let p = expand(a, f, g, z, a.n);
        assert(signatures_match(tableau(a), p.0, z.0));
        assert(p.0 == z.0);
        if f(x) != zero() { single_sign(p, f, x); } else { single_sign(p, g, x); }
        if f(y) != zero() { single_sign(p, f, y); } else { single_sign(p, g, y); }
        identical(p, z, x, a.n);
        identical(p, z, y, a.n);
    }
}

proof fn identical(p: Signed, z: Signed, x: Bits, k: int)
    requires p.0 == z.0, 0 <= k <= x.len() == p.0.len(),
    ensures parity(p, x, k) == parity(z, x, k),
    decreases k,
{
    if k > 0 { identical(p, z, x, k-1); }
}

spec fn mul(a: C, b: C) -> C { (a.0*b.0 - a.1*b.1, a.0*b.1 + a.1*b.0) }

#[verifier::nonlinear]
proof fn neg(a: real, b: real)
    ensures (-a)*b == -(a*b), a*(-b) == -(a*b), a*0real == 0real, 0real*b == 0real,
{}

proof fn proportional(a: C, b: C, s: Phase)
    ensures
        mul(a, turn(s, b)) == mul(turn(s, a), b),
        mul(a, zero()) == zero(), mul(zero(), b) == zero(),
{
    neg(a.0, b.0);
    neg(a.1, b.1);
    neg(a.0, b.1);
    neg(a.1, b.0);
}

// All two-by-two minors vanish, including at zeros of either ket.
pub(super) closed spec fn same_ray(f: Ket, g: Ket, n: int) -> bool {
    forall|x: Bits, y: Bits| x.len() == y.len() == n ==>
        #[trigger] mul(f(x), g(y)) == mul(f(y), g(x))
}

pub(super) proof fn unique(a: State, f: Ket, g: Ket)
    requires sound(a), represents(a, f), represents(a, g),
    ensures same_ray(f, g, a.n),
{
    assert forall|x: Bits, y: Bits| x.len() == y.len() == a.n implies
        #[trigger] mul(f(x), g(y)) == mul(f(y), g(x)) by {
        if (f(x) != zero() || g(x) != zero()) && (f(y) != zero() || g(y) != zero()) {
            common(a, f, g, x, y);
            let s = choose|s: Phase| #[trigger] turn(s, f(x)) == f(y) && turn(s, g(x)) == g(y);
            proportional(f(x), g(x), s);
        } else {
            proportional(f(x), g(y), (false, false));
            proportional(f(y), g(x), (false, false));
        }
    }
}

} // verus!
