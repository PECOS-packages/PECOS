// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Entrywise normalized state, independent of which ket represents
//! the tableau. Prove the selective update rho' = P rho P / Pr(b).
use super::*;

verus! {

pub(super) open spec fn divide(z: C, d: real) -> C { (z.0/d, z.1/d) }

// f(x) conjugate(f(y))
pub(super) open spec fn outer(x: C, y: C) -> C {
    (x.0*y.0 + x.1*y.1, x.1*y.0 - x.0*y.1)
}

pub(super) open spec fn rho(f: Ket, n: int, x: Bits, y: Bits) -> C {
    divide(outer(f(x), f(y)), norm(f, n))
}

#[verifier::nonlinear]
proof fn algebra(a: real, b: real, c: real)
    ensures
        a*(b+c) == a*b + a*c, a*b == b*a, a*0real == 0real, 0real*a == 0real,
        a*(-b) == -(a*b),
{}

proof fn at_zero(z: C)
    ensures square(zero()) == 0real, outer(z, zero()) == zero(), outer(zero(), z) == zero(),
{
    algebra(z.0, z.1, 0real);
    algebra(z.1, z.0, 0real);
    algebra(0real, 0real, 0real);
}

// The orbit proof gives the same relative phase for both kets.
// In particular, all occupied sites have the same squared magnitude.
proof fn scaled(a: State, f: Ket, g: Ket, x: Bits, p: Bits)
    requires
        sound(a), represents(a, f), represents(a, g), x.len() == a.n, p.len() <= a.n,
    ensures square(f(x))*sum(g, a.n, p) == square(g(x))*sum(f, a.n, p),
    decreases a.n-p.len(),
{
    if p.len() == a.n {
        at_zero(zero());
        algebra(square(g(p)), square(f(p)), 0real);
        algebra(square(f(p)), square(g(p)), 0real);
        algebra(square(f(x)), square(g(p)), 0real);
        algebra(square(g(x)), square(f(p)), 0real);
        if (f(x) != zero() || g(x) != zero()) && (f(p) != zero() || g(p) != zero()) {
            ray::common(a, f, g, x, p);
            let s = choose|s: Phase| #[trigger] turn(s, f(x)) == f(p) && turn(s, g(x)) == g(p);
            mass::invariant(s, f(x));
            mass::invariant(s, g(x));
        }
    } else {
        let l = p.push(false);
        let r = p.push(true);
        scaled(a, f, g, x, l);
        scaled(a, f, g, x, r);
        algebra(square(f(x)), sum(g, a.n, l), sum(g, a.n, r));
        algebra(square(g(x)), sum(f, a.n, l), sum(f, a.n, r));
    }
}

#[verifier::nonlinear]
pub(super) proof fn fractions(x: real, y: real, a: real, b: real)
    requires a > 0real, b > 0real,
    ensures
        x*b == y*a ==> x/a == y/b,
        (x/a)/(b/a) == x/b,
        (-x)/a == -(x/a), 0real/a == 0real,
{}

proof fn phase_entry(s: Phase, z: C, d: real)
    requires d > 0real,
    ensures divide(outer(z, turn(s, z)), d) == turn((s.0 != s.1, s.1), (square(z)/d, 0real)),
{
    algebra(z.0, z.1, 0real);
    algebra(z.1, z.0, 0real);
    algebra(z.0, z.0, 0real);
    algebra(z.1, z.1, 0real);
    fractions(square(z), square(z), d, d);
}

proof fn independent(a: State, f: Ket, g: Ket, x: Bits, y: Bits)
    requires sound(a), represents(a, f), represents(a, g), x.len() == y.len() == a.n,
    ensures rho(f, a.n, x, y) == rho(g, a.n, x, y),
{
    let n = a.n;
    scaled(a, f, g, x, seq![]);
    fractions(square(f(x)), square(g(x)), norm(f, n), norm(g, n));
    fractions(0real, 0real, norm(g, n), norm(f, n));
    if (f(x) != zero() || g(x) != zero()) && (f(y) != zero() || g(y) != zero()) {
        ray::common(a, f, g, x, y);
        let s = choose|s: Phase| #[trigger] turn(s, f(x)) == f(y) && turn(s, g(x)) == g(y);
        phase_entry(s, f(x), norm(f, n));
        phase_entry(s, g(x), norm(g, n));
    } else {
        at_zero(f(x));
        at_zero(g(x));
        at_zero(f(y));
        at_zero(g(y));
    }
}


pub(super) open spec fn vector(a: State) -> Ket {
    choose|f: Ket| #[trigger] represents(a, f)
}

pub(super) open spec fn density(a: State, x: Bits, y: Bits) -> C {
    rho(vector(a), a.n, x, y)
}

pub(super) proof fn well_defined(a: State, f: Ket, x: Bits, y: Bits)
    requires sound(a), represents(a, f), x.len() == y.len() == a.n,
    ensures represents(a, vector(a)), density(a, x, y) == rho(f, a.n, x, y),
{
    assert(exists|v: Ket| #[trigger] represents(a, v));
    independent(a, vector(a), f, x, y);
}

// Input and output are the actual signed frames in a checked history.
// No ket, pivot, normalization or nonzero branch assumption is supplied.
proof fn posterior(h: Seq<Frame>, i: int, q: int, m: MeasurementResult, x: Bits, y: Bits)
    requires
        chain(h), 1 <= i < h.len(), h[i].effect == Effect::Read(q, m),
        x.len() == y.len() == h[i-1].a.n,
    ensures ({
        let a = h[i-1].a;
        let t = h[i].a;
        let p = probability(m, m.outcome);
        &&& represents(a, vector(a)) && represents(t, vector(t))
        &&& forall|b: bool| #[trigger] born(vector(a), a.n, q, b) == probability(m, b)
        &&& p > 0real
        &&& density(t, x, y) == if x[q] == m.outcome && y[q] == m.outcome {
            divide(density(a, x, y), p)
        } else { zero() }
    }),
{
    let a = h[i-1].a;
    let t = h[i].a;
    sample::frame(h, i, q, m);
    let f = vector(a);
    let g = project(f, q, m.outcome);
    measurement(a, t, q, m, f);
    well_defined(t, g, x, y);
    let w = norm(f, a.n);
    let v = norm(g, a.n);
    let z = outer(f(x), f(y));
    assert(born(f, a.n, q, m.outcome) == probability(m, m.outcome));
    fractions(z.0, 0real, w, v);
    fractions(z.1, 0real, w, v);
    fractions(0real, 0real, v, w);
    at_zero(g(x));
    at_zero(g(y));
}

} // verus!
