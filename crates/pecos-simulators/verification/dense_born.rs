// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Computational-basis measurement on the whole register. Kets are
//! homogeneous coordinates with normalized state f / sqrt(norm(f,n)).
//! All sums, phases and probabilities below are exact.
//!
//! Start at measurement for one signed transition, post::posterior for
//! its normalized density matrix in a circuit, or sample::public_reads
//! for a sequence of results. sample::paired_reads and sample::batch
//! relate those probabilities to the RNG word consumed by the caller.
use super::*;

#[path = "dense_xy.rs"]
mod xy;

#[path = "dense_posterior.rs"]
mod post;

#[path = "dense_sample.rs"]
mod sample;

#[path = "dense_ray.rs"]
mod ray;

#[path = "dense_ket_exists.rs"]
mod exist;

#[path = "dense_signed_product.rs"]
mod acc;

#[path = "dense_norm.rs"]
mod mass;

#[path = "dense_pauli_action.rs"]
mod ket;

verus! {

type C = (real, real);
type Ket = spec_fn(Bits) -> C;

spec fn zero() -> C { (0real, 0real) }

spec fn turn(p: Phase, c: C) -> C {
    match p {
        (false, false) => c, (false, true) => (-c.1, c.0),
        (true, false) => (-c.0, -c.1), _ => (c.1, -c.0),
    }
}

spec fn factor(p: Signed, x: Bits) -> Phase {
    (p.1.0 != parity(p, x, x.len() as int), p.1.1)
}

// Same basis permutation and coefficient as the UP = P'U theorem.
spec fn eigen(f: Ket, p: Signed, x: Bits) -> bool {
    f(flip(p, x)) == turn(factor(p, x), f(x))
}

spec fn fixes(f: Ket, p: Signed) -> bool {
    forall|x: Bits| x.len() == p.0.len() ==> #[trigger] eigen(f, p, x)
}

spec fn stabilized(a: State, f: Ket, k: int) -> bool {
    forall|i: int| 0 <= i < k ==> #[trigger] fixes(f, generator(a, i, false))
}

// Extend the map by identity on strings too short to contain q, as
// for the X and Y operators. A physical read always has 0 <= q < n.
spec fn project(f: Ket, q: int, b: bool) -> Ket {
    |x: Bits| if 0 <= q < x.len() && x[q] != b { zero() } else { f(x) }
}

spec fn square(c: C) -> real { c.0*c.0 + c.1*c.1 }

spec fn sum(f: Ket, n: int, x: Bits) -> real
    decreases n - x.len(),
{
    if x.len() >= n { square(f(x)) } else {
        sum(f, n, x.push(false)) + sum(f, n, x.push(true))
    }
}

spec fn norm(f: Ket, n: int) -> real { sum(f, n, seq![]) }

spec fn represents(a: State, f: Ket) -> bool {
    stabilized(a, f, a.n) && norm(f, a.n) > 0real
}

spec fn multiply(l: Signed, r: Signed) -> Signed {
    let z = compose(l.1, r.1);
    (crate::mz_selection::plus(r.0, l.0), (z.0 != crosses(l.0, r.0, l.0.len() as int), z.1))
}

spec fn z_at(n: int, q: int, b: bool) -> Signed {
    (target(n, q), (b, false))
}


// Z commutes with a row exactly when its X bit is clear here.
proof fn through(f: Ket, p: Signed, q: int, b: bool)
    requires fixes(f, p), 0 <= q < p.0.len(), !p.0[q].x,
    ensures fixes(project(f, q, b), p),
{
    assert forall|x: Bits| x.len() == p.0.len() implies
        #[trigger] eigen(project(f, q, b), p, x) by {
        assert(eigen(f, p, x));
        assert(flip(p, x)[q] == x[q]);
    }
}

proof fn pivot_row(f: Ket, n: int, q: int, b: bool)
    requires 0 <= q < n,
    ensures fixes(project(f, q, b), z_at(n, q, b)),
{
    assert forall|x: Bits| x.len() == n implies
        #[trigger] eigen(project(f, q, b), z_at(n, q, b), x) by {
        ket::diagonal(n, q, b, x, n);
    }
}

proof fn collapse_row(a: State, t: State, q: int, j: int, b: bool, f: Ket, i: int)
    requires
        pivot(tableau(a), q, j), collapsed(a, t, q, j, b), 0 <= i < a.n, stabilized(a, f, a.n),
    ensures fixes(project(f, q, b), generator(t, i, false)),
{
    let r = generator(a, i, false);
    let p = generator(a, j, false);
    let u = generator(t, i, false);
    assert(u.0 == next_row(tableau(a), q, j, i, false));
    assert(exponent(u.1.0, u.1.1) == next_phase(a, q, j, b, i, false));
    if i == j {
        assert(u == z_at(a.n, q, b));
        pivot_row(f, a.n, q, b);
    } else {
        if r.0[q].x {
            ket::exponent_product(p, r);
            assert(u == multiply(p, r));
            ket::both(f, p, r);
        } else {
            assert(u == r);
        }
        through(f, u, q, b);
    }
}

// Either both possible coin values select b, neither does, or one does.
// Use exact real division only for the final probability.
spec fn probability(m: MeasurementResult, b: bool) -> real {
    if m.is_deterministic { if b == m.outcome { 1real } else { 0real } }
    else { 1real / 2real }
}

spec fn born(f: Ket, n: int, q: int, b: bool) -> real {
    norm(project(f, q, b), n) / norm(f, n)
}

#[verifier::nonlinear]
proof fn ratio(x: real, y: real)
    requires y > 0real,
    ensures
        x == y ==> x/y == 1real,
        x == 0real ==> x/y == 0real,
        x+x == y ==> x/y == 1real/2real,
{}

// For every valid measurement transition and every ket of the input,
// both probabilities are the Born weights. The signed output fixes the
// entire nonzero projected ket, including all its relative phases.
proof fn measurement(a: State, t: State, q: int, m: MeasurementResult, f: Ket)
    requires sound(a), read(a, t, q, m), represents(a, f),
    ensures
        sound(t), t.n == a.n,
        represents(t, project(f, q, m.outcome)),
        forall|b: bool| #[trigger] born(f, a.n, q, b) == probability(m, b),
        forall|g: Ket| #[trigger] represents(t, g) ==> ray::same_ray(g, project(f, q, m.outcome), a.n),
{
    let b = m.outcome;
    if m.is_deterministic {
        acc::fixed(a, f, q, m);
        mass::certain(f, a.n, q, b);
        assert forall|i: int| 0 <= i < a.n implies
            #[trigger] fixes(project(f, q, b), generator(a, i, false)) by {
            let p = generator(a, i, false);
            assert(fixes(f, p));
            assert forall|x: Bits| x.len() == a.n implies #[trigger] eigen(project(f, q, b), p, x) by {
                assert(eigen(f, p, x));
            }
        }
    } else {
        let j = choose|j: int| chosen(a.n, q, a.s.x, a.s.z, j) && #[trigger] collapsed(a, t, q, j, b);
        let p = generator(a, j, false);
        assert(p.0[q].x);
        crate::mz_selection::mz_pivot::collapse::preserve(a, t, q, j, b);
        mass::half(f, p, q, b);
        mass::half(f, p, q, !b);
        assert forall|i: int| 0 <= i < a.n implies
            #[trigger] fixes(project(f, q, b), generator(t, i, false)) by {
            collapse_row(a, t, q, j, b, f, i);
        }
    }
    assert forall|g: Ket| #[trigger] represents(t, g) implies
        ray::same_ray(g, project(f, q, b), a.n) by {
        ray::unique(t, g, project(f, q, b));
    }
    assert forall|v: bool| #[trigger] born(f, a.n, q, v) == probability(m, v) by {
        ratio(norm(project(f, q, v), a.n), norm(f, a.n));
        if v != b {}
    }
}

} // verus!
