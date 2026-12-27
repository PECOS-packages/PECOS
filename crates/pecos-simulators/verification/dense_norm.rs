// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Finite sums over all n-bit strings. Split on one more prefix bit,
//! swapping the children when the Pauli flips that site.
use super::*;

verus! {

#[verifier::nonlinear]
proof fn squares(a: real, b: real)
    ensures
        a*a + b*b >= 0real,
        (a*a + b*b == 0real) == (a == 0real && b == 0real),
        (-a)*(-a) == a*a,
        (-b)*(-b) == b*b,
{}

pub(super) proof fn invariant(p: Phase, z: C)
    ensures square(turn(p, z)) == square(z),
{
    squares(z.0, z.1);
}

// In particular, a nonzero amplitude implies positive norm.
pub(super) proof fn positive(f: Ket, n: int, x: Bits)
    requires x.len() <= n,
    ensures
        sum(f, n, x) >= 0real,
        sum(f, n, x) == 0real <==> forall|y: Bits| y.len() == n &&
            y.take(x.len() as int) == x ==> #[trigger] f(y) == zero(),
    decreases n-x.len(),
{
    if x.len() == n {
        squares(f(x).0, f(x).1);
        assert(x.take(n) =~= x);
        assert forall|y: Bits| y.len() == n && #[trigger] y.take(n) == x implies y == x by {
            assert(y.take(n) =~= y);
        }
    } else {
        positive(f, n, x.push(false));
        positive(f, n, x.push(true));
        let i = x.len() as int;
        assert forall|y: Bits| y.len() == n && y.take(i) == x && sum(f, n, x) == 0real
            implies #[trigger] f(y) == zero() by {
            assert(y.take(i+1) =~= x.push(y[i]));
            if y[i] {}
        }
        if sum(f, n, x) > 0real {
            let b = sum(f, n, x.push(true)) > 0real;
            assert(sum(f, n, x.push(b)) > 0real);
            let y = choose|y: Bits| y.len() == n && y.take(i+1) == x.push(b)
                && #[trigger] f(y) != zero();
            assert(y.take(i) =~= x);
        }
    }
}

proof fn partition(f: Ket, n: int, q: int, x: Bits)
    requires 0 <= q < n, x.len() <= n,
    ensures sum(f, n, x) == sum(project(f, q, false), n, x) + sum(project(f, q, true), n, x),
    decreases n-x.len(),
{
    if x.len() == n {
        squares(0real, 0real);
    } else {
        partition(f, n, q, x.push(false));
        partition(f, n, q, x.push(true));
    }
}

proof fn exchange(f: Ket, p: Signed, q: int, x: Bits)
    requires 0 <= q < p.0.len(), p.0[q].x, fixes(f, p), x.len() <= p.0.len(),
    ensures
        sum(project(f, q, false), p.0.len() as int, x) ==
            sum(project(f, q, true), p.0.len() as int, flip(p, x)),
    decreases p.0.len()-x.len(),
{
    if x.len() == p.0.len() {
        assert(eigen(f, p, x));
        invariant(factor(p, x), f(x));
        assert(flip(p, x)[q] != x[q]);
    } else {
        exchange(f, p, q, x.push(false));
        exchange(f, p, q, x.push(true));
        let bit = p.0[x.len() as int].x;
        assert(flip(p, x.push(false)) =~= flip(p, x).push(bit));
        assert(flip(p, x.push(true)) =~= flip(p, x).push(!bit));
        if bit {}
    }
}

pub(super) proof fn half(f: Ket, p: Signed, q: int, b: bool)
    requires 0 <= q < p.0.len(), p.0[q].x, fixes(f, p),
    ensures ({
        let n = p.0.len() as int;
        let w = norm(project(f, q, b), n);
        w + w == norm(f, n)
    }),
{
    partition(f, p.0.len() as int, q, seq![]);
    exchange(f, p, q, seq![]);
    assert(flip(p, seq![]) =~= seq![]);
}

pub(super) proof fn certain(f: Ket, n: int, q: int, b: bool)
    requires 0 <= q < n, fixes(f, z_at(n, q, b)),
    ensures norm(project(f, q, b), n) == norm(f, n), norm(project(f, q, !b), n) == 0real,
        forall|x: Bits| x.len() == n ==> #[trigger] project(f, q, b)(x) == f(x),
{
    assert forall|x: Bits| x.len() == n && x[q] != b implies #[trigger] f(x) == zero() by {
        ket::diagonal(n, q, b, x, n);
        assert(eigen(f, z_at(n, q, b), x));
    }
    let g = project(f, q, !b);
    assert forall|x: Bits| x.len() == n implies #[trigger] g(x) == zero() by {}
    positive(g, n, seq![]);
    partition(f, n, q, seq![]);
}

} // verus!
