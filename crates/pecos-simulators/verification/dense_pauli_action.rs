// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Complex action of a signed Pauli, in the tensor theorem's convention.
use super::*;

verus! {

proof fn units(k: int, x: real)
    requires -1 <= k <= 1,
    ensures k as real * x == if k == 0 { 0real } else if k == 1 { x } else { -x },
{
    if k == 0 {
        assert(0real*x == 0real) by (nonlinear_arith);
    } else if k == 1 {
        assert(1real*x == x) by (nonlinear_arith);
    } else {
        assert((-1real)*x == -x) by (nonlinear_arith);
    }
}

proof fn coefficient(p: Signed, x: Bits, c: C)
    ensures ({
        let w = weight(p, x);
        turn(factor(p, x), c) ==
            (w.0 as real * c.0 - w.1 as real * c.1, w.0 as real * c.1 + w.1 as real * c.0)
    }),
{
    let w = weight(p, x);
    units(w.0, c.0);
    units(w.0, c.1);
    units(w.1, c.0);
    units(w.1, c.1);
}

pub(super) proof fn turns(p: Phase, r: Phase, c: C)
    ensures
        turn(p, turn(r, c)) == turn(compose(p, r), c),
        exponent(compose(p, r).0, compose(p, r).1) ==
            (exponent(p.0, p.1) + exponent(r.0, r.1)) % 4,
{
    if p.0 { if p.1 {} } else if p.1 {}
}

pub(super) proof fn diagonal(n: int, q: int, b: bool, x: Bits, k: int)
    requires 0 <= k <= n == x.len(), q >= 0,
    ensures
        flip(z_at(n, q, b), x) == x,
        parity(z_at(n, q, b), x, k) == (q < k && x[q]),
    decreases k,
{
    assert(flip(z_at(n, q, b), x) =~= x);
    if k > 0 {
        diagonal(n, q, b, x, k-1);
        assert(target(n, q)[k-1].z == (k-1 == q));
    }
}

pub(super) proof fn identity(n: int, f: Ket)
    requires n >= 0,
    ensures fixes(f, z_at(n, n, false)),
{
    let p = z_at(n, n, false);
    assert forall|x: Bits| x.len() == n implies #[trigger] eigen(f, p, x) by {
        diagonal(n, n, false, x, n);
    }
}

pub(super) proof fn signs(l: Signed, r: Signed, x: Bits, k: int)
    requires 0 <= k <= x.len() == l.0.len() == r.0.len(),
    ensures
        parity(multiply(l, r), x, k) == (parity(l, x, k) != parity(r, x, k)),
        parity(l, flip(r, x), k) == (parity(l, x, k) != crosses(l.0, r.0, k)),
    decreases k,
{
    if k > 0 {
        signs(l, r, x, k-1);
        assert(multiply(l, r).0[k-1].z == (r.0[k-1].z != l.0[k-1].z));
        assert(flip(r, x)[k-1] == (x[k-1] != r.0[k-1].x));
    }
}

pub(super) proof fn action(l: Signed, r: Signed, x: Bits)
    requires x.len() == l.0.len() == r.0.len(),
    ensures
        flip(l, flip(r, x)) == flip(multiply(l, r), x),
        factor(multiply(l, r), x) == compose(factor(l, flip(r, x)), factor(r, x)),
{
    signs(l, r, x, x.len() as int);
    assert(flip(l, flip(r, x)) =~= flip(multiply(l, r), x));
}

pub(super) proof fn both(f: Ket, l: Signed, r: Signed)
    requires l.0.len() == r.0.len(), fixes(f, l), fixes(f, r),
    ensures fixes(f, multiply(l, r)),
{
    assert forall|x: Bits| x.len() == l.0.len() implies #[trigger] eigen(f, multiply(l, r), x) by {
        action(l, r, x);
        assert(eigen(f, r, x));
        assert(eigen(f, l, flip(r, x)));
        turns(factor(l, flip(r, x)), factor(r, x), f(x));
    }
}

pub(super) proof fn exponent_product(l: Signed, r: Signed)
    requires l.0.len() == r.0.len(),
    ensures ({
        let p = multiply(l, r);
        exponent(p.1.0, p.1.1) == updated_phase(exponent(r.1.0, r.1.1), l.1,
            true, crosses(l.0, r.0, l.0.len() as int))
    }),
{
    turns(l.1, r.1, zero());
}

} // verus!
