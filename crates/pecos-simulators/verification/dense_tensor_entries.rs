// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Exact matrix entries, including the scalar invisible to conjugation.
//! Multiply the chronological primitive product by one global phase
//! for the entire batch. Compare with the canonical Kronecker product.
use super::*;

verus! {

pub(super) type Value = (Gaussian, int);

spec fn equivalent(a: Value, b: Value) -> bool {
    &&& a.1 >= 0 && b.1 >= 0 && a.1 % 2 == b.1 % 2
    &&& times((pow2(b.1/2), 0), a.0) == times((pow2(a.1/2), 0), b.0)
}

proof fn exponents(k: int, h: int)
    requires k >= 0, h >= 0,
    ensures pow2(k+h) == pow2(k)*pow2(h),
    decreases k,
{
    if k > 0 {
        exponents(k-1, h);
        assert((2*pow2(k-1))*pow2(h) == 2*(pow2(k-1)*pow2(h))) by (nonlinear_arith);
    }
}

// When both exponents are odd, their two residual square roots
// contribute one extra factor of two on both sides.
proof fn denominator(k: int, h: int)
    requires k >= 0, h >= 0,
    ensures (pow2((k+h)/2), 0int) == times(
        (if k%2 == 1 && h%2 == 1 { 2int } else { 1int }, 0int),
        times((pow2(k/2), 0), (pow2(h/2), 0))),
{
    exponents(k/2, h/2);
    if k%2 == 1 && h%2 == 1 { assert((k+h)/2 == k/2+h/2+1); }
    else { assert((k+h)/2 == k/2+h/2); }
}

proof fn accumulate(a: Value, b: Value, c: Value, d: Value)
    requires equivalent(a, b), equivalent(c, d),
    ensures equivalent((times(a.0, c.0), a.1+c.1), (times(b.0, d.0), b.1+d.1)),
{
    hide(times);
    denominator(b.1, d.1);
    denominator(a.1, c.1);
    let f = (if a.1%2 == 1 && c.1%2 == 1 { 2int } else { 1int }, 0int);
    let s = (pow2(b.1/2), 0int);
    let t = (pow2(d.1/2), 0int);
    let u = (pow2(a.1/2), 0int);
    let v = (pow2(c.1/2), 0int);
    regroup(s, t, a.0, c.0);
    regroup(u, v, b.0, d.0);
    associate(f, times(s, t), times(a.0, c.0));
    associate(f, times(u, v), times(b.0, d.0));
}

proof fn amount(k: int, h: int)
    ensures (k+1)*h == k*h + h,
{
    assert((k+1)*h == k*h + h) by (nonlinear_arith);
}

spec fn rotate(e: int, v: Value) -> Value {
    (times(scalar(e).m.0.0, v.0), e%2+v.1)
}

proof fn scalar_entry(e: int, a: Scaled, i: amp::Index, j: amp::Index)
    ensures
        rotate(e, (amp::entry(a.m, i, j), a.k)) ==
        (amp::entry(mul(scalar(e), a).m, i, j), mul(scalar(e), a).k),
{
    let s = scalar(e);
    let v = amp::vector(transpose(a.m), j);
    assert(amp::vector(s.m, i) == amp::spike(i, s.m.0.0));
    amp::multiply(s, a, i, j);
    amp::column(a.m, i, j);
    amp::pick(v, i, s.m.0.0);
}

spec fn carry(a: int, b: int) -> bool { a%2 == 1 && b%2 == 1 }

spec fn eighths(a: int, b: int) -> bool {
    times(scalar(a).m.0.0, scalar(b).m.0.0) ==
        if carry(a, b) { times((2, 0), scalar(a+b).m.0.0) } else { scalar(a+b).m.0.0 }
}

spec fn table(k: int) -> bool
    decreases k,
{
    k <= 0 || (eighths((k-1)/8, (k-1)%8) && table(k-1))
}

proof fn lookup(k: int, a: int, b: int)
    requires 0 <= a < 8, 0 <= b < 8, a*8+b < k, table(k),
    ensures eighths(a, b),
    decreases k,
{
    hide(eighths);
    if a*8+b < k-1 { lookup(k-1, a, b); }
    else { assert((k-1)/8 == a && (k-1)%8 == b); }
}

proof fn merge(e: int, f: int, a: Value, b: Value)
    ensures
        ({
            let s = rotate(e, a);
            let t = rotate(f, b);
            let z = rotate(e+f, (times(a.0, b.0), a.1+b.1));
            (times(s.0, t.0), s.1+t.1) == if carry(e, f) { (times((2, 0), z.0), z.1+2) } else { z }
        }),
{
    hide(times);
    assert(table(64)) by (compute_only);
    lookup(64, e%8, f%8);
    assert((e%8 + f%8)%8 == (e+f)%8);
    assert(eighths(e, f));
    regroup(scalar(e).m.0.0, a.0, scalar(f).m.0.0, b.0);
    associate((2, 0), scalar(e+f).m.0.0, times(a.0, b.0));
}

proof fn reduce(a: Value, b: Value)
    requires a.1 >= 0, equivalent((times((2, 0), a.0), a.1+2), b),
    ensures equivalent(a, b),
{
    let u = (pow2(b.1/2), 0int);
    let v = (pow2(a.1/2), 0int);
    assert(pow2((a.1+2)/2) == 2*pow2(a.1/2));
    commute(u, (2, 0));
    associate(u, (2, 0), a.0);
    associate((2, 0), u, a.0);
    associate((2, 0), v, b.0);
    assert(times((2, 0), times(u, a.0)) == times((2, 0), times(v, b.0)));
}

proof fn compose_rotations(e: int, f: int, a: Value, b: Value, v: Value, u: Value)
    requires a.1 >= 0, b.1 >= 0, equivalent(rotate(e, a), v), equivalent(rotate(f, b), u),
    ensures equivalent(rotate(e+f, (times(a.0, b.0), a.1+b.1)), (times(v.0, u.0), v.1+u.1)),
{
    hide(times); hide(scalar); hide(equivalent);
    accumulate(rotate(e, a), v, rotate(f, b), u);
    merge(e, f, a, b);
    if carry(e, f) {
        reduce(rotate(e+f, (times(a.0, b.0), a.1+b.1)), (times(v.0, u.0), v.1+u.1));
    }
}

proof fn kronecker(l: Layout, u: Scaled, r: Bits, x: Bits)
    requires valid(x.len() as int, l), r.len() == x.len(), l.len() > 0,
    ensures tensor(l, u, r, x) ==
        times(tensor(l.drop_last(), u, time::clear(l.last(), x, r), x),
            amp::entry(u.m, index(l.last(), r), index(l.last(), x))),
{
    hide(amp::entry);
    let z = l.drop_last();
    let w = l.last();
    let s = time::clear(w, x, r);
    assert forall|j: int| 0 <= j < z.len() implies free(w, #[trigger] z[j]) by { assert(z[j] == l[j]); }
    same_product(x.len() as int, z, u.m, w, r, x, s, x);
    if spectators(l, r, x) {
        assert forall|j: int| 0 <= j < s.len() && #[trigger] unused(z, j) implies s[j] == x[j] by {
            if !hit(w, j) { assert(unused(l, j)); }
        }
        assert(spectators(z, s, x));
        assert(tensor(z, u, s, x) == product(z, u.m, r, x));
        assert(tensor(l, u, r, x) == times(product(z, u.m, r, x), amp::entry(u.m, index(w, r), index(w, x))));
    } else if spectators(z, s, x) {
        assert forall|j: int| 0 <= j < r.len() && #[trigger] unused(l, j) implies r[j] == x[j] by {
            assert(unused(z, j));
            assert(r[j] == s[j]);
        }
        assert(false);
    } else {
        assert(tensor(z, u, s, x) == (0int, 0int));
        assert(tensor(l, u, r, x) == (0int, 0int));
        let h = amp::entry(u.m, index(w, r), index(w, x));
        zero_product(h);
        assert(times(tensor(z, u, s, x), h) == (0int, 0int));
    }
}

pub(super) closed spec fn raw(t: Word, r: Bits, x: Bits) -> Value {
    ((time::ket(t, x).at)(r), time::ket(t, x).k)
}

pub(super) closed spec fn matches(l: Layout, t: Word, e: int, u: Scaled, r: Bits, x: Bits) -> bool {
    equivalent(rotate(e * l.len(), raw(t, r, x)), (tensor(l, u, r, x), l.len()*u.k))
}

proof fn empty_case(t: Word, l: Layout, e: int, u: Scaled, r: Bits, x: Bits)
    requires idle(t), l.len() == 0, r.len() == x.len(),
    ensures matches(l, t, e, u, r, x), raw(t, r, x).1 >= 0,
{
    time::identity(t, x);
    time::delta(x, r);
    if spectators(l, r, x) {
        assert forall|j: int| 0 <= j < r.len() implies #[trigger] r[j] == x[j] by { assert(unused(l, j)); }
        assert(r =~= x);
    } else { assert(r != x); }
}

proof fn target(local: Word, e: int, u: Scaled, i: amp::Index, j: amp::Index)
    requires implements(local, e, u),
    ensures ({
        let a = evaluate(local, local.len() as int).unwrap();
        a.k >= 0 && equivalent(rotate(e, (amp::entry(a.m, i, j), a.k)), (amp::entry(u.m, i, j), u.k))
    }),
{
    hide(times); hide(amp::entry); hide(scalar); hide(all_inputs); hide(unitary);
    let a = evaluate(local, local.len() as int).unwrap();
    evaluated(local, local.len() as int);
    scalar_entry(e, a, i, j);
    amp::cross(mul(scalar(e), a), u, i, j);
}

// Compare the chronological product, corrected once using the requested
// batch phase, with the entire target tensor. Induct on the number of operands.
pub(super) proof fn equality(l: Layout, t: Word, local: Word, e: int, u: Scaled, r: Bits, x: Bits)
    requires
        valid(x.len() as int, l), factors(x.len() as int, t, l, local), implements(local, e, u), r.len() == x.len(),
    ensures matches(l, t, e, u, r, x), raw(t, r, x).1 >= 0,
    decreases l.len(),
{
    hide(times); hide(amp::entry); hide(divide); hide(evaluate); hide(tensor);
    hide(rotate); hide(equivalent); hide(unitary); hide(all_inputs); hide(equal);
    if l.len() == 0 {
        empty_case(t, l, e, u, r, x);
    } else {
        let w = l.last();
        let n = x.len() as int;
        let z = l.drop_last();
        let s = time::clear(w, x, r);
        let b = divide(w, n, t).rest;
        equality(z, b, local, e, u, s, x);
        let m = evaluate(local, local.len() as int).unwrap();
        let i = index(w, r);
        let j = index(w, x);
        time::split_entry(n, w, x, r, t, b, m);
        kronecker(l, u, r, x);
        target(local, e, u, i, j);
        compose_rotations(e*z.len(), e, raw(b, s, x), (amp::entry(m.m, i, j), m.k),
            (tensor(z, u, s, x), z.len()*u.k), (amp::entry(u.m, i, j), u.k));
        amount(z.len() as int, u.k);
        assert(e*l.len() == e*z.len()+e) by (nonlinear_arith)
            requires l.len() == z.len()+1;
    }
}

} // verus!
