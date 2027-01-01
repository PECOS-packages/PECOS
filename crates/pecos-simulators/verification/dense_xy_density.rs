// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! The full selective density update in the original basis.
//! Use the input density directly, with no intermediate rotated frame.
use super::*;

verus! {

spec fn star(c: C) -> C { (c.0, -c.1) }

// Apply P on the row index and its complex conjugate on the column
// index. The four entries correspond to toggling either or both bits.
spec fn sandwich(u: Op, x: bool, z: bool, a: C, b: C, c: C, d: C) -> C {
    let l = row_value(u, x, a, b);
    let r = row_value(u, x, c, d);
    star(row_value(u, z, star(l), star(r)))
}

pub(super) closed spec fn filtered(a: State, qs: Sites, ms: Seq<MeasurementResult>, y: bool, k: int,
    x: Bits, z: Bits) -> C
    decreases k,
{
    if k <= 0 { post::density(a, x, z) } else {
        let q = qs[k-1].0 as int;
        let r = toggle(x, q);
        let s = toggle(z, q);
        sandwich(Op::Project(axis(y), ms[k-1].outcome), x[q], z[q],
            filtered(a, qs, ms, y, k-1, x, z), filtered(a, qs, ms, y, k-1, r, z),
            filtered(a, qs, ms, y, k-1, x, s), filtered(a, qs, ms, y, k-1, r, s))
    }
}

#[verifier::nonlinear]
proof fn distribute(a: real, b: real, z: real)
    ensures
        ((a+b)/2real)*z == (a*z+b*z)/2real,
        a*z == z*a, (-a)*z == -(a*z),
{}

proof fn product(a: C, b: C, z: C)
    ensures
        post::outer(half(add(a, b)), z) == half(add(post::outer(a, z), post::outer(b, z))),
        post::outer(a, z) == star(post::outer(z, a)),
        post::outer((-a.0, -a.1), z) == turn((true, false), post::outer(a, z)),
        post::outer((-a.1, a.0), z) == turn((false, true), post::outer(a, z)),
        post::outer((a.1, -a.0), z) == turn((true, true), post::outer(a, z)),
{
    distribute(a.0, b.0, z.0);
    distribute(a.1, b.1, z.0);
    distribute(a.0, b.0, z.1);
    distribute(a.1, b.1, z.1);
}

#[verifier::nonlinear]
proof fn fraction(a: real, b: real, d: real)
    requires d > 0real,
    ensures ((a+b)/2real)/d == (a/d + b/d)/2real, (-a)/d == -(a/d),
{}

spec fn entry(a: C, b: C, d: real) -> C { post::divide(post::outer(a, b), d) }

proof fn left(a: C, b: C, z: C, d: real, x: bool, y: bool, m: bool)
    requires d > 0real,
    ensures ({
        let u = Op::Project(axis(y), m);
        entry(row_value(u, x, a, b), z, d) == row_value(u, x, entry(a, z, d), entry(b, z, d))
    }),
{
    let p = if y { (m == x, true) } else { (m, false) };
    product(b, a, z);
    product(a, turn(p, b), z);
    let v = post::outer(a, z);
    let w = post::outer(b, z);
    let t = turn(p, w);
    fraction(v.0, t.0, d);
    fraction(v.1, t.1, d);
    fraction(w.0, w.1, d);
    fraction(w.1, w.0, d);
}

proof fn hermitian(a: C, b: C, d: real)
    requires d > 0real,
    ensures star(entry(a, b, d)) == entry(b, a, d),
{
    product(a, a, b);
    fraction(post::outer(a, b).1, 0real, d);
}

proof fn block(x: bool, z: bool, a: C, b: C, c: C, d: C, w: real, y: bool, m: bool)
    requires w > 0real,
    ensures ({
        let u = Op::Project(axis(y), m);
        sandwich(u, x, z, entry(a, c, w), entry(b, c, w), entry(a, d, w), entry(b, d, w))
            == entry(row_value(u, x, a, b), row_value(u, z, c, d), w)
    }),
{
    hide(row_value); hide(entry);
    let u = Op::Project(axis(y), m);
    let v = row_value(u, x, a, b);
    left(a, b, c, w, x, y, m);
    left(a, b, d, w, x, y, m);
    hermitian(v, c, w);
    hermitian(v, d, w);
    left(c, d, v, w, z, y, m);
    hermitian(row_value(u, z, c, d), v, w);
}

proof fn through(a: State, qs: Sites, ms: Seq<MeasurementResult>, y: bool, k: int,
    x: Bits, z: Bits, f: Ket)
    requires
        sound(a), represents(a, f), sites_ok(qs, a.n),
        0 <= k <= qs.len() == ms.len(), x.len() == z.len() == a.n,
    ensures ({
        let g = projected(f, qs, ms, y, k);
        filtered(a, qs, ms, y, k, x, z) == entry(g(x), g(z), norm(f, a.n))
    }),
    decreases k,
{
    hide(row_value); hide(entry); hide(sandwich);
    if k == 0 {
        reveal(entry);
        post::well_defined(a, f, x, z);
    } else {
        let q = qs[k-1].0 as int;
        let r = toggle(x, q);
        let s = toggle(z, q);
        local::twice(x, q);
        local::twice(z, q);
        through(a, qs, ms, y, k-1, x, z, f);
        through(a, qs, ms, y, k-1, r, z, f);
        through(a, qs, ms, y, k-1, x, s, f);
        through(a, qs, ms, y, k-1, r, s, f);
        let v = projected(f, qs, ms, y, k-1);
        block(x[q], z[q], v(x), v(r), v(z), v(s), norm(f, a.n), y, ms[k-1].outcome);
    }
}

pub(super) proof fn input(h: Seq<Frame>, start: int)
    requires chain(h), 1 <= start <= h.len(),
    ensures sound(h[start-1].a), represents(h[start-1].a, post::vector(h[start-1].a)),
{
    if start > 1 { assert(transition(h[(start-1)-1].a, h[start-1])); }
    let a = h[start-1].a;
    let f = exist::exists_ket(a);
    assert(exists|g: Ket| #[trigger] represents(a, g));
}

// For P the product of the original X or Y projectors, every entry
// after undoing the rotation is (P rho P†) / Pr(results).
pub(super) proof fn posterior(h: Seq<Frame>, start: int, qs: Sites, ms: Seq<MeasurementResult>,
    y: bool, x: Bits, z: Bits)
    requires window(h, start, qs, ms, y), x.len() == z.len() == h[start-1].a.n,
    ensures ({
        let a = h[start-1].a;
        let t = h[end(start, qs, y)-1].a;
        let k = qs.len() as int;
        let p = sample::likelihood(ms, k);
        &&& represents(a, post::vector(a)) && represents(t, post::vector(t))
        &&& p > 0real
        &&& p == norm(projected(post::vector(a), qs, ms, y, k), a.n) / norm(post::vector(a), a.n)
        &&& post::density(t, x, z) == post::divide(filtered(a, qs, ms, y, k, x, z), p)
    }),
{
    hide(projected); hide(filtered); hide(sample::likelihood);
    let a = h[start-1].a;
    let t = h[end(start, qs, y)-1].a;
    let k = qs.len() as int;
    input(h, start);
    let f = post::vector(a);
    let g = projected(f, qs, ms, y, k);
    collapse_batch(h, start, qs, ms, y, f);
    through(a, qs, ms, y, k, x, z, f);
    post::well_defined(t, g, x, z);
    let v = post::outer(g(x), g(z));
    post::fractions(v.0, 0real, norm(f, a.n), norm(g, a.n));
    post::fractions(v.1, 0real, norm(f, a.n), norm(g, a.n));
}

} // verus!
