// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Local matrix identities for one site and disjoint sites.
use super::*;

verus! {

pub(super) proof fn twice(x: Bits, q: int)
    requires 0 <= q < x.len(),
    ensures toggle(x, q).len() == x.len(), toggle(x, q)[q] == !x[q], toggle(toggle(x, q), q) == x,
{
    assert(toggle(toggle(x, q), q) =~= x);
}

proof fn cancel(op: Op, x: bool, a: C, b: C)
    requires rotation(op),
    ensures row_value(inverse(op), x, row_value(op, x, a, b), row_value(op, !x, b, a)) == a,
{
    if op is H { if x {} }
}

pub(super) proof fn undo(f: Ket, q: int, op: Op)
    requires rotation(op),
    ensures on(on(f, q, op), q, inverse(op)) == f,
{
    let g = on(on(f, q, op), q, inverse(op));
    assert forall|x: Bits| #[trigger] g(x) == f(x) by {
        if 0 <= q < x.len() {
            twice(x, q);
            cancel(op, x[q], f(x), f(toggle(x, q)));
        }
    }
    assert(g =~= f);
}

pub(super) proof fn z(f: Ket, q: int, m: bool)
    ensures on(f, q, Op::Project(Axis::Z, m)) == project(f, q, m),
{
    assert(on(f, q, Op::Project(Axis::Z, m)) =~= project(f, q, m));
}

pub(super) proof fn phase_linear(op: Op, x: bool, a: C, c: C, p: Phase)
    ensures row_value(op, x, turn(p, a), turn(p, c)) == turn(p, row_value(op, x, a, c)),
{
    match op {
        Op::H(dg) => { if dg { if x {} } else if x {} },
        Op::S(dg) => { if dg {} },
        Op::Project(axis, m) => { if axis is Y {} else if axis is X {} },
    }
}

pub(super) proof fn additive(op: Op, x: bool, a: C, b: C, c: C, d: C)
    ensures row_value(op, x, add(a, b), add(c, d)) == add(row_value(op, x, a, c), row_value(op, x, b, d)),
{
    match op {
        Op::H(dg) => { if dg { if x {} } else if x {} },
        Op::S(dg) => { if dg {} },
        Op::Project(axis, m) => { if axis is Y {} else if axis is X {} },
    }
}

pub(super) proof fn half_linear(op: Op, x: bool, a: C, c: C)
    ensures row_value(op, x, half(a), half(c)) == half(row_value(op, x, a, c)),
{}

// The four arguments are the amplitudes at x, x^q, x^r, x^q^r.
proof fn rectangle(u: Op, v: Op, x: bool, y: bool, a: C, b: C, c: C, d: C)
    requires rotation(u),
    ensures
        row_value(v, y, row_value(u, x, a, b), row_value(u, x, c, d)) ==
        row_value(u, x, row_value(v, y, a, c), row_value(v, y, b, d)),
{
    hide(row_value);
    match u {
        Op::S(dg) => {
            phase_linear(v, y, a, c, (dg, true));
            reveal(row_value);
        },
        Op::H(dg) => {
            let e = turn((x, false), a);
            let g = turn((x, false), c);
            let l = add(e, b);
            let r = add(g, d);
            phase_linear(v, y, a, c, (x, false));
            additive(v, y, e, b, g, d);
            phase_linear(v, y, l, r, (dg, true));
            additive(v, y, l, turn((dg, true), l), r, turn((dg, true), r));
            half_linear(v, y, add(l, turn((dg, true), l)), add(r, turn((dg, true), r)));
            reveal(row_value);
        },
        _ => {},
    }
}

pub(super) proof fn disjoint(f: Ket, q: int, r: int, u: Op, v: Op)
    requires rotation(u), q != r,
    ensures on(on(f, q, u), r, v) == on(on(f, r, v), q, u),
{
    hide(row_value);
    let g = on(on(f, q, u), r, v);
    let h = on(on(f, r, v), q, u);
    assert forall|x: Bits| #[trigger] g(x) == h(x) by {
        if 0 <= q < x.len() && 0 <= r < x.len() {
            let s = toggle(x, q);
            let t = toggle(x, r);
            assert(s[r] == x[r] && t[q] == x[q]);
            assert(toggle(t, q) =~= toggle(s, r));
            rectangle(u, v, x[q], x[r], f(x), f(s), f(t), f(toggle(t, q)));
        }
    }
    assert(g =~= h);
}

// H X H = Z, H Y H = -Y and S (-Y) S† = X.
pub(super) open spec fn mapped(u: Op, v: Op, w: Op) -> bool {
    match v {
        Op::Project(Axis::X, b) => u == Op::H(false) && w == Op::Project(Axis::Z, b),
        Op::Project(Axis::Y, b) =>
            (u == Op::H(false) && w == Op::Project(Axis::Y, !b))
            || (u == Op::S(false) && w == Op::Project(Axis::X, !b)),
        _ => false,
    }
}

proof fn same_site(u: Op, v: Op, w: Op, x: bool, a: C, b: C)
    requires mapped(u, v, w),
    ensures
        row_value(u, x, row_value(v, x, a, b), row_value(v, !x, b, a)) ==
        row_value(w, x, row_value(u, x, a, b), row_value(u, !x, b, a)),
{
    if u is H { if x {} } else if x {}
}

pub(super) proof fn move_projector(f: Ket, q: int, u: Op, v: Op, w: Op)
    requires mapped(u, v, w),
    ensures on(on(f, q, v), q, u) == on(on(f, q, u), q, w),
{
    hide(row_value);
    let g = on(on(f, q, v), q, u);
    let h = on(on(f, q, u), q, w);
    assert forall|x: Bits| #[trigger] g(x) == h(x) by {
        if 0 <= q < x.len() {
            twice(x, q);
            same_site(u, v, w, x[q], f(x), f(toggle(x, q)));
        }
    }
    assert(g =~= h);
}

} // verus!
