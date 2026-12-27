// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Push one projector through the complete batch. Distinct operands
//! ensure that exactly one rotation in each layer acts on its site.
use super::*;

verus! {

proof fn away(f: Ket, qs: Sites, op: Op, q: int, v: Op)
    requires rotation(op), absent(qs, q),
    ensures layer(on(f, q, v), qs, op) == on(layer(f, qs, op), q, v),
    decreases qs.len(),
{
    hide(on);
    if qs.len() > 0 {
        shorter(qs, 0);
        let s = qs.drop_last();
        away(f, s, op, q, v);
        local::disjoint(layer(f, s, op), qs.last().0 as int, q, op, v);
    }
}

proof fn exchange(f: Ket, qs: Sites, op: Op, j: int, v: Op, w: Op)
    requires distinct(qs), 0 <= j < qs.len(), local::mapped(op, v, w),
    ensures layer(on(f, qs[j].0 as int, v), qs, op) == on(layer(f, qs, op), qs[j].0 as int, w),
    decreases qs.len(),
{
    hide(on);
    let q = qs[j].0 as int;
    let s = qs.drop_last();
    let r = qs.last().0 as int;
    shorter(qs, 0);
    if j == qs.len()-1 {
        away(f, s, op, q, v);
        local::move_projector(layer(f, s, op), q, op, v, w);
    } else {
        assert(qs[j] != qs[qs.len()-1]);
        exchange(f, s, op, j, v, w);
        local::disjoint(layer(f, s, op), r, q, op, w);
    }
}

pub(super) proof fn transport(f: Ket, qs: Sites, y: bool, j: int, m: bool)
    requires distinct(qs), 0 <= j < qs.len(),
    ensures ({
        let q = qs[j].0 as int;
        change(on(f, q, Op::Project(axis(y), m)), qs, y, false)
            == project(change(f, qs, y, false), q, m)
    }),
{
    hide(on);
    let h = Op::H(false);
    let x = Op::Project(Axis::X, m);
    let z = Op::Project(Axis::Z, m);
    if y {
        let s = Op::S(false);
        let a = layer(f, qs, h);
        let v = Op::Project(Axis::Y, !m);
        exchange(f, qs, h, j, Op::Project(Axis::Y, m), v);
        exchange(a, qs, s, j, v, x);
        exchange(layer(a, qs, s), qs, h, j, x, z);
    } else {
        exchange(f, qs, h, j, x, z);
    }
    local::z(change(f, qs, y, false), qs[j].0 as int, m);
}

proof fn reverse(f: Ket, qs: Sites, op: Op)
    requires rotation(op), distinct(qs),
    ensures layer(layer(f, qs, op), qs, inverse(op)) == f,
    decreases qs.len(),
{
    hide(on);
    if qs.len() > 0 {
        let s = qs.drop_last();
        let q = qs.last().0 as int;
        shorter(qs, 0);
        reverse(f, s, op);
        away(layer(f, s, op), s, inverse(op), q, op);
        local::undo(f, q, op);
    }
}

pub(super) proof fn restore(f: Ket, qs: Sites, y: bool)
    requires distinct(qs),
    ensures change(change(f, qs, y, false), qs, y, true) == f,
{
    reverse(f, qs, Op::H(false));
    if y {
        let a = layer(f, qs, Op::H(false));
        reverse(a, qs, Op::S(false));
        reverse(layer(a, qs, Op::S(false)), qs, Op::H(false));
    }
}

pub(super) proof fn norm_layer(f: Ket, qs: Sites, n: int, op: Op)
    requires rotation(op), sites_ok(qs, n),
    ensures norm(layer(f, qs, op), n) == norm(f, n),
    decreases qs.len(),
{
    if qs.len() > 0 {
        shorter(qs, n);
        norm_layer(f, qs.drop_last(), n, op);
        isometry::preserve(layer(f, qs.drop_last(), op), n, qs.last().0 as int, op);
    }
}

pub(super) proof fn isometry(f: Ket, qs: Sites, n: int, y: bool)
    requires sites_ok(qs, n),
    ensures norm(change(f, qs, y, false), n) == norm(f, n),
{
    norm_layer(f, qs, n, Op::H(false));
    if y {
        let a = layer(f, qs, Op::H(false));
        norm_layer(a, qs, n, Op::S(false));
        norm_layer(layer(a, qs, Op::S(false)), qs, n, Op::H(false));
    }
}

} // verus!
