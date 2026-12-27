// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Turn the 4x4 matrix theorem into a sparse entry formula. A signed
//! X-before-Z Pauli maps each basis ket to one ket times a fourth root.
use super::*;

verus! {

pub(super) type Index = (bool, bool);

pub(super) open spec fn vector(m: Matrix, r: Index) -> Vector {
    match r { (false, false) => m.0, (false, true) => m.1, (true, false) => m.2, _ => m.3 }
}

pub(super) open spec fn get(v: Vector, r: Index) -> Gaussian {
    match r { (false, false) => v.0, (false, true) => v.1, (true, false) => v.2, _ => v.3 }
}

pub(super) open spec fn entry(m: Matrix, r: Index, x: Index) -> Gaussian {
    get(vector(m, r), x)
}

pub(super) open spec fn root(f: Phase) -> Gaussian {
    match f {
        (false, false) => (1, 0), (false, true) => (0, 1),
        (true, false) => (-1, 0), _ => (0, -1),
    }
}

pub(super) open spec fn move_by(p: Signed, x: Index) -> Index {
    (x.0 != p.0[0].x, x.1 != p.0[1].x)
}

pub(super) open spec fn amplitude(p: Signed, x: Index) -> Gaussian {
    root(((p.1.0 != (p.0[0].z && x.0)) != (p.0[1].z && x.1), p.1.1))
}

pub(super) open spec fn spike(i: Index, a: Gaussian) -> Vector {
    let z = (0int, 0int);
    match i {
        (false, false) => (a, z, z, z), (false, true) => (z, a, z, z),
        (true, false) => (z, z, a, z), _ => (z, z, z, a),
    }
}

spec fn sparse(p: Signed, x: Index) -> bool {
    let m = pauli(p).m;
    let j = move_by(p, x);
    &&& vector(transpose(m), x) == spike(j, amplitude(p, x))
    &&& vector(m, x) == spike(j, amplitude(p, j))
}

spec fn cases(k: int) -> bool
    decreases k,
{
    let p = input(k-1);
    k <= 0 || (cases(k-1) && sparse(p, (false, false)) && sparse(p, (false, true))
        && sparse(p, (true, false)) && sparse(p, (true, true)))
}

proof fn found(k: int, j: int, x: Index)
    requires 0 <= j < k, cases(k),
    ensures sparse(input(j), x),
    decreases k,
{
    hide(sparse);
    if j < k-1 { found(k-1, j, x); }
    else if x.0 { if x.1 {} } else { if x.1 {} }
}

proof fn shape(p: Signed, x: Index)
    requires p.0.len() == 2,
    ensures sparse(p, x),
{
    hide(sparse);
    assert(cases(64)) by (compute_only);
    let i = encode(p);
    found(64, i, x);
}

proof fn pos_pow(k: int)
    requires k >= 0,
    ensures pow2(k) > 0,
    decreases k,
{
    if k > 0 { pos_pow(k-1); }
}

proof fn cancel(k: int, a: int, b: int)
    requires k > 0, k*a == k*b,
    ensures a == b,
{
    assert(a == b) by (nonlinear_arith) requires k > 0, k*a == k*b;
}

proof fn scaled(g: Gaussian, m: Matrix, r: Index, x: Index)
    ensures entry(scale(g, m), r, x) == times(g, entry(m, r, x)),
{}

pub(super) proof fn cross(a: Scaled, b: Scaled, r: Index, x: Index)
    requires equal(a, b),
    ensures
        times((pow2(b.k/2), 0), entry(a.m, r, x)) == times((pow2(a.k/2), 0), entry(b.m, r, x)),
{
    scaled((pow2(b.k/2), 0), a.m, r, x);
    scaled((pow2(a.k/2), 0), b.m, r, x);
}

proof fn same(a: Scaled, b: Scaled, r: Index, x: Index)
    requires equal(a, b), a.k == b.k,
    ensures entry(a.m, r, x) == entry(b.m, r, x),
{
    hide(entry);
    cross(a, b, r, x);
    let v = entry(a.m, r, x);
    let z = entry(b.m, r, x);
    let k = pow2(a.k/2);
    pos_pow(a.k/2);
    cancel(k, v.0, z.0);
    cancel(k, v.1, z.1);
}

pub(super) proof fn multiply(a: Scaled, b: Scaled, r: Index, x: Index)
    ensures entry(mul(a, b).m, r, x) == dot(vector(a.m, r), vector(transpose(b.m), x)),
{
    hide(dot);
}

pub(super) proof fn pick(v: Vector, i: Index, a: Gaussian)
    ensures
        dot(v, spike(i, a)) == times(a, get(v, i)),
        dot(spike(i, a), v) == times(a, get(v, i)),
{
    commute(v.0, a); commute(v.1, a); commute(v.2, a); commute(v.3, a);
    if i.0 { if i.1 {} } else { if i.1 {} }
}

pub(super) proof fn column(m: Matrix, r: Index, x: Index)
    ensures get(vector(transpose(m), x), r) == entry(m, r, x),
{}

pub(super) proof fn local(t: Word, u: Scaled, a: Signed, r: Index, x: Index)
    requires a.0.len() == 2, all_inputs(t, u, 64),
    ensures
        times(amplitude(a, x), entry(u.m, r, move_by(a, x))) ==
        times(amplitude(run(t, a), move_by(run(t, a), r)), entry(u.m, move_by(run(t, a), r), x)),
{
    hide(entry); hide(times); hide(amplitude); hide(move_by); hide(dot);
    hide(spike); hide(vector); hide(transpose); hide(replay);
    every_row(t, u, a);
    let b = run(t, a);
    let j = move_by(b, r);
    shape(a, x);
    shape(b, r);
    same(mul(u, pauli(a)), mul(pauli(b), u), r, x);
    multiply(u, pauli(a), r, x);
    multiply(pauli(b), u, r, x);
    pick(vector(u.m, r), move_by(a, x), amplitude(a, x));
    pick(vector(transpose(u.m), x), j, amplitude(b, j));
    column(u.m, j, x);
    reveal(entry);
}
} // verus!
