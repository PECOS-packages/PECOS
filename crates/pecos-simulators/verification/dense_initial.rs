// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! The computational zero state is a complete signed symplectic basis.
use super::*;
use super::production as collapse;

#[path = "../src/dense_stab/initialize.rs"]
mod initialize;

verus! {

spec fn identity(x: Seq<u64>, n: int, end: int) -> bool {
    &&& x.len() == n * width(n)
    &&& forall|q: int, i: int| 0 <= q < n && 0 <= i < 64 * width(n) ==>
        #[trigger] entry(x, n, q, i) == (q == i && q < end)
}

spec fn zero(x: Seq<u64>) -> bool {
    forall|j: int| 0 <= j < x.len() ==> #[trigger] x[j] == 0
}

proof fn start(x: Seq<u64>, n: int)
    requires x.len() == n * width(n), n >= 0, zero(x),
    ensures identity(x, n, 0),
{
    empty_mask();
    assert forall|q: int, i: int| 0 <= q < n && 0 <= i < 64 * width(n) implies
        !#[trigger] entry(x, n, q, i) by {
        offset(q, i / 64, n, width(n), q);
    }
}

proof fn diagonal(x: Seq<u64>, y: Seq<u64>, n: int, g: int)
    requires
        0 <= g < n, identity(x, n, g),
        y == x.update(g * width(n) + g / 64, 1u64 << (g % 64) as u32),
    ensures identity(y, n, g + 1),
{
    let w = width(n);
    let l = (g % 64) as u32;
    offset(g, g / 64, n, w, g);
    assert forall|q: int, i: int| 0 <= q < n && 0 <= i < 64 * w implies
        #[trigger] entry(y, n, q, i) == (q == i && q < g + 1) by {
        offset(q, i / 64, n, w, g);
        if q == g && i / 64 == g / 64 {
            let k = (i % 64) as u32;
            assert(bit(1u64 << l, k) == (l == k)) by (bit_vector) requires l < 64, k < 64;
        } else {
            assert(entry(y, n, q, i) == entry(x, n, q, i));
        }
    }
}

proof fn transpose(r: Seq<u64>, c: Seq<u64>, n: int, end: int)
    requires identity(r, n, end), identity(c, n, end),
    ensures transposed(n, r, c), clean(c, n),
{
    let w = width(n);
    assert forall|i: int, j: int, k: u32| 0 <= i < n && 0 <= j < w && k < 64 implies
        #[trigger] bit(r[i * w + j], k) == (64 * j + k < n &&
            bit(c[(64 * j + k) * w + i / 64], (i % 64) as u32)) by {
        let q = 64 * j + k;
        offset(i, j, n, w, i);
        assert(q / 64 == j && q % 64 == k);
        assert(bit(r[i * w + j], k) == entry(r, n, i, q));
        assert(entry(r, n, i, q) == (i == q && i < end));
        if q < n {
            offset(q, i / 64, n, w, q);
            assert(entry(c, n, q, i) == (i == q && q < end));
        }
    }
}

pub(super) open spec fn basis(n: int, i: int, dual: bool) -> Label {
    Seq::new(n as nat, |q: int| Site { x: dual && i == q, z: !dual && i == q })
}

proof fn coordinates(a: Label, i: int, d: bool, k: int)
    requires 0 <= i < a.len(), 0 <= k <= a.len(),
    ensures
        pair(a, basis(a.len() as int, i, d), k) == (i < k && if d { a[i].z } else { a[i].x }),
        !overlap(basis(a.len() as int, i, d), k),
    decreases k,
{
    if k > 0 {
        coordinates(a, i, d, k - 1);
        assert(basis(a.len() as int, i, d)[k - 1] ==
            (Site { x: d && i == k - 1, z: !d && i == k - 1 }));
    }
}

pub(super) open spec fn initial(a: State, r: Rows, d: Rows) -> bool {
    &&& aligned(a, r, d)
    &&& packed(a.s, a.n) && packed(a.d, a.n)
    &&& a.n > 0 ==> valid_dual(a, r, d)
    &&& forall|i: int, u: bool| 0 <= i < a.n ==>
        #[trigger] row(tableau(a), i, u) == basis(a.n, i, u) && phase(group(a, u), i) == (false, false)
}

proof fn establish(a: State, r: Rows, d: Rows)
    requires
        a.n >= 0,
        identity(a.s.x, a.n, 0), identity(a.s.z, a.n, a.n),
        identity(a.d.x, a.n, a.n), identity(a.d.z, a.n, 0),
        identity(r.x, a.n, 0), identity(r.z, a.n, a.n),
        identity(d.x, a.n, a.n), identity(d.z, a.n, 0),
        zero(a.s.minus), zero(a.s.imag), zero(a.d.minus), zero(a.d.imag),
        a.s.minus.len() == a.s.imag.len() == a.d.minus.len() == a.d.imag.len() == width(a.n),
    ensures initial(a, r, d),
{
    let n = a.n;
    let t = tableau(a);
    empty_mask();
    transpose(r.x, a.s.x, n, 0);
    transpose(r.z, a.s.z, n, n);
    transpose(d.x, a.d.x, n, n);
    transpose(d.z, a.d.z, n, 0);
    assert forall|i: int, u: bool| 0 <= i < n implies
        #[trigger] row(t, i, u) == basis(n, i, u) && phase(group(a, u), i) == (false, false) &&
        !overlap(row(t, i, u), n) by {
        assert(row(t, i, u) =~= basis(n, i, u));
        coordinates(row(t, i, u), i, u, n);
    }
    assert forall|i: int, j: int, u: bool, v: bool| 0 <= i < n && 0 <= j < n implies
        #[trigger] pair(row(t, i, u), row(t, j, v), n) == (i == j && u != v) by {
        coordinates(row(t, i, u), j, v, n);
        assert(row(t, i, u)[j] == basis(n, i, u)[j]);
    }
    assert forall|x: Label, y: Label| x.len() == n && y.len() == n &&
        #[trigger] signatures_match(t, x, y) implies x == y by {
        assert forall|i: int| 0 <= i < n implies x[i] == y[i] by {
            coordinates(x, i, false, n);
            coordinates(y, i, false, n);
            coordinates(x, i, true, n);
            coordinates(y, i, true, n);
            assert(pair(x, row(t, i, false), n) == pair(y, row(t, i, false), n));
            assert(pair(x, row(t, i, true), n) == pair(y, row(t, i, true), n));
        }
        assert(x =~= y);
    }
}

pub(super) fn reset(
    n: usize, w: usize, rx: &mut [u64], rz: &mut [u64], sx: &mut [u64], sz: &mut [u64],
    sm: &mut [u64], si: &mut [u64], tx: &mut [u64], tz: &mut [u64], dx: &mut [u64],
    dz: &mut [u64], dm: &mut [u64], di: &mut [u64],
)
    requires
        w == width(n as int),
        old(sx).len() == old(sz).len() == old(dx).len() == old(dz).len() == n * w,
        old(rx).len() == old(rz).len() == old(tx).len() == old(tz).len() == n * w,
        old(sm).len() == old(si).len() == old(dm).len() == old(di).len() == w,
    ensures initial(state(n as int,
        planes_of(final(sx)@, final(sz)@, final(sm)@, final(si)@),
        planes_of(final(dx)@, final(dz)@, final(dm)@, final(di)@)),
        rows(final(rx)@, final(rz)@), rows(final(tx)@, final(tz)@)),
{
    initialize::initialize(n, w, rx, rz, sx, sz, sm, si, tx, tz, dx, dz, dm, di);
}

// A concrete caller with no tableau assumptions. Start with dirty
// buffers, prepare a Bell pair and take either random measurement branch.
fn check_bell(outcome: bool) -> (repeat: Option<bool>)
    ensures repeat == Some(outcome),
{
    let dirty = [u64::MAX; 2];
    let (mut rx, mut rz, mut sx, mut sz) = (dirty, dirty, dirty, dirty);
    let (mut tx, mut tz, mut dx, mut dz) = (dirty, dirty, dirty, dirty);
    let (mut sm, mut si, mut dm, mut di) = ([1u64], [1u64], [1u64], [1u64]);
    initialize::initialize(2, 1,
        &mut rx, &mut rz, &mut sx, &mut sz, &mut sm, &mut si,
        &mut tx, &mut tz, &mut dx, &mut dz, &mut dm, &mut di);
    let ghost a = state(2, planes_of(sx@, sz@, sm@, si@), planes_of(dx@, dz@, dm@, di@));
    assert(row(tableau(a), 0, false)[0].z);
    let targets = [QubitId(0)];
    check_both_h(2, &targets,
        &mut rx, &mut rz, &mut sx, &mut sz, &mut sm, &mut si,
        &mut tx, &mut tz, &mut dx, &mut dz, &mut dm, &mut di);
    let ghost b = state(2, planes_of(sx@, sz@, sm@, si@), planes_of(dx@, dz@, dm@, di@));
    proof {
        reveal_with_fuel(hadamard::odd, 2);
        assert(hadamard::odd(targets@, 1, 0));
        assert(row(tableau(b), 0, false)[0].x);
    }
    check_both_cx(2, 1, 0, 1,
        &mut rx, &mut rz, &mut sx, &mut sz, &mut sm, &mut si,
        &mut tx, &mut tz, &mut dx, &mut dz, &mut dm, &mut di);
    proof {
        let c = state(2, planes_of(sx@, sz@, sm@, si@), planes_of(dx@, dz@, dm@, di@));
        assert(row(tableau(c), 0, false)[0].x);
        assert(row(tableau(c), 0, false)[1].x);
        column_bit(sx@, 2, 0, 0);
        empty_mask();
        assert(selected(column(sx@, 2, 0), 0));
        assert(column(sx@, 2, 0)[0] != 0);
        assert(!clear(column(sx@, 2, 0)));
    }
    let mut xs = Vec::new();
    let mut zs = Vec::new();
    let mut mask = [u64::MAX];
    check_measurement(2, 1, 0, outcome,
        &mut sx, &mut sz, &mut sm, &mut si, &mut dx, &mut dz, &mut dm, &mut di,
        &mut rx, &mut rz, &mut tx, &mut tz, &mut xs, &mut zs, &mut mask)
}
} // verus!
