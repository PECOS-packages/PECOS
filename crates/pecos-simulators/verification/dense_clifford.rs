// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Preservation of the signed, complete paired tableau by DenseStab gates.
use super::*;
use crate::dense_cx::{dense_h as hadamard, dense_rows as cnot};
use hadamard::QubitId;

#[path = "dense_phase.rs"]
mod diagonal;
#[path = "dense_cx_batch.rs"]
mod batch;
#[path = "dense_initial.rs"]
mod initial;

verus! {

enum Gate {
    H(Seq<QubitId>),
    S(int, bool),
    Pauli(int, bool, bool),
    Cx(int, int),
    Cz(int, int),
}

spec fn legal(g: Gate, n: int) -> bool {
    match g {
        Gate::H(t) => forall|i: int| 0 <= i < t.len() ==> #[trigger] t[i].0 < n,
        Gate::S(q, _) | Gate::Pauli(q, _, _) => 0 <= q < n,
        Gate::Cx(c, t) | Gate::Cz(c, t) => 0 <= c < n && 0 <= t < n && c != t,
    }
}

spec fn act(g: Gate, a: Label) -> Label {
    Seq::new(a.len(), |j: int| {
        let b = a[j];
        match g {
            Gate::H(t) => if hadamard::odd(t, t.len() as int, j) {
                Site { x: b.z, z: b.x }
            } else { b },
            Gate::S(q, _) => Site { x: b.x, z: b.z != (j == q && b.x) },
            Gate::Pauli(..) => b,
            Gate::Cx(c, t) => Site { x: b.x != (j == t && a[c].x), z: b.z != (j == c && a[t].z) },
            Gate::Cz(c, t) => Site { x: b.x, z: b.z != (j == t && a[c].x || j == c && a[t].x) },
        }
    })
}

proof fn undo(g: Gate, a: Label)
    requires legal(g, a.len() as int),
    ensures act(g, act(g, a)) == a,
{
    assert(act(g, act(g, a)) =~= a);
}

// For a two-site gate the cross terms cancel as soon as both sites
// enter the prefix. Local gates preserve the pairing at every site.
spec fn boundary(g: Gate, a: Label, b: Label, k: int) -> bool {
    match g {
        Gate::Cx(c, t) => ((c < k) != (t < k)) &&
            ((a[c].x && b[t].z) != (b[c].x && a[t].z)),
        Gate::Cz(c, t) => ((c < k) != (t < k)) &&
            ((a[c].x && b[t].x) != (b[c].x && a[t].x)),
        _ => false,
    }
}

spec fn odd_change(g: Gate, a: Label, k: int) -> bool {
    match g {
        Gate::Cx(c, t) => ((c < k) != (t < k)) && a[c].x && a[t].z,
        Gate::Cz(c, t) => ((c < k) != (t < k)) && a[c].x && a[t].x,
        Gate::S(q, _) => q < k && a[q].x,
        _ => false,
    }
}

proof fn symplectic(g: Gate, a: Label, b: Label, k: int)
    requires legal(g, a.len() as int), 0 <= k <= a.len() == b.len(),
    ensures
        pair(act(g, a), act(g, b), k) == (pair(a, b, k) != boundary(g, a, b, k)),
        overlap(act(g, a), k) == (overlap(a, k) != odd_change(g, a, k)),
    decreases k,
{
    if k > 0 {
        symplectic(g, a, b, k - 1);
        let j = k - 1;
        let x = act(g, a)[j];
        let y = act(g, b)[j];
        assert(((x.x && y.z) != (x.z && y.x)) ==
            (((a[j].x && b[j].z) != (a[j].z && b[j].x)) !=
                (boundary(g, a, b, k) != boundary(g, a, b, j))));
        assert((x.x && x.z) == ((a[j].x && a[j].z) !=
                (odd_change(g, a, k) != odd_change(g, a, j))));
    }
}

// Conjugate in X-before-Z order. H contributes a sign per Y, S and
// S-dagger multiply by i and -i on X, and CZ reorders one Z past X.
spec fn y_count(a: Label, t: Seq<QubitId>, k: int) -> bool
    decreases k,
{
    k > 0 && (y_count(a, t, k - 1) != (a[t[k - 1].0 as int].x && a[t[k - 1].0 as int].z))
}

spec fn signed(g: Gate, a: Label, f: (bool, bool)) -> (bool, bool) {
    let flip = match g {
        Gate::H(t) => y_count(a, t, t.len() as int),
        Gate::Pauli(q, x, z) => (x && a[q].z) != (z && a[q].x),
        Gate::S(q, dagger) => a[q].x && (f.1 != dagger),
        Gate::Cx(..) => false,
        Gate::Cz(c, t) => a[c].x && a[t].x,
    };
    (f.0 != flip, f.1 != odd_change(g, a, a.len() as int))
}

spec fn views(a: Group, r: Rows, n: int) -> bool {
    packed(a, n) && transposed(n, r.x, a.x) && transposed(n, r.z, a.z)
}

spec fn applied(g: Gate, a: Group, b: Group, r: Rows, n: int) -> bool {
    &&& views(b, r, n)
    &&& forall|i: int| 0 <= i < n ==> #[trigger] label(b, n, i) == act(g, label(a, n, i))
    &&& forall|i: int| 0 <= i < n ==> #[trigger] phase(b, i) == signed(g, label(a, n, i), phase(a, i))
}

proof fn pull_back(g: Gate, a: Label, r: Label, n: int)
    requires legal(g, n), a.len() == r.len() == n,
    ensures pair(act(g, a), r, n) == pair(a, act(g, r), n),
{
    undo(g, a);
    symplectic(g, act(g, a), r, n);
}

// Both checked generator updates imply a signed transition of the whole
// tableau. No assumption about signs or commutators of the output is needed.
spec fn result(g: Gate, a: State, b: State, r: Rows, d: Rows) -> bool {
    &&& b.n == a.n
    &&& valid_dual(b, r, d)
    &&& forall|i: int, u: bool| 0 <= i < a.n ==> #[trigger] row(tableau(b), i, u)
        == act(g, row(tableau(a), i, u))
    &&& forall|i: int, u: bool| 0 <= i < a.n ==> #[trigger] phase(group(b, u), i)
        == signed(g, row(tableau(a), i, u), phase(group(a, u), i))
}

proof fn preserve(g: Gate, a: State, b: State, r: Rows, d: Rows)
    requires
        sound(a), b.n == a.n, legal(g, a.n),
        applied(g, a.s, b.s, r, a.n), applied(g, a.d, b.d, d, a.n),
    ensures result(g, a, b, r, d),
{
    let n = a.n;
    let t = tableau(a);
    let v = tableau(b);
    assert forall|i: int, u: bool| 0 <= i < n implies
        #[trigger] row(v, i, u) == act(g, row(t, i, u)) &&
        phase(group(b, u), i) == signed(g, row(t, i, u), phase(group(a, u), i)) &&
        phase(group(b, u), i).1 == overlap(row(v, i, u), n) by {
        assert(row(t, i, u) =~= label(group(a, u), n, i));
        assert(row(v, i, u) =~= label(group(b, u), n, i));
        if u { assert(applied(g, a.d, b.d, d, n)); } else { assert(applied(g, a.s, b.s, r, n)); }
        symplectic(g, row(t, i, u), row(t, i, u), n);
    }
    assert forall|i: int, j: int, u: bool, w: bool| 0 <= i < n && 0 <= j < n implies
        #[trigger] pair(row(v, i, u), row(v, j, w), n) == (i == j && u != w) by {
        symplectic(g, row(t, i, u), row(t, j, w), n);
    }
    assert forall|x: Label, y: Label| x.len() == n && y.len() == n &&
        #[trigger] signatures_match(v, x, y) implies x == y by {
        assert forall|i: int, u: bool| 0 <= i < n implies
            #[trigger] pair(act(g, x), row(t, i, u), n) == pair(act(g, y), row(t, i, u), n) by {
            pull_back(g, x, row(t, i, u), n);
            pull_back(g, y, row(t, i, u), n);
            assert(pair(x, row(v, i, u), n) == pair(y, row(v, i, u), n));
        }
        assert(signatures_match(t, act(g, x), act(g, y)));
        assert(act(g, x) == act(g, y));
        undo(g, x);
        undo(g, y);
    }
}

// Bridge the sparse CX kernel's word/lane contract to flat coordinates.
proof fn cx_input(r: Seq<u64>, x: Seq<u64>, n: usize, w: usize)
    requires transposed(n as int, r, x), clean(x, n as int), w == width(n as int),
    ensures cnot::consistent(r, x, n, w),
{
    assert forall|q: usize| q < n implies #[trigger] cnot::agrees(r, x, n, w, q) by {
        assert forall|i: usize, k: u32| i < w && k < 64 && 64 * i + k < n implies
            bit(r[cnot::pos(w, (q / 64) as usize, i, k)], (q % 64) as u32) ==
                #[trigger] bit(x[q * w + i], k) by {
            let g = 64 * i + k;
            assert(g / 64 == i && g % 64 == k);
            assert(64 * (q as int / 64) + q % 64 == q);
        }
    }
    assert forall|q: usize| q < n implies #[trigger] cnot::padded(x, n, w, q) by {
        assert forall|i: usize, k: u32| i < w && k < 64 && #[trigger] bit(x[q * w + i], k)
            implies 64 * i + k < n by {
            assert(entry(x, n as int, q as int, 64 * i + k));
        }
    }
}

proof fn cx_plane(a: Seq<u64>, b: Seq<u64>, n: usize, w: usize, c: usize, t: usize)
    requires
        clean(a, n as int), w == width(n as int), c < n, t < n,
        crate::dense_cx::changed(a, b, w, c, t),
    ensures
        clean(b, n as int),
        forall|q: int, i: int| 0 <= q < n && 0 <= i < n ==>
            #[trigger] entry(b, n as int, q, i) ==
                (entry(a, n as int, q, i) != (q == t && entry(a, n as int, c as int, i))),
{
    let m = n as int;
    assert forall|q: int, i: int| 0 <= q < n && 0 <= i < 64 * w implies
        #[trigger] entry(b, m, q, i) == (entry(a, m, q, i) != (q == t && entry(a, m, c as int, i))) by {
        offset(q, i / 64, m, w as int, t as int);
        if q == t {
            crate::dense_cx::xor_bit(a[t * w + i / 64], a[c * w + i / 64], (i % 64) as u32);
        }
    }
}

fn check_cx(
    rx: &mut [u64], rz: &mut [u64], x: &mut [u64], z: &mut [u64],
    m: &[u64], f: &[u64], n: usize, w: usize, c: usize, t: usize,
)
    requires
        views(planes_of(old(x)@, old(z)@, m@, f@), rows(old(rx)@, old(rz)@), n as int),
        c < n, t < n, c != t, w == width(n as int),
    ensures applied(Gate::Cx(c as int, t as int),
        planes_of(old(x)@, old(z)@, m@, f@), planes_of(final(x)@, final(z)@, m@, f@),
        rows(final(rx)@, final(rz)@), n as int),
{
    proof {
        cx_input(rx@, x@, n, w);
        cx_input(rz@, z@, n, w);
    }
    cnot::apply(rx, rz, x, z, n, w, c, t);
    proof {
        cx_plane(old(x)@, x@, n, w, c, t);
        cx_plane(old(z)@, z@, n, w, t, c);
        let a = planes_of(old(x)@, old(z)@, m@, f@);
        let b = planes_of(x@, z@, m@, f@);
        let g = Gate::Cx(c as int, t as int);
        assert forall|i: int| 0 <= i < n implies
            #[trigger] label(b, n as int, i) == act(g, label(a, n as int, i)) by {
            assert(label(b, n as int, i) =~= act(g, label(a, n as int, i)));
        }
    }
}

proof fn hadamard_sign(a: Group, n: int, t: Seq<QubitId>, k: int, i: usize)
    requires packed(a, n), 0 <= k <= t.len(),
        forall|j: int| 0 <= j < t.len() ==> #[trigger] t[j].0 < n, i < 64 * width(n),
    ensures
        hadamard::y_parity(a.x, a.z, t, k, width(n), i) == y_count(label(a, n, i as int), t, k),
        i >= n ==> !y_count(label(a, n, i as int), t, k),
    decreases k,
{
    if k > 0 {
        hadamard_sign(a, n, t, k - 1, i);
        let q = t[k - 1].0 as int;
        assert(q < n);
        assert(label(a, n, i as int)[q].x == entry(a.x, n, q, i as int));
        assert(label(a, n, i as int)[q].z == entry(a.z, n, q, i as int));
    }
}

fn check_h(
    rx: &mut [u64], rz: &mut [u64], x: &mut [u64], z: &mut [u64],
    m: &mut [u64], f: &[u64], n: usize, t: &[QubitId],
)
    requires
        views(planes_of(old(x)@, old(z)@, old(m)@, f@), rows(old(rx)@, old(rz)@), n as int),
        0 < n, forall|j: int| 0 <= j < t@.len() ==> #[trigger] t@[j].0 < n,
    ensures applied(Gate::H(t@),
        planes_of(old(x)@, old(z)@, old(m)@, f@), planes_of(final(x)@, final(z)@, final(m)@, f@),
        rows(final(rx)@, final(rz)@), n as int),
{
    proof {
        layout(n, m.len(), 0, x.len());
    }
    hadamard::apply(rx, rz, x, z, m, n, t);
    proof {
        let a = planes_of(old(x)@, old(z)@, old(m)@, f@);
        let b = planes_of(x@, z@, m@, f@);
        let g = Gate::H(t@);
        let w = width(n as int);
        assert forall|i: int| 0 <= i < 64 * w implies
            #[trigger] phase(b, i) == signed(g, label(a, n as int, i), phase(a, i)) &&
            (i >= n ==> !selected(b.minus, i)) by {
            assert(i <= usize::MAX);
            hadamard::sign_parity(a.x, a.z, a.minus, t@, t@.len() as int, i as usize);
            hadamard_sign(a, n as int, t@, t@.len() as int, i as usize);
            assert(b.minus[i / 64] == hadamard::signs(a.x, a.z, a.minus, t@, t@.len() as int, i / 64));
            assert(selected(b.minus, i) == (selected(a.minus, i) != y_count(label(a, n as int, i), t@, t@.len() as int)));
            assert(phase(b, i) == signed(g, label(a, n as int, i), phase(a, i)));
        }
        assert forall|i: int| n <= i < 64 * w implies !#[trigger] selected(b.minus, i) by {
            assert(!phase(b, i).0);
        }
        assert forall|q: int, i: int| 0 <= q < n && n <= i < 64 * w implies
            !#[trigger] entry(b.x, n as int, q, i) && !entry(b.z, n as int, q, i) by {
            assert(!entry(a.x, n as int, q, i) && !entry(a.z, n as int, q, i));
        }
        assert(clean(b.x, n as int));
        assert forall|q: int, i: int| 0 <= q < n && n <= i < 64 * width(n as int) implies
            !#[trigger] entry(b.z, n as int, q, i) by { assert(!entry(b.x, n as int, q, i)); }
        assert(clean(b.z, n as int));
        assert(padded(b.minus, n as int));
        assert(views(b, rows(rx@, rz@), n as int));
        assert forall|i: int| 0 <= i < n implies
            #[trigger] label(b, n as int, i) == act(g, label(a, n as int, i)) by {
            assert(label(b, n as int, i) =~= act(g, label(a, n as int, i)));
        }
    }
}

fn check_both_h(
    n: usize, targets: &[QubitId],
    rx: &mut [u64], rz: &mut [u64], sx: &mut [u64], sz: &mut [u64], sm: &mut [u64], si: &mut [u64],
    ux: &mut [u64], uz: &mut [u64], dx: &mut [u64], dz: &mut [u64], dm: &mut [u64], di: &mut [u64],
)
    requires
        forall|i: int| 0 <= i < targets@.len() ==> #[trigger] targets@[i].0 < n,
        valid_dual(state(n as int,
            planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
            planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@)),
            rows(old(rx)@, old(rz)@), rows(old(ux)@, old(uz)@)),
    ensures result(Gate::H(targets@),
        state(n as int,
            planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
            planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@)),
        state(n as int,
            planes_of(final(sx)@, final(sz)@, final(sm)@, final(si)@),
            planes_of(final(dx)@, final(dz)@, final(dm)@, final(di)@)),
        rows(final(rx)@, final(rz)@), rows(final(ux)@, final(uz)@)),
{
    check_h(rx, rz, sx, sz, sm, si, n, targets);
    check_h(ux, uz, dx, dz, dm, di, n, targets);
    proof {
        preserve(Gate::H(targets@),
            state(n as int,
                planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
                planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@)),
            state(n as int,
                planes_of(sx@, sz@, sm@, si@),
                planes_of(dx@, dz@, dm@, di@)),
            rows(rx@, rz@), rows(ux@, uz@));
    }
}

fn check_both_cx(
    n: usize, w: usize, c: usize, t: usize,
    rx: &mut [u64], rz: &mut [u64], sx: &mut [u64], sz: &mut [u64], sm: &mut [u64], si: &mut [u64],
    ux: &mut [u64], uz: &mut [u64], dx: &mut [u64], dz: &mut [u64], dm: &mut [u64], di: &mut [u64],
)
    requires
        w == width(n as int), c < n, t < n, c != t,
        valid_dual(state(n as int,
            planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
            planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@)),
            rows(old(rx)@, old(rz)@), rows(old(ux)@, old(uz)@)),
    ensures result(Gate::Cx(c as int, t as int),
        state(n as int,
            planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
            planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@)),
        state(n as int,
            planes_of(final(sx)@, final(sz)@, final(sm)@, final(si)@),
            planes_of(final(dx)@, final(dz)@, final(dm)@, final(di)@)),
        rows(final(rx)@, final(rz)@), rows(final(ux)@, final(uz)@)),
{
    check_cx(rx, rz, sx, sz, sm, si, n, w, c, t);
    check_cx(ux, uz, dx, dz, dm, di, n, w, c, t);
    proof {
        preserve(Gate::Cx(c as int, t as int),
            state(n as int,
                planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
                planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@)),
            state(n as int,
                planes_of(sx@, sz@, sm@, si@),
                planes_of(dx@, dz@, dm@, di@)),
            rows(rx@, rz@), rows(ux@, uz@));
    }
}

} // verus!
