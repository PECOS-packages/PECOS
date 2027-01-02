// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! The measurement sign from commutation coordinates, including products
//! of arbitrarily many signed stabilizers in the deterministic case.
use super::*;
use crate::mz_selection::{shift, suffix, clear_lowest};
use crate::{block, product, scalar};

verus! {

pub(super) open spec fn intersections(a: Seq<u64>, b: Seq<u64>, k: int) -> bool
    decreases k,
{
    k > 0 && (intersections(a, b, k-1) != ((a[k-1] & b[k-1]).count_ones() % 2 == 1))
}


// The parity contributed by all rows before k at this site. Terms past
// n vanish because the mask is padded, including on a partial last word.
spec fn component(t: Tableau, m: Seq<u64>, q: int, k: int) -> bool {
    support(t, m, if k < t.n { k } else { t.n })[q].x
}

proof fn span_length(t: Tableau, m: Seq<u64>, k: int)
    requires 0 <= k <= t.n, padded(m, t.n),
    ensures support(t, m, k).len() == t.n,
    decreases k,
{
    if k > 0 { span_length(t, m, k-1); }
}

proof fn lanes(t: Tableau, m: Seq<u64>, q: int, j: int, l: int)
    requires 0 <= q < t.n, padded(m, t.n), t.sx.len() == t.n * width(t.n),
        0 <= j < m.len(), 0 <= l <= 64,
    ensures ({
        let c = column(t.sx, t.n, q);
        let x = suffix(m[j], l);
        let y = suffix(c[j], l);
        component(t, m, q, 64*j+64) == (component(t, m, q, 64*j+l) != ((x & y).count_ones() % 2 == 1))
    }),
    decreases 64-l,
{
    let c = column(t.sx, t.n, q);
    assert(q*width(t.n)+width(t.n) <= t.sx.len()) by (nonlinear_arith)
        requires 0 <= q < t.n, 0 <= width(t.n), t.sx.len() == t.n * width(t.n);
    if l == 64 {
        assert(0u64 & 0u64 == 0) by (bit_vector);
        crate::count_step(0);
    } else {
        let k = 64*j+l;
        assert(k/64 == j && k%64 == l);
        shift(m[j], l);
        shift(c[j], l);
        crate::count_lane(suffix(m[j], l), suffix(c[j], l));
        column_bit(t.sx, t.n, q, k);
        if k < t.n {
            span_length(t, m, k);
            assert(row(t, k, false)[q].x == entry(t.sx, t.n, q, k));
            if selected(m, k) {
                assert(support(t, m, k+1)[q].x == (support(t, m, k)[q].x != row(t, k, false)[q].x));
            }
        } else {
            assert(!selected(m, k));
        }
        lanes(t, m, q, j, l+1);
    }
}

proof fn words(t: Tableau, m: Seq<u64>, q: int, k: int)
    requires 0 <= q < t.n, padded(m, t.n), t.sx.len() == t.n * width(t.n), 0 <= k <= m.len(),
    ensures component(t, m, q, 64*k) == intersections(m, column(t.sx, t.n, q), k),
    decreases k,
{
    if k == 0 {
        assert(!target(t.n, t.n)[q].x);
    } else {
        words(t, m, q, k-1);
        lanes(t, m, q, k-1, 0);
        let a = m[k-1];
        let b = column(t.sx, t.n, q)[k-1];
        assert(a >> 0 == a && b >> 0 == b) by (bit_vector);
    }
}

pub(super) open spec fn offset(a: State, m: Mask, q: int) -> bool {
    let w = width(a.n);
    intersections(m.0, column(a.d.x, a.n, q), w) != intersections(m.1, column(a.s.x, a.n, q), w)
}

pub(super) proof fn label_bit(a: State, m: Mask, q: int)
    requires sound(a), fits(m, a.n), 0 <= q < a.n,
    ensures offset(a, m, q) == decode::decode(tableau(a), m)[q].x,
{
    let t = tableau(a);
    let v = decode::swap(t);
    words(t, m.1, q, width(t.n));
    words(v, m.0, q, width(t.n));
    decode::reconstruct(t, m);
    assert(support(t, m.1, t.n).len() == t.n);
}

// Changing only minus signs adds twice the overlap parity in Z/4.
// All basis permutations and crossing phases are identical.
proof fn count_xor(m: u64, a: u64, b: u64)
    ensures (m & (a ^ b)).count_ones() % 2 == ((m & a).count_ones() + (m & b).count_ones()) % 2,
    decreases m,
{
    if m == 0 {
        assert(0u64 & a == 0 && 0u64 & b == 0 && 0u64 & (a ^ b) == 0) by (bit_vector);
        crate::count_step(0);
    } else {
        crate::count_lane(m, a);
        crate::count_lane(m, b);
        crate::count_lane(m, a ^ b);
        crate::dense_cx::xor_bit(a, b, 0);
        assert((a ^ b) / 2 == ((a / 2) ^ (b / 2))) by (bit_vector);
        count_xor(m / 2, a / 2, b / 2);
    }
}

#[verifier::spinoff_prover]
proof fn same_crossings(x: Seq<u64>, z: Seq<u64>, w: int, j: int, mask: u64, a: Action, b: Action)
    requires a.basis == b.basis, 0 <= b.phase < 4,
    ensures ({
        let u = block(x, z, w, j, mask, a);
        let v = block(x, z, w, j, mask, b);
        u.basis == v.basis && 0 <= v.phase < 4 && (v.phase-u.phase)%4 == (b.phase-a.phase)%4
    }),
    decreases mask,
{
    if mask != 0 {
        let k = mask.trailing_zeros();
        clear_lowest(mask, k);
        same_crossings(x, z, w, j, mask ^ (1u64 << k), crate::act(x,z,w,j,k,a), crate::act(x,z,w,j,k,b));
    }
}

proof fn scalar_flip(m: u64, s: u64, i: u64, b: u64)
    ensures (scalar(m,s^b,i) - scalar(m,s,i))%4 == 2*(((b & m).count_ones()%2 == 1) as int),
{
    crate::scalar_counts(m,s,i);
    crate::scalar_counts(m,s^b,i);
    count_xor(m,s,b);
    assert(m & b == b & m) by (bit_vector);
}

proof fn signs(g: Group, b: Seq<u64>, c: Seq<u64>, n: int, k: int)
    requires packed(g, n), padded(b, n), padded(c, n), 0 <= k <= width(n),
    ensures ({
        let a = product(n, c, g.minus, g.imag, g.x, g.z, k);
        let d = product(n, c, xor(g.minus,b), g.imag, g.x, g.z, k);
        a.basis == d.basis && 0 <= d.phase < 4 && (d.phase-a.phase)%4 == 2*(intersections(b, c, k) as int)
    }),
    decreases k,
{
    if k > 0 {
        let j = k-1;
        signs(g, b, c, n, j);
        let h = xor(g.minus,b);
        let a = product(n, c, g.minus, g.imag, g.x, g.z, j);
        let d = product(n, c, h, g.imag, g.x, g.z, j);
        scalar_flip(c[j], g.minus[j], g.imag[j], b[j]);
        same_crossings(g.x, g.z, width(n), j, c[j],
            Action { phase: (a.phase+scalar(c[j],g.minus[j],g.imag[j]))%4, ..a },
            Action { phase: (d.phase+scalar(c[j],h[j],g.imag[j]))%4, ..d });
    }
}

proof fn blank(a: Seq<u64>, b: Seq<u64>, k: int)
    requires clear(b), 0 <= k <= a.len() == b.len(),
    ensures !intersections(a, b, k),
    decreases k,
{
    if k > 0 {
        blank(a,b,k-1);
        assert(b[k-1] == 0);
        let w = a[k-1];
        assert(w & 0u64 == 0) by (bit_vector);
        crate::count_step(0);
    }
}

pub(super) proof fn fixed(a: State, m: Mask, q: int, raw: bool)
    requires sound(a), fits(m, a.n),
        read(a, a, q, MeasurementResult { outcome: raw, is_deterministic: true }),
    ensures read(corrected(a,m), corrected(a,m), q,
        MeasurementResult { outcome: raw != offset(a,m,q), is_deterministic: true }),
{
    let n = a.n;
    packed_column(a.d.x, n, q);
    packed_column(a.s.x, n, q);
    blank(m.1, column(a.s.x, n, q), width(n));
    signs(a.s, m.0, column(a.d.x, n, q), n, width(n));
}
} // verus!
