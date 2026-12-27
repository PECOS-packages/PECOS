// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Refinement of dual-layout random Z collapse to the signed transition.
use super::production as single;
use super::*;
use crate::pivot as update;

#[path = "../src/dense_stab/xor.rs"]
mod xor;
#[path = "../src/dense_stab/collapse.rs"]
mod production;

#[path = "dense_clifford.rs"]
mod clifford;

verus! {

spec fn xor_prefix(a: Seq<u64>, b: Seq<u64>, src: Seq<u64>, end: int) -> bool {
    &&& a.len() == b.len() == src.len()
    &&& forall|i: int| 0 <= i < a.len() ==>
        #[trigger] b[i] == if i < end { a[i] ^ src[i] } else { a[i] }
}

// The scan consumes whole words and skips runs of zeros within a word.
spec fn sites(r: Seq<u64>, end: int) -> Seq<usize>
    decreases end,
{
    if end <= 0 { Seq::empty() } else {
        let xs = sites(r, end - 1);
        if selected(r, end - 1) { xs.push((end - 1) as usize) } else { xs }
    }
}

proof fn skip(r: Seq<u64>, lo: int, hi: int)
    requires
        0 <= lo <= hi <= 64 * r.len(),
        forall|i: int| lo <= i < hi ==> !#[trigger] selected(r, i),
    ensures sites(r, lo) == sites(r, hi),
    decreases hi,
{
    if lo < hi { skip(r, lo, hi - 1); }
}

spec fn scan_prefix(r: Seq<u64>, j: int, m: u64, xs: Seq<usize>, b: int) -> bool {
    &&& 0 <= b <= 64
    &&& xs == sites(r, 64 * j + b)
    &&& forall|k: u32| k < 64 ==> #[trigger] bit(m, k) == (b <= k && bit(r[j], k))
}

spec fn scanning(r: Seq<u64>, j: int, m: u64, xs: Seq<usize>) -> bool {
    exists|b: int| scan_prefix(r, j, m, xs, b)
}

proof fn progress(r: Seq<u64>, j: int, m: u64, b: int)
    requires 0 <= j < r.len(), 0 <= b <= 64,
        forall|k: u32| k < 64 ==> #[trigger] bit(m, k) == (b <= k && bit(r[j], k)),
    ensures scanning(r, j, m, sites(r, 64 * j + b)),
{
    assert(scan_prefix(r, j, m, sites(r, 64 * j + b), b));
}

proof fn scan_step(r: Seq<u64>, j: int, m: u64, xs: Seq<usize>)
    requires
        0 <= j < r.len(), 64 * r.len() <= usize::MAX, scanning(r, j, m, xs),
    ensures
        m == 0 ==> xs == sites(r, 64 * j + 64),
        m != 0 ==> ({
            let next = m & ((m - 1) as u64);
            &&& next < m
            &&& scanning(r, j, next, xs.push((64 * j + m.trailing_zeros()) as usize))
        }),
{
    let b = choose|b: int| scan_prefix(r, j, m, xs, b);
    let k = m.trailing_zeros();
    if m != 0 { clear_lowest(m, k); assert(bit(m, k)); }
    else { assert(k == 64); empty_mask(); }
    assert forall|i: int| 64 * j + b <= i < 64 * j + k implies !#[trigger] selected(r, i) by {
        let l = (i % 64) as u32;
        assert(i / 64 == j && b <= l < k);
        assert(!bit(m, l));
    }
    skip(r, 64 * j + b, 64 * j + k);
    if m != 0 {
        let i = 64 * j + k;
        let next = m & ((m - 1) as u64);
        assert(i / 64 == j && i % 64 == k);
        assert(sites(r, i + 1) == xs.push(i as usize));
        assert forall|l: u32| l < 64 implies #[trigger] bit(next, l) == (k + 1 <= l && bit(r[j], l)) by {
            assert(bit(next, l) == (l != k && bit(m, l)));
            if l < k { assert(!bit(m, l)); }
        }
        progress(r, j, next, k + 1);
    }
}

spec fn source(r: Seq<u64>, x: Seq<u64>, n: int, p: int) -> bool {
    &&& r.len() == width(n)
    &&& forall|i: int| 0 <= i < 64 * r.len() ==>
        #[trigger] selected(r, i) == (i < n && entry(x, n, i, p))
}

proof fn project(rows: Seq<u64>, x: Seq<u64>, n: int, p: int)
    requires transposed(n, rows, x), 0 <= p < n,
    ensures source(rows.subrange(p * width(n), p * width(n) + width(n)), x, n, p),
{
    let w = width(n);
    let r = rows.subrange(p * w, p * w + w);
    assert(0 <= p * w && p * w + w <= n * w) by (nonlinear_arith) requires 0 <= p < n, w > 0;
    assert forall|i: int| 0 <= i < 64 * w implies #[trigger] selected(r, i) == (i < n && entry(x, n, i, p)) by {
        assert(r[i / 64] == rows[p * w + i / 64]);
        assert(64 * (i / 64) + i % 64 == i);
    }
}

proof fn prefix(r: Seq<u64>, x: Seq<u64>, n: int, p: int, k: int)
    requires source(r, x, n, p), 0 <= p < n <= usize::MAX, 0 <= k <= n,
    ensures
        sites(r, k) == positions(x, n, p, k),
        sites(r, k).no_duplicates(),
        forall|j: int| 0 <= j < sites(r, k).len() ==> #[trigger] sites(r, k)[j] < k,
    decreases k,
{
    if k > 0 {
        prefix(r, x, n, p, k - 1);
        if selected(r, k - 1) {
            let a = sites(r, k - 1);
            let b = sites(r, k);
            assert forall|i: int, j: int| 0 <= i < b.len() && 0 <= j < b.len() && i != j
                implies #[trigger] b[i] != #[trigger] b[j] by {
                if i < a.len() { assert(b[i] == a[i]); }
                if j < a.len() { assert(b[j] == a[j]); }
            }
        }
    }
}

proof fn collected(r: Seq<u64>, x: Seq<u64>, n: int, p: int, xs: Seq<usize>)
    requires
        source(r, x, n, p), 0 <= p < n <= usize::MAX, x.len() == n * width(n),
        xs == sites(r, 64 * width(n)),
    ensures
        xs == positions(x, n, p, n), xs.no_duplicates(), valid_sites(x, xs, width(n)),
        forall|q: int| 0 <= q < n ==> #[trigger] entry(x, n, q, p) == listed(xs, xs.len() as int, q as usize),
{
    prefix(r, x, n, p, n);
    skip(r, n, 64 * width(n));
    assert forall|j: int| 0 <= j < xs.len() implies #[trigger] xs[j] * width(n) + width(n) <= x.len() by {
        let q = xs[j];
        let w = width(n);
        assert(q < n);
        assert(q * w + w <= n * w) by (nonlinear_arith) requires q < n, w > 0;
    }
    pivot_sites(x, x, n, p, xs);
}

// The prefix includes all completed mask words and the cleared lanes
// of the current word. The two planes advance in lockstep.
spec fn swept(a: Seq<u64>, b: Seq<u64>, src: Seq<u64>, m: Seq<u64>, n: int,
    end: int, rem: u64) -> bool {
    let w = m.len() as int;
    &&& a.len() == b.len() == n * w
    &&& src.len() == w
    &&& forall|k: u32| k < 64 && #[trigger] bit(rem, k) ==> end > 0 && bit(m[end - 1], k)
    &&& forall|i: int, j: int| 0 <= i < n && 0 <= j < w ==> {
        let x = a[i * w + j];
        #[trigger] b[i * w + j] == if selected(m, i) && !pending(end, rem, i) { x ^ src[j] } else { x }
    }
}

proof fn start(a: Seq<u64>, b: Seq<u64>, src: Seq<u64>, m: Seq<u64>, n: int, u: int)
    requires swept(a, b, src, m, n, u, 0), 0 <= u < m.len(),
    ensures swept(a, b, src, m, n, u + 1, m[u]),
{
    empty_mask();
    assert forall|i: int| 0 <= i < n && #[trigger] selected(m, i) implies
        pending(u, 0, i) == pending(u + 1, m[u], i) by {
        if i / 64 == u { assert(bit(m[u], (i % 64) as u32)); }
    }
}

spec fn changed(a: Seq<u64>, b: Seq<u64>, base: int, vals: Seq<u64>) -> bool {
    &&& a.len() == b.len()
    &&& forall|k: int| 0 <= k < a.len() ==> #[trigger] b[k] ==
        if base <= k < base + vals.len() { vals[k - base] } else { a[k] }
}

proof fn offset(i: int, j: int, n: int, w: int, g: int)
    requires 0 <= i < n, 0 <= j < w, 0 <= g < n,
    ensures 0 <= i * w + j < n * w, (g * w <= i * w + j < g * w + w) == (i == g),
{
    assert(0 <= i * w + j < n * w) by (nonlinear_arith)
        requires 0 <= i < n, 0 <= j < w;
    if i < g {
        vstd::arithmetic::mul::lemma_mul_inequality(i + 1, g, w);
        assert((i + 1) * w == i * w + w) by (nonlinear_arith);
    } else if i > g {
        vstd::arithmetic::mul::lemma_mul_inequality(g + 1, i, w);
        assert((g + 1) * w == g * w + w) by (nonlinear_arith);
    }
}

spec fn xor_at(a: Seq<u64>, b: Seq<u64>, src: Seq<u64>, base: int) -> bool {
    let values = b.subrange(base, base + src.len());
    &&& changed(a, b, base, values)
    &&& xor_prefix(a.subrange(base, base + src.len()), values, src, src.len() as int)
}

proof fn sweep_step(a: Seq<u64>, b: Seq<u64>, c: Seq<u64>, src: Seq<u64>,
    m: Seq<u64>, n: int, u: int, rem: u64, g: int)
    requires
        0 <= u < m.len(), rem != 0, g == 64 * u + rem.trailing_zeros(), 0 <= g < n,
        swept(a, b, src, m, n, u + 1, rem), xor_at(b, c, src, g * m.len()),
    ensures swept(a, c, src, m, n, u + 1, rem & ((rem - 1) as u64)),
{
    let k = rem.trailing_zeros();
    let rest = rem & ((rem - 1) as u64);
    let w = m.len() as int;
    clear_lowest(rem, k);
    assert(g / 64 == u && g % 64 == k);
    assert(selected(m, g));
    offset(g, 0, n, w, g);
    offset(g, w - 1, n, w, g);
    assert forall|i: int, j: int| 0 <= i < n && 0 <= j < w implies
        #[trigger] c[i * w + j] == if selected(m, i) && !pending(u + 1, rest, i) {
            a[i * w + j] ^ src[j] } else { a[i * w + j] } by {
        offset(i, j, n, w, g);
        let l = (i % 64) as u32;
        assert(bit(rest, l) == (l != k && bit(rem, l)));
        assert(pending(u + 1, rest, i) == (pending(u + 1, rem, i) && i != g));
        assert(b[i * w + j] == if selected(m, i) && !pending(u + 1, rem, i) {
            a[i * w + j] ^ src[j]
        } else { a[i * w + j] });
        if i == g {
            let vals = c.subrange(g * w, g * w + w);
            assert(vals[j] == b.subrange(g * w, g * w + w)[j] ^ src[j]);
            assert(c[i * w + j] == vals[j]);
        } else { assert(c[i * w + j] == b[i * w + j]); }
    }
}

proof fn destination(m: Seq<u64>, n: usize, u: usize, rem: u64)
    requires
        padded(m, n as int), u < m.len(), rem != 0,
        forall|k: u32| k < 64 && #[trigger] bit(rem, k) ==> bit(m[u as int], k),
    ensures
        64 * u + rem.trailing_zeros() < n,
        rem & ((rem - 1) as u64) < rem,
{
    let k = rem.trailing_zeros();
    clear_lowest(rem, k);
    let g = 64 * u + k;
    assert(g / 64 == u && g % 64 == k);
    assert(selected(m, g));
}

// A signed product excludes p. Column XOR includes p, cancelling its
// stabilizer support and copying it to the cleared destabilizer lane.
spec fn others(x: Seq<u64>, n: int, q: int, p: int, m: Seq<u64>) -> bool {
    &&& padded(m, n)
    &&& forall|i: int| 0 <= i < 64 * width(n) ==>
        #[trigger] selected(m, i) == (i != p && entry(x, n, q, i))
}

proof fn include(m: Seq<u64>, full: Seq<u64>, p: int)
    requires
        0 <= p < 64 * m.len(),
        full == m.update(p / 64, m[p / 64] | (1u64 << (p % 64) as u32)),
    ensures forall|i: int| 0 <= i < 64 * m.len() ==>
        #[trigger] selected(full, i) == (i == p || selected(m, i)),
{
    assert forall|i: int| 0 <= i < 64 * m.len() implies
        #[trigger] selected(full, i) == (i == p || selected(m, i)) by {
        if i / 64 == p / 64 {
            let a = m[p / 64];
            let k = (p % 64) as u32;
            let l = (i % 64) as u32;
            assert(bit(a | (1u64 << k), l) == (l == k || bit(a, l))) by (bit_vector)
                requires k < 64, l < 64;
        }
    }
}

struct Rows { x: Seq<u64>, z: Seq<u64> }

spec fn rows(x: Seq<u64>, z: Seq<u64>) -> Rows { Rows { x, z } }

spec fn masked_updates(g: Group, h: Group, n: int, q: int, p: int, r: Rows, t: Rows, src: Rows,
    xs: Seq<usize>, zs: Seq<usize>, f: (bool, bool), full: Seq<u64>, m: Seq<u64>) -> bool {
    let w = width(n);
    &&& others(g.x, n, q, p, m)
    &&& swept(r.x, t.x, src.x, m, n, w, 0) && swept(r.z, t.z, src.z, m, n, w, 0)
    &&& columns_updated(g.minus, g.imag, h.minus, h.imag, m, g.x, zs, f, w)
    &&& full.len() == w
    &&& forall|i: int| 0 <= i < 64 * w ==> #[trigger] selected(full, i) == (i == p || selected(m, i))
    &&& support_updated(g.x, h.x, full, xs, xs.len() as int, 0)
    &&& support_updated(g.z, h.z, full, zs, zs.len() as int, 0)
}

spec fn processed(g: Group, h: Group, n: int, q: int, p: int, r: Rows, t: Rows, src: Rows,
    xs: Seq<usize>, zs: Seq<usize>, f: (bool, bool), full: Seq<u64>) -> bool {
    exists|m: Seq<u64>| masked_updates(g, h, n, q, p, r, t, src, xs, zs, f, full, m)
}

// The destabilizer pass starts with the retired pivot cleared in the
// column view. All other inputs still represent the original tableau.
spec fn input(a: State, g: Group, p: int, d: bool) -> bool {
    &&& packed(g, a.n)
    &&& if d {
        &&& installed(a.d.x, g.x, a.n, p, a.n) && installed(a.d.z, g.z, a.n, p, a.n)
        &&& g.minus == a.d.minus && g.imag == a.d.imag
    } else { g == a.s }
}

spec fn pivot_updates(a: State, g: Group, h: Group, q: int, p: int,
    r: Rows, t: Rows, src: Rows, full: Seq<u64>, m: Seq<u64>) -> bool {
    masked_updates(g, h, a.n, q, p, r, t, src, positions(a.s.x, a.n, p, a.n), positions(a.s.z, a.n, p, a.n),
        phase(a.s, p), full, m)
}

// After the two products the old pivot is in D and its S support
// is empty. Its sign is still available for replace_phase.
spec fn after_xor(a: State, h: Group, q: int, p: int, d: bool) -> bool {
    &&& packed(h, a.n)
    &&& forall|i: int| 0 <= i < a.n ==> #[trigger] label(h, a.n, i) ==
        if i == p && !d { target(a.n, a.n) } else { next_row(tableau(a), q, p, i, d) }
    &&& forall|i: int| 0 <= i < a.n ==> #[trigger] turns(h, i) ==
        if i == p { turns(group(a, d), i) } else { next_phase(a, q, p, false, i, d) }
}

proof fn product_signs(a: State, g: Group, h: Group, q: int, p: int, d: bool,
    r: Rows, t: Rows, src: Rows, full: Seq<u64>, m: Seq<u64>, i: int)
    requires
        sound(a), a.n <= usize::MAX, pivot(tableau(a), q, p), input(a, g, p, d),
        pivot_updates(a, g, h, q, p, r, t, src, full, m), 0 <= i < 64 * width(a.n),
    ensures
        turns(h, i) == if i >= a.n || i == p { turns(group(a, d), i) }
            else { next_phase(a, q, p, false, i, d) },
{
    let n = a.n;
    let j = i / 64;
    let zs = positions(a.s.z, n, p, n);
    let c = crossing_word(g.x, zs, width(n), j, zs.len() as int);
    assert(crate::multiplied(g.minus[j], g.imag[j], h.minus[j], h.imag[j], m[j], c, phase(a.s, p)));
    assert(selected(m, i) == (i != p && entry(g.x, n, q, i)));
    if i < n && i != p {
        crossing(a.s, g, n, p, i, n);
        assert(label(a.s, n, p) == row(tableau(a), p, false));
        assert(label(g, n, i) =~= row(tableau(a), i, d));
        assert(label(g, n, i)[q].x == entry(g.x, n, q, i));
    }
}

proof fn derive_products(a: State, g: Group, h: Group, q: int, p: int, d: bool,
    r: Rows, t: Rows, src: Rows, full: Seq<u64>, m: Seq<u64>)
    requires
        sound(a), a.n <= usize::MAX, pivot(tableau(a), q, p), input(a, g, p, d),
        pivot_updates(a, g, h, q, p, r, t, src, full, m),
    ensures after_xor(a, h, q, p, d),
{
    let n = a.n;
    let w = width(n);
    let s = a.s;
    assert(selected(full, p));
    if clear(full) { zero_at(full, p); }
    assert forall|i: int| 0 <= i < n implies #[trigger] label(h, n, i) ==
        if i == p && !d { target(n, n) } else { next_row(tableau(a), q, p, i, d) } by {
        let expect = if i == p && !d { target(n, n) } else { next_row(tableau(a), q, p, i, d) };
        let old = row(tableau(a), i, d);
        let pivot = row(tableau(a), p, false);
        assert(selected(full, i) == (i == p || selected(m, i)));
        assert(selected(m, i) == (i != p && entry(g.x, n, q, i)));
        assert(old[q].x == entry(group(a, d).x, n, q, i));
        assert forall|j: int| 0 <= j < n implies #[trigger] label(h, n, i)[j] == expect[j] by {
            support_bit(g.x, h.x, s.x, full, n, p, j, i);
            support_bit(g.z, h.z, s.z, full, n, p, j, i);
            assert(pivot[j].x == entry(s.x, n, j, p));
            assert(old[j].x == entry(group(a, d).x, n, j, i));
        }
        assert(label(h, n, i) =~= expect);
    }
    assert forall|i: int| 0 <= i < n implies #[trigger] turns(h, i) ==
        if i == p { turns(group(a, d), i) } else { next_phase(a, q, p, false, i, d) } by {
        product_signs(a, g, h, q, p, d, r, t, src, full, m, i);
    }
    assert forall|j: int, i: int|
        #![trigger entry(h.x, n, j, i)]
        #![trigger entry(h.z, n, j, i)]
        0 <= j < n && n <= i < 64 * w implies !entry(h.x, n, j, i) && !entry(h.z, n, j, i) by {
        assert(!selected(full, i));
        support_bit(g.x, h.x, s.x, full, n, p, j, i);
        support_bit(g.z, h.z, s.z, full, n, p, j, i);
    }
    assert forall|i: int|
        #![trigger selected(h.minus, i)]
        #![trigger selected(h.imag, i)]
        n <= i < 64 * w implies !selected(h.minus, i) && !selected(h.imag, i) by {
        product_signs(a, g, h, q, p, d, r, t, src, full, m, i);
        assert(turns(group(a, d), i) == 0);
    }
}

spec fn slice(r: Seq<u64>, n: int, p: int) -> Seq<u64> {
    let w = width(n);
    r.subrange(p * w, p * w + w)
}

spec fn block(r: Rows, n: int, p: int) -> Rows {
    rows(slice(r.x, n, p), slice(r.z, n, p))
}

spec fn replacement(src: Seq<u64>, d: bool, z: bool, q: int) -> Seq<u64> {
    if d { src } else {
        Seq::new(src.len(), |j: int| if z && j == q / 64 { 1u64 << (q % 64) as u32 } else { 0u64 })
    }
}

spec fn placed(t: Rows, u: Rows, src: Rows, n: int, p: int, d: bool, q: int) -> bool {
    &&& changed(t.x, u.x, p * width(n), replacement(src.x, d, false, q))
    &&& changed(t.z, u.z, p * width(n), replacement(src.z, d, true, q))
}

proof fn finish_row(a: State, g: Group, q: int, p: int, d: bool, z: bool,
    r: Seq<u64>, t: Seq<u64>, u: Seq<u64>, s: Seq<u64>, m: Seq<u64>)
    requires
        sound(a), pivot(tableau(a), q, p), input(a, g, p, d),
        others(g.x, a.n, q, p, m),
        transposed(a.n, s, row_views::plane(a, false, z)),
        swept(r, t, slice(s, a.n, p), m, a.n, width(a.n), 0),
        changed(t, u, p * width(a.n), replacement(slice(s, a.n, p), d, z, q)),
    ensures
        row_views::row_words(a, q, p, d, z, r, s, u),
        d ==> slice(u, a.n, p) == slice(s, a.n, p),
{
    let n = a.n;
    let w = width(n);
    empty_mask();
    offset(p, 0, n, w, p);
    offset(p, w - 1, n, w, p);
    let src = slice(s, n, p);
    let vals = replacement(src, d, z, q);
    assert forall|i: int, j: int| 0 <= i < n && 0 <= j < w implies
        #[trigger] u[i * w + j] == if i == p { vals[j] }
            else if entry(group(a, d).x, n, q, i) { r[i * w + j] ^ s[p * w + j] } else { r[i * w + j] } by {
        offset(i, j, n, w, p);
        assert(!pending(w, 0, i));
        assert(selected(m, i) == (i != p && entry(g.x, n, q, i)));
        assert(t[i * w + j] == if selected(m, i) { r[i * w + j] ^ src[j] } else { r[i * w + j] });
    }
    if d { assert(slice(u, n, p) =~= src); }
}

// Discharge the independent row and column obligations of preserve_view.
proof fn combine(a: State, g: Group, h: Group, q: int, p: int, d: bool,
    r: Rows, t: Rows, u: Rows, s: Rows, full: Seq<u64>)
    requires
        sound(a), a.n <= usize::MAX, pivot(tableau(a), q, p), input(a, g, p, d),
        transposed(a.n, s.x, a.s.x), transposed(a.n, s.z, a.s.z),
        processed(g, h, a.n, q, p, r, t, block(s, a.n, p),
            positions(a.s.x, a.n, p, a.n), positions(a.s.z, a.n, p, a.n), phase(a.s, p), full),
        placed(t, u, block(s, a.n, p), a.n, p, d, q),
    ensures
        after_xor(a, h, q, p, d),
        row_views::row_words(a, q, p, d, false, r.x, s.x, u.x),
        row_views::row_words(a, q, p, d, true, r.z, s.z, u.z),
        d ==> block(u, a.n, p) == block(s, a.n, p),
{
    let src = block(s, a.n, p);
    let m = choose|m: Seq<u64>| masked_updates(g, h, a.n, q, p, r, t, src,
        positions(a.s.x, a.n, p, a.n), positions(a.s.z, a.n, p, a.n), phase(a.s, p), full, m);
    derive_products(a, g, h, q, p, d, r, t, src, full, m);
    finish_row(a, g, q, p, d, false, r.x, t.x, u.x, s.x, m);
    finish_row(a, g, q, p, d, true, r.z, t.z, u.z, s.z, m);
}

proof fn conclude(a: State, h: State, b: State, q: int, p: int, outcome: bool)
    requires
        sound(a), pivot(tableau(a), q, p), h.n == b.n == a.n,
        after_xor(a, h.s, q, p, false), after_xor(a, h.d, q, p, true),
        h.s.x == b.s.x, h.d.x == b.d.x, h.d.z == b.d.z,
        written(h.s.z, b.s.z, a.n, p, q, true), replaced_phases(h, b, p, outcome),
    ensures
        collapsed(a, b, q, p, outcome),
        sound(b), repeatable(b, q, p, outcome),
{
    let n = a.n;
    assert(label(h.s, n, p) == target(n, n));
    assert forall|j: int| #![trigger entry(h.s.x, n, j, p)] #![trigger entry(h.s.z, n, j, p)] 0 <= j < n implies
        !entry(h.s.x, n, j, p) && !entry(h.s.z, n, j, p) by {
        assert(label(h.s, n, p)[j] == target(n, n)[j]);
    }
    assert(installed(h.s.x, b.s.x, n, p, n));
    assert(installed(h.s.z, b.s.z, n, p, q));
    assert(finished(h, b, q, p, outcome));
    padding(h, b, q, p, outcome);
    assert forall|i: int, d: bool| 0 <= i < n implies
        #[trigger] row(tableau(b), i, d) == next_row(tableau(a), q, p, i, d) by {
        if i == p && !d {
            assert(row(tableau(b), i, d) =~= target(n, q));
        } else {
            assert(label(group(h, d), n, i) == next_row(tableau(a), q, p, i, d));
            assert(row(tableau(b), i, d) =~= label(group(h, d), n, i));
        }
    }
    assert forall|i: int, d: bool| 0 <= i < n implies
        exponent(#[trigger] phase(group(b, d), i).0, phase(group(b, d), i).1)
            == next_phase(a, q, p, outcome, i, d) by {
        transferred_phase(h, b, p, i, outcome);
        if i == p {
            assert(turns(h.s, p) == turns(a.s, p));
        } else {
            assert(turns(group(h, d), i) == next_phase(a, q, p, false, i, d));
        }
    }
    preserve(a, b, q, p, outcome);
}

spec fn aligned(a: State, r: Rows, d: Rows) -> bool {
    &&& transposed(a.n, r.x, a.s.x) && transposed(a.n, r.z, a.s.z)
    &&& transposed(a.n, d.x, a.d.x) && transposed(a.n, d.z, a.d.z)
}

// A nonempty signed tableau in both layouts. Initialization establishes
// this predicate and every checked gate and measurement returns it.
spec fn valid_dual(a: State, r: Rows, d: Rows) -> bool {
    sound(a) && aligned(a, r, d)
}

spec fn updated_views(a: State, b: State, r: Rows, d: Rows, s: Rows, e: Rows, q: int, p: int) -> bool {
    &&& aligned(b, s, e)
    &&& row_views::row_words(a, q, p, false, false, r.x, r.x, s.x)
    &&& row_views::row_words(a, q, p, false, true, r.z, r.z, s.z)
    &&& row_views::row_words(a, q, p, true, false, d.x, r.x, e.x)
    &&& row_views::row_words(a, q, p, true, true, d.z, r.z, e.z)
}

fn snapshot_rows(x: &[u64], z: &[u64]) -> (r: Ghost<Rows>)
    ensures r@ == rows(x@, z@),
{
    Ghost(rows(x@, z@))
}

spec fn random_branch(a: State, b: State, q: int, outcome: bool) -> bool {
    exists|p: int| chosen(a.n, q, a.s.x, a.s.z, p) && #[trigger] collapsed(a, b, q, p, outcome)
}

// Check the production branch test on both sides of an actual collapse.
// The input needs no particular mask contents or precomputed pivot. A
// caller may supply either the sampled bit or the requested forced bit.
fn check_measurement(
    n: usize, w: usize, q: usize, outcome: bool,
    sx: &mut [u64], sz: &mut [u64], sm: &mut [u64], si: &mut [u64],
    dx: &mut [u64], dz: &mut [u64], dm: &mut [u64], di: &mut [u64],
    rx: &mut [u64], rz: &mut [u64], tx: &mut [u64], tz: &mut [u64],
    xs: &mut Vec<usize>, zs: &mut Vec<usize>, mask: &mut [u64],
) -> (repeat: Option<bool>)
    requires
        q < n, w == (n + 63) / 64, old(mask).len() == w,
        ({
            let a = state(n as int, planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
                planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@));
            valid_dual(a, rows(old(rx)@, old(rz)@), rows(old(tx)@, old(tz)@))
        }),
    ensures
        final(mask).len() == old(mask).len(), ({
        let a = state(n as int, planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
            planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@));
        let b = state(n as int, planes_of(final(sx)@, final(sz)@, final(sm)@, final(si)@),
            planes_of(final(dx)@, final(dz)@, final(dm)@, final(di)@));
        &&& valid_dual(b, rows(final(rx)@, final(rz)@), rows(final(tx)@, final(tz)@))
        &&& if clear(column(a.s.x, a.n, q as int)) {
            repeat == None && b == a
        } else {
            &&& repeat == Some(outcome)
            &&& clear(column(b.s.x, b.n, q as int))
            &&& random_branch(a, b, q as int, outcome)
        }
    }),
{
    proof { layout(n, w, q, sx.len()); }
    if mz_scan::fixed_mask(sx, dx, w, q).is_some() { return None; }
    let ghost a = state(n as int, planes_of(sx@, sz@, sm@, si@), planes_of(dx@, dz@, dm@, di@));
    let ghost ox = rx@;
    let ghost oz = rz@;
    let p = production::choose_pivot(n, w, q, sx, sz, rx, rz);
    production::apply(n, w, q, p, outcome, sx, sz, sm, si, dx, dz, dm, di, rx, rz, tx, tz, xs, zs, mask);
    let ghost b = state(n as int, planes_of(sx@, sz@, sm@, si@), planes_of(dx@, dz@, dm@, di@));
    proof {
        layout(n, w, q, dx.len());
        assert(pivot(tableau(a), q as int, p as int));
    }
    let m = mz_scan::fixed_mask(sx, dx, w, q).unwrap();
    production::clear_row(mask, 0, w);
    proof { assert(mask@ =~= Seq::new(w as nat, |_: int| 0u64)); }
    Some(row_views::check_dual_repeat(Ghost(a), Ghost(b), Ghost(p as int), Ghost(ox), Ghost(oz),
        n, q, outcome, m, sm, si, sx, sz, rx, rz, mask))
}


proof fn one_plane(x: Seq<u64>)
    requires clean(x, 1),
    ensures transposed(1, x, x),
{
    assert forall|k: u32| k < 64 implies #[trigger] bit(x[0], k) == (k == 0 && bit(x[0], 0)) by {
        if k > 0 { assert(!entry(x, 1, 0, k as int)); }
    }
}

// Instantiate the complete dual path on the same witness as check_plus.
pub(super) fn check_one(mut sx: [u64; 1], mut sz: [u64; 1],
    mut dx: [u64; 1], mut dz: [u64; 1], outcome: bool)
    requires
        sound(state(1, planes_of(sx@, sz@, seq![0u64], seq![0u64]),
            planes_of(dx@, dz@, seq![0u64], seq![0u64]))),
        !clear(column(sx@, 1, 0)),
{
    let mut rx = sx;
    let mut rz = sz;
    let mut tx = dx;
    let mut tz = dz;
    let mut sm = [0u64];
    let mut si = [0u64];
    let mut dm = [0u64];
    let mut di = [0u64];
    let mut mask = [0u64];
    let mut xs = Vec::new();
    let mut zs = Vec::new();
    proof {
        one_plane(sx@);
        one_plane(sz@);
        one_plane(dx@);
        one_plane(dz@);
        assert(sm@ =~= seq![0u64]);
        assert(si@ =~= sm@ && dm@ =~= sm@ && di@ =~= sm@);
    }
    let repeat = check_measurement(1, 1, 0, outcome,
        &mut sx, &mut sz, &mut sm, &mut si, &mut dx, &mut dz, &mut dm, &mut di,
        &mut rx, &mut rz, &mut tx, &mut tz, &mut xs, &mut zs, &mut mask);
    assert(repeat == Some(outcome));
}

} // verus!
