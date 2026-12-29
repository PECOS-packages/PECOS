// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Check the dual-layout CX update on the X and Z planes of either generator set.
use super::dense_views::transposed;
use super::set_bits::clear_lowest;
use super::{bit, changed, column_action, conjugated, spans, updated, valid, xor_bit};
use vstd::prelude::*;

#[path = "../src/dense_stab/cx.rs"]
mod cx;

verus! {

pub(crate) open spec fn pos(stride: usize, word: usize, block: usize, k: u32) -> int {
    (block * 64 + k) * stride + word
}

spec fn valid_rows(
    rows: Seq<u64>,
    stride: usize,
    word: usize,
    block: usize,
    selected: u64,
) -> bool {
    &&& word < stride
    &&& forall|k: u32|
        k < 64 && #[trigger] bit(selected, k) ==> pos(stride, word, block, k) < rows.len()
}

spec fn lane_changed(
    stride: usize,
    word: usize,
    block: usize,
    selected: u64,
    left: u64,
    j: int,
) -> bool {
    exists|k: u32|
        k < 64 && j == #[trigger] pos(stride, word, block, k) && bit(selected, k) != bit(left, k)
}

// Each changed lane toggles exactly one destination word. This also
// specifies every other word in the allocation, including row padding.
spec fn toggled(
    before: Seq<u64>,
    after: Seq<u64>,
    stride: usize,
    word: usize,
    mask: u64,
    block: usize,
    selected: u64,
    left: u64,
) -> bool {
    &&& after.len() == before.len()
    &&& forall|k: u32| k < 64 && #[trigger] bit(left, k) ==> bit(selected, k)
    &&& forall|j: int|
        0 <= j < before.len() ==> #[trigger] after[j] == if lane_changed(
            stride,
            word,
            block,
            selected,
            left,
            j,
        ) {
            before[j] ^ mask
        } else {
            before[j]
        }
}

// Nonzero stride separates the destination words of distinct rows.
proof fn unique(stride: usize, word: usize, block: usize, i: u32)
    requires
        stride > 0,
    ensures
        forall|k: u32| #[trigger]
            pos(stride, word, block, k) == pos(stride, word, block, i) ==> k == i,
{
    assert forall|k: u32| #[trigger]
        pos(stride, word, block, k) == pos(stride, word, block, i) implies k == i by {
        assert(k == i) by (nonlinear_arith)
            requires
                stride > 0,
                (block * 64 + k) * stride == (block * 64 + i) * stride,
        ;
    }
}

// The loop invariant describes the XOR for the lanes already consumed.
// Removing one lane changes the predicate at its destination alone.
proof fn step(
    before: Seq<u64>,
    rows: Seq<u64>,
    stride: usize,
    word: usize,
    mask: u64,
    block: usize,
    selected: u64,
    left: u64,
    i: u32,
)
    requires
        valid_rows(rows, stride, word, block, left),
        toggled(before, rows, stride, word, mask, block, selected, left),
        left != 0,
        i == left.trailing_zeros(),
    ensures
        (left & ((left - 1) as u64)) < left,
        0 <= pos(stride, word, block, i) < rows.len(),
        block * 64 + i <= pos(stride, word, block, i),
        valid_rows(rows, stride, word, block, left & ((left - 1) as u64)),
        toggled(
            before,
            rows.update(pos(stride, word, block, i), rows[pos(stride, word, block, i)] ^ mask),
            stride,
            word,
            mask,
            block,
            selected,
            left & ((left - 1) as u64),
        ),
{
    clear_lowest(left, i);
    let next = left & ((left - 1) as u64);
    let dst = pos(stride, word, block, i);
    assert(block * 64 + i <= (block * 64 + i) * stride) by (nonlinear_arith)
        requires
            stride > 0,
    ;
    unique(stride, word, block, i);
    assert(bit(selected, i));
    assert(!lane_changed(stride, word, block, selected, left, dst));
    assert(lane_changed(stride, word, block, selected, next, dst));
    assert forall|j: int| j != dst implies #[trigger] lane_changed(
        stride,
        word,
        block,
        selected,
        next,
        j,
    ) == lane_changed(stride, word, block, selected, left, j) by {
        assert forall|k: u32| k < 64 && j == #[trigger] pos(stride, word, block, k) implies bit(
            next,
            k,
        ) == bit(left, k) by {}
    }
}

spec fn ready(rows: Seq<u64>, cols: Seq<u64>, w: usize, src: usize, dst: usize) -> bool {
    &&& valid(cols, w, src, dst)
    &&& dst / 64 < w
    &&& forall|i: usize|
        i < w ==> #[trigger] valid_rows(rows, w, (dst / 64) as usize, i, cols[src * w + i])
}

// Each source block selects up to 64 row destinations. All other
// row words, including those in blocks yet to be processed, are unchanged.
spec fn progress(
    before: Seq<u64>,
    after: Seq<u64>,
    cols: Seq<u64>,
    w: usize,
    src: usize,
    dst: usize,
    done: int,
) -> bool {
    &&& before.len() == after.len()
    &&& forall|i: usize, k: u32, j: usize|
        i < w && k < 64 && j < w && pos(w, j, i, k) < before.len() ==> #[trigger] after[pos(
            w,
            j,
            i,
            k,
        )] == if i < done && j == dst / 64 && bit(cols[src * w + i], k) {
            before[pos(w, j, i, k)] ^ (1u64 << (dst % 64))
        } else {
            before[pos(w, j, i, k)]
        }
}

proof fn same_slot(g: int, h: int, w: usize, a: usize, b: usize)
    requires
        a < w,
        b < w,
        g * w + a == h * w + b,
    ensures
        g == h,
        a == b,
{
    assert(g == h) by (nonlinear_arith)
        requires
            a < w,
            b < w,
            g * w + a == h * w + b,
    ;
}

proof fn advance(
    before: Seq<u64>,
    rows: Seq<u64>,
    cols: Seq<u64>,
    w: usize,
    src: usize,
    dst: usize,
    b: usize,
)
    requires
        ready(before, cols, w, src, dst),
        b < w,
        progress(before, rows, cols, w, src, dst, b as int),
    ensures
        valid_rows(rows, w, (dst / 64) as usize, b, cols[src * w + b]),
        forall|a: Seq<u64>| #[trigger]
            toggled(rows, a, w, (dst / 64) as usize, 1u64 << (dst % 64), b, cols[src * w + b], 0)
                ==> progress(before, a, cols, w, src, dst, b + 1),
{
    let word = (dst / 64) as usize;
    let mask = 1u64 << (dst % 64);
    let selected = cols[src * w + b];
    assert(valid_rows(before, w, word, b, selected));
    assert forall|a: Seq<u64>| #[trigger]
        toggled(rows, a, w, word, mask, b, selected, 0) implies progress(
        before,
        a,
        cols,
        w,
        src,
        dst,
        b + 1,
    ) by {
        assert forall|i: usize, k: u32, j: usize|
            i < w && k < 64 && j < w && pos(w, j, i, k) < before.len() implies #[trigger] a[pos(
            w,
            j,
            i,
            k,
        )] == if i < b + 1 && j == word && bit(cols[src * w + i], k) {
            before[pos(w, j, i, k)] ^ mask
        } else {
            before[pos(w, j, i, k)]
        } by {
            let idx = pos(w, j, i, k);
            assert forall|l: u32| l < 64 && idx == #[trigger] pos(w, word, b, l) implies i == b && k
                == l && j == word by {
                same_slot(i * 64 + k, b * 64 + l, w, j, word);
            }
            assert((0u64 >> k) & 1 == 0) by (bit_vector);
            assert(lane_changed(w, word, b, selected, 0, idx) == (i == b && j == word && bit(
                selected,
                k,
            )));
        }
    }
}

// A padded column may subsequently be used as the source of another CX.
pub(crate) open spec fn padded(c: Seq<u64>, n: usize, w: usize, q: usize) -> bool {
    forall|i: usize, k: u32| i < w && k < 64 && #[trigger] bit(c[q * w + i], k) ==> i * 64 + k < n
}

// A live generator and an in-row word determine an allocated slot.
proof fn slot(w: usize, block: usize, k: u32, n: usize, word: usize)
    requires
        block * 64 + k < n,
        word < w,
    ensures
        pos(w, word, block, k) < n * w,
{
    assert((block * 64 + k + 1) * w <= n * w) by (nonlinear_arith)
        requires
            block * 64 + k < n,
    ;
    assert((block * 64 + k + 1) * w == (block * 64 + k) * w + w) by (nonlinear_arith);
}

proof fn allocated(rows: Seq<u64>, cols: Seq<u64>, n: usize, w: usize, src: usize, dst: usize)
    requires
        src < n,
        dst < n,
        src != dst,
        w == (n + 63) / 64,
        rows.len() == n * w,
        cols.len() == n * w,
        padded(cols, n, w, src),
    ensures
        ready(rows, cols, w, src, dst),
{
    spans(cols, n, w, src, dst);
    let word = (dst / 64) as usize;
    assert forall|i: usize| i < w implies #[trigger] valid_rows(
        rows,
        w,
        word,
        i,
        cols[src * w + i],
    ) by {
        assert forall|k: u32| k < 64 && #[trigger] bit(cols[src * w + i], k) implies pos(
            w,
            word,
            i,
            k,
        ) < rows.len() by {
            slot(w, i, k, n, word);
        }
    }
}

proof fn preserve_padding(
    before: Seq<u64>,
    after: Seq<u64>,
    n: usize,
    w: usize,
    src: usize,
    dst: usize,
)
    requires
        valid(before, w, src, dst),
        changed(before, after, w, src, dst),
        padded(before, n, w, src),
        padded(before, n, w, dst),
    ensures
        padded(after, n, w, src),
        padded(after, n, w, dst),
{
    assert forall|i: usize, k: u32|
        i < w && k < 64 && #[trigger] bit(after[dst * w + i], k) implies i * 64 + k < n by {
        xor_bit(before[dst * w + i], before[src * w + i], k);
    }
}

// The two packed views agree at every live generator in a column.
pub(crate) open spec fn agrees(rows: Seq<u64>, cols: Seq<u64>, n: usize, w: usize, q: usize) -> bool {
    forall|i: usize, k: u32|
        i < w && k < 64 && i * 64 + k < n ==> bit(
            rows[pos(w, (q / 64) as usize, i, k)],
            (q % 64) as u32,
        ) == #[trigger] bit(cols[q * w + i], k)
}

// XOR with a one-bit mask toggles only the addressed qubit.
proof fn masked_bit(a: u64, shift: u32, b: u32)
    requires
        shift < 64,
        b < 64,
    ensures
        bit(a ^ (1u64 << shift), b) == (bit(a, b) != (shift == b)),
{
    assert(((((a ^ (1u64 << shift)) >> b) & 1) != 0) == ((((a >> b) & 1) != 0) != (b == shift)))
        by (bit_vector)
        requires
            b < 64,
            shift < 64,
    ;
}

// Even in the same packed word as dst, an unrelated qubit keeps its bit.
proof fn other_column(
    before: Seq<u64>,
    after: Seq<u64>,
    c: Seq<u64>,
    d: Seq<u64>,
    n: usize,
    w: usize,
    src: usize,
    dst: usize,
    q: usize,
)
    requires
        q < n,
        dst < n,
        src < n,
        q != dst,
        w == (n + 63) / 64,
        before.len() == n * w,
        c.len() == n * w,
        changed(c, d, w, src, dst),
        progress(before, after, c, w, src, dst, w as int),
    ensures
        agrees(before, c, n, w, q) ==> agrees(after, d, n, w, q),
        padded(c, n, w, q) ==> padded(d, n, w, q),
{
    assert(q * w + w <= n * w) by (nonlinear_arith)
        requires
            q < n,
    ;
    assert(q * w + w <= dst * w || dst * w + w <= q * w) by (nonlinear_arith)
        requires
            q != dst,
    ;
    let word = (q / 64) as usize;
    let shift = (q % 64) as u32;
    if agrees(before, c, n, w, q) {
        assert forall|i: usize, k: u32| i < w && k < 64 && i * 64 + k < n implies bit(
            after[pos(w, word, i, k)],
            shift,
        ) == #[trigger] bit(d[q * w + i], k) by {
            slot(w, i, k, n, word);
            let j = pos(w, word, i, k);
            if word == dst / 64 {
                masked_bit(before[j], (dst % 64) as u32, shift);
            }
        }
    }
}

// The full row update and the exact column XOR must use the same operands.
spec fn applied(
    r: Seq<u64>,
    rows: Seq<u64>,
    c: Seq<u64>,
    cols: Seq<u64>,
    w: usize,
    src: usize,
    dst: usize,
) -> bool {
    &&& changed(c, cols, w, src, dst)
    &&& progress(r, rows, c, w, src, dst, w as int)
}

pub(crate) open spec fn consistent(rows: Seq<u64>, cols: Seq<u64>, n: usize, w: usize) -> bool {
    &&& rows.len() == n * w
    &&& cols.len() == n * w
    &&& forall|q: usize| q < n ==> #[trigger] agrees(rows, cols, n, w, q)
    &&& forall|q: usize| q < n ==> #[trigger] padded(cols, n, w, q)
}

// Show that a subsequent gate can read any column, including the one
// just written. The destination uses XOR and all other columns retain
// their bits even when they share a packed row word with the destination.
proof fn finish(
    r: Seq<u64>,
    rows: Seq<u64>,
    c: Seq<u64>,
    cols: Seq<u64>,
    n: usize,
    w: usize,
    src: usize,
    dst: usize,
)
    requires
        src < n,
        dst < n,
        src != dst,
        w == (n + 63) / 64,
        consistent(r, c, n, w),
        applied(r, rows, c, cols, w, src, dst),
    ensures
        consistent(rows, cols, n, w),
{
    spans(c, n, w, src, dst);
    assert(agrees(r, c, n, w, dst));
    preserve_padding(c, cols, n, w, src, dst);
    let word = (dst / 64) as usize;
    let shift = (dst % 64) as u32;
    assert forall|i: usize, k: u32| i < w && k < 64 && i * 64 + k < n implies bit(
        rows[pos(w, word, i, k)],
        shift,
    ) == #[trigger] bit(cols[dst * w + i], k) by {
        slot(w, i, k, n, word);
        let j = pos(w, word, i, k);
        masked_bit(r[j], shift, shift);
        xor_bit(c[dst * w + i], c[src * w + i], k);
    }
    assert(agrees(rows, cols, n, w, dst));
    assert forall|q: usize|
        #![trigger agrees(rows,cols,n,w,q)]
        #![trigger padded(cols,n,w,q)]
        q < n implies agrees(rows, cols, n, w, q) && padded(cols, n, w, q) by {
        if q != dst {
            other_column(r, rows, c, cols, n, w, src, dst, q);
        }
    }
}

// The live columns already agree by finish. CX only toggles a live
// destination bit, so zero row padding survives even in its last word.
proof fn preserve_transpose(
    before: Seq<u64>,
    after: Seq<u64>,
    c: Seq<u64>,
    d: Seq<u64>,
    n: usize,
    w: usize,
    src: usize,
    dst: usize,
)
    requires
        src < n,
        dst < n,
        w == (n + 63) / 64,
        transposed(n as int, before, c),
        applied(before, after, c, d, w, src, dst),
        consistent(after, d, n, w),
    ensures
        transposed(n as int, after, d),
{
    assert forall|g: int, j: int, k: u32|
        0 <= g < n && 0 <= j < w && k < 64 implies
            #[trigger] bit(after[g * w + j], k) == (64 * j + k < n &&
                bit(d[(64 * j + k) * w + g / 64], (g % 64) as u32)) by {
        let block = (g / 64) as usize;
        let lane = (g % 64) as u32;
        let q = 64 * j + k;
        slot(w, block, lane, n, j as usize);
        assert(pos(w, j as usize, block, lane) == g * w + j);
        if q < n {
            assert(agrees(after, d, n, w, q as usize));
            assert(q / 64 == j && q % 64 == k);
            assert(bit(after[pos(w, j as usize, block, lane)], k) == bit(d[q * w + block], lane));
        } else {
            assert(!bit(before[g * w + j], k));
            if j == dst / 64 {
                masked_bit(before[g * w + j], (dst % 64) as u32, k);
            }
            assert(!bit(after[pos(w, j as usize, block, lane)], k));
        }
    }
}

// Check the production two-plane kernel. A plane can be used for either
// stabilizers or destabilizers, with no assumptions about their labels.
fn check_cx(
    rx: &mut [u64],
    rz: &mut [u64],
    x: &mut [u64],
    z: &mut [u64],
    n: usize,
    w: usize,
    c: usize,
    t: usize,
)
    requires
        c < n,
        t < n,
        c != t,
        w == (n + 63) / 64,
        consistent(old(rx)@, old(x)@, n, w),
        consistent(old(rz)@, old(z)@, n, w),
    ensures
        applied(old(rx)@, final(rx)@, old(x)@, final(x)@, w, c, t),
        applied(old(rz)@, final(rz)@, old(z)@, final(z)@, w, t, c),
        conjugated(old(x)@, old(z)@, final(x)@, final(z)@, w, c, t),
        consistent(final(rx)@, final(x)@, n, w),
        consistent(final(rz)@, final(z)@, n, w),
        transposed(n as int, old(rx)@, old(x)@) ==> transposed(n as int, final(rx)@, final(x)@),
        transposed(n as int, old(rz)@, old(z)@) ==> transposed(n as int, final(rz)@, final(z)@),
{
    proof {
        allocated(old(rx)@, old(x)@, n, w, c, t);
        allocated(old(rz)@, old(z)@, n, w, t, c);
    }
    unsafe {
        cx::apply(rx, rz, x, z, w, w, c, t);
    }
    proof {
        column_action(old(x)@, old(z)@, x@, z@, w, c, t);
        finish(old(rx)@, rx@, old(x)@, x@, n, w, c, t);
        finish(old(rz)@, rz@, old(z)@, z@, n, w, t, c);
        if transposed(n as int, old(rx)@, old(x)@) {
            preserve_transpose(old(rx)@, rx@, old(x)@, x@, n, w, c, t);
        }
        if transposed(n as int, old(rz)@, old(z)@) {
            preserve_transpose(old(rz)@, rz@, old(z)@, z@, n, w, t, c);
        }
    }
}

// Project the per-plane postconditions used by the signed tableau proof.
pub(crate) fn apply(
    rx: &mut [u64], rz: &mut [u64], x: &mut [u64], z: &mut [u64],
    n: usize, w: usize, c: usize, t: usize,
)
    requires
        c < n, t < n, c != t, w == (n + 63) / 64,
        consistent(old(rx)@, old(x)@, n, w), consistent(old(rz)@, old(z)@, n, w),
        transposed(n as int, old(rx)@, old(x)@), transposed(n as int, old(rz)@, old(z)@),
    ensures
        changed(old(x)@, final(x)@, w, c, t), changed(old(z)@, final(z)@, w, t, c),
        transposed(n as int, final(rx)@, final(x)@), transposed(n as int, final(rz)@, final(z)@),
{
    check_cx(rx, rz, x, z, n, w, c, t);
}

} // verus!
