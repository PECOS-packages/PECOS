// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Check the production DenseStab CX row loop with `just verus`. The caller
//! selects one source word and maintains zero column padding. check_block
//! relates the row writes to the specified column XOR for any real lane.
#![feature(proc_macro_hygiene)]
use vstd::prelude::*;

#[path = "../src/dense_stab/cx.rs"]
mod cx;

verus! {

spec fn bit(m: u64, k: u32) -> bool {
    (m >> k) & 1 != 0
}

spec fn pos(stride: usize, word: usize, block: usize, k: u32) -> int {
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

spec fn changed(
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
        0 <= j < before.len() ==> #[trigger] after[j] == if changed(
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

// The least set bit is the only lane removed by m & (m - 1).
proof fn clear_lowest(m: u64, i: u32)
    requires
        m != 0,
        i == m.trailing_zeros(),
    ensures
        i < 64,
        bit(m, i),
        (m & ((m - 1) as u64)) < m,
        forall|k: u32| k < 64 ==> #[trigger] bit(m & ((m - 1) as u64), k) == (k != i && bit(m, k)),
{
    assert(i < 64 && (m >> i) & 1 == 1);
    assert(1u64 << i > 0) by (bit_vector)
        requires
            i < 64,
    ;
    let low = m & (((1u64 << i) - 1) as u64);
    if low != 0 {
        let k = low.trailing_zeros();
        assert(k < 64 && (low >> k) & 1 == 1);
        assert(k < i && (m >> k) & 1 == 1) by (bit_vector)
            requires
                i < 64,
                k < 64,
                (low >> k) & 1 == 1,
                low == m & (((1u64 << i) - 1) as u64),
        ;
        assert((m >> k) & 1 == 0);
    }
    assert((m & ((m - 1) as u64)) == (m ^ (1u64 << i))) by (bit_vector)
        requires
            i < 64,
            (m >> i) & 1 == 1,
            (m & (((1u64 << i) - 1) as u64)) == 0,
    ;
    assert((m & ((m - 1) as u64)) < m) by (bit_vector)
        requires
            m != 0,
    ;
    assert forall|k: u32| k < 64 implies #[trigger] bit(m & ((m - 1) as u64), k) == (k != i && bit(
        m,
        k,
    )) by {
        assert((((m ^ (1u64 << i)) >> k) & 1 != 0) == (k != i && (m >> k) & 1 != 0)) by (bit_vector)
            requires
                i < 64,
                k < 64,
                (m >> i) & 1 == 1,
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
    assert(!changed(stride, word, block, selected, left, dst));
    assert(changed(stride, word, block, selected, next, dst));
    assert forall|j: int| j != dst implies #[trigger] changed(
        stride,
        word,
        block,
        selected,
        next,
        j,
    ) == changed(stride, word, block, selected, left, j) by {
        assert forall|k: u32| k < 64 && j == #[trigger] pos(stride, word, block, k) implies bit(
            next,
            k,
        ) == bit(left, k) by {}
    }
}

// A column block covers 64 generators. For an arbitrary real lane, if the
// destination views agreed before, the updated row agrees with destination
// XOR source. Other bits in the row word, including padding, are unchanged.
fn check_block(
    rows: &mut [u64],
    n: usize,
    stride: usize,
    dst: usize,
    block: usize,
    src_col: u64,
    dst_col: u64,
    k: u32,
)
    requires
        stride == (n + 63) / 64,
        old(rows)@.len() == n * stride,
        dst < n,
        block < stride,
        forall|i: u32| i < 64 && #[trigger] bit(src_col, i) ==> block * 64 + i < n,
        k < 64,
        block * 64 + k < n,
        bit(old(rows)@[pos(stride, (dst / 64) as usize, block, k)], (dst % 64) as u32) == bit(
            dst_col,
            k,
        ),
    ensures
        bit(final(rows)@[pos(stride, (dst / 64) as usize, block, k)], (dst % 64) as u32) == bit(
            dst_col ^ src_col,
            k,
        ),
        forall|b: u32|
            b < 64 && b != dst % 64 ==> #[trigger] bit(
                final(rows)@[pos(stride, (dst / 64) as usize, block, k)],
                b,
            ) == bit(old(rows)@[pos(stride, (dst / 64) as usize, block, k)], b),
{
    let word = dst / 64;
    let shift = (dst % 64) as u32;
    let mask = 1u64 << shift;
    proof {
        assert forall|i: u32| block * 64 + i < n implies #[trigger] pos(stride, word, block, i)
            < old(rows)@.len() by {
            assert((block * 64 + i + 1) * stride <= n * stride) by (nonlinear_arith)
                requires
                    block * 64 + i < n,
            ;
            assert((block * 64 + i + 1) * stride == (block * 64 + i) * stride + stride)
                by (nonlinear_arith);
        }
    }
    unsafe {
        cx::toggle_rows(rows, stride, word, mask, block, src_col);
    }
    proof {
        let j = pos(stride, word, block, k);
        unique(stride, word, block, k);
        assert((0u64 >> k) & 1 == 0) by (bit_vector);
        assert(changed(stride, word, block, src_col, 0, j) == bit(src_col, k));
        let a = old(rows)@[j];
        let z = rows@[j];
        assert(z == if bit(src_col, k) {
            a ^ mask
        } else {
            a
        });
        assert(((z >> shift) & 1 != 0) == (((dst_col ^ src_col) >> k) & 1 != 0)) by (bit_vector)
            requires
                k < 64,
                shift < 64,
                ((a >> shift) & 1 != 0) == ((dst_col >> k) & 1 != 0),
                z == if (src_col >> k) & 1 != 0 {
                    a ^ (1u64 << shift)
                } else {
                    a
                },
        ;
        assert forall|b: u32| b < 64 && b != shift implies #[trigger] bit(z, b) == bit(a, b) by {
            assert(((z >> b) & 1) == ((a >> b) & 1)) by (bit_vector)
                requires
                    b < 64,
                    b != shift,
                    shift < 64,
                    z == a || z == (a ^ (1u64 << shift)),
            ;
        }
    }
}

} // verus!
