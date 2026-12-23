// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Packed matrix kernels shared with the Verus driver in verification/packed.rs.
//! Each row has ceil(width / 64) words. Only logical bits of the inputs
//! matter. Matrix results have zero padding.

use super::words::word_count;
#[cfg(verus_keep_ghost)]
use super::*;

// The transpose supplies zero padding on the right. Left padding is unconstrained.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires a.len() == b.len(), b.len() == (_width + 63) / 64,
        clear_tail(b@, _width as int),
    ensures out == dot(a@, b@, _width as int) as u32,
))]
fn packed_dot(a: &[u64], b: &[u64], _width: usize) -> u32 {
    // Parity distributes over XOR. Fold the words first so each dot
    // product needs only one population count.
    let mut folded = 0u64;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= a.len(), a.len() == b.len(),
            odd(folded) == dot(a@, b@, 64 * i),
    ))]
    for i in 0..a.len() {
        #[cfg(verus_keep_ghost)]
        proof! { fold_word(a@, b@, i as int, folded); }
        folded ^= a[i] & b[i];
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        trim(a@, b@, _width as int, 64 * b.len());
        let count = folded.count_ones();
        assert((count & 1) == count % 2) by (bit_vector);
    }
    folded.count_ones() & 1
}

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures shape(r@, h as int, w as int),
        forall|i: int, j: int| 0 <= i < h && 0 <= j < 64*((w + 63) / 64) ==> !cell(r@, i, j),
))]
fn zeros(h: usize, w: usize) -> Vec<Vec<u64>> {
    if w == 0 {
        return vec![Vec::<u64>::new(); h];
    }
    let words = word_count(w);
    let mut r = Vec::with_capacity(h);
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant _i <= h, words == (w + 63) / 64, shape(r@, _i as int, w as int),
            forall|u: int, v: int| 0 <= u<_i && 0 <= v < 64 * words ==> !cell(r@, u, v),
    ))]
    for _i in 0..h {
        // For short rows, store the single zero directly instead of
        // requesting a dynamically sized zero-filled allocation.
        let row = if words == 1 {
            vec![0u64]
        } else {
            vec![0u64; words]
        };
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|v: int| 0 <= v < 64 * words implies !bit(row@, v) by {
                let k = (v % 64) as u64;
                assert(0u64 & (1u64 << k) == 0u64) by (bit_vector);
            }
        }
        #[cfg(verus_keep_ghost)]
        proof_decl! { let ghost before = r@; }
        r.push(row);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|u: int, v: int| 0 <= u<=_i && 0 <= v < 64 * words implies !cell(r@, u, v) by {
                if u == _i { assert(!bit(r@[u]@, v)); } else { assert(!cell(before, u, v)); }
            }
        }
    }
    r
}

#[cfg_attr(verus_keep_ghost, verus_spec(
    requires i < old(r).len(), j / 64 < old(r)@[i as int]@.len(),
    ensures wrote(old(r)@, final(r)@, i as int, j as int, value),
))]
#[expect(
    clippy::cast_lossless,
    reason = "Verus models the bool cast but lacks a spec for u64::from(bool)"
)]
fn put(r: &mut [Vec<u64>], i: usize, j: usize, value: bool) {
    // The output starts at zero. Avoid a data-dependent branch for
    // dense products where successive parities can be unpredictable.
    r[i][j / 64] |= (value as u64) << (j % 64);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|u: int, v: int| 0 <= u < r.len() && 0 <= v < 64 * old(r)@[u]@.len() implies
            cell(r@, u, v) == (cell(old(r)@, u, v) || (u == i && v == j && value)) by {
            if u == i && v / 64 == j / 64 {
                mark_bit(old(r)@[u]@[v / 64], (j % 64) as u64, (v % 64) as u64, value);
            }
        }
    }
}

// Restrict the set-bit loop to logical columns, even with dirty padding.
#[cfg_attr(verus_keep_ghost, verus_spec(mask =>
    ensures forall|k: u32| k < 64 ==> #[trigger] set_bits::bit(mask, k)
        == (k < remaining && set_bits::bit(x, k)),
))]
fn logical_bits(x: u64, remaining: usize) -> u64 {
    if remaining >= 64 {
        return x;
    }
    #[cfg(verus_keep_ghost)]
    proof! { mask_prefix(x, remaining as u32); }
    x & ((1u64 << remaining) - 1)
}

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires shape(a@, a.len() as int, width as int),
    ensures represents(r@, width as int, a.len() as int, transposed(a@)),
))]
#[expect(
    clippy::needless_range_loop,
    reason = "Verus tracks pending bits by input row and word index"
)]
pub(super) fn transpose(a: &[Vec<u64>], width: usize) -> Vec<Vec<u64>> {
    let height = a.len();
    let mut out = zeros(width, height);
    // Each 64-row block contributes one output word per column. Processing
    // one 64-by-64 tile at a time keeps those writes close together.
    let blocks = word_count(height);
    let words = word_count(width);
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant height == a.len(), blocks == (height + 63) / 64, block <= blocks,
            words == (width + 63) / 64, shape(a@, height as int, width as int),
            copied(out@, a@, width as int, block as int, 0, 64 * block, 0),
    ))]
    for block in 0..blocks {
        let start = block * 64;
        let end = start + (height - start).min(64);
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant height == a.len(), start == block * 64, start < end <= height,
                end <= start + 64, end == height || end == start + 64,
                word <= words, words == (width + 63) / 64, shape(a@, height as int, width as int),
                copied(out@, a@, width as int, block as int, word as int, start as int, 0),
        ))]
        for word in 0..words {
            let base = word * 64;
            #[cfg_attr(verus_keep_ghost, verus_spec(
                invariant height == a.len(), start == block * 64, start <= row <= end <= height,
                    end <= start + 64, end == height || end == start + 64,
                    base == word * 64, base < width, shape(a@, height as int, width as int),
                    copied(out@, a@, width as int, block as int, word as int, row as int, 0),
            ))]
            for row in start..end {
                let mut mask = logical_bits(a[row][word], width - base);
                #[cfg(verus_keep_ghost)]
                proof! { start_word(out@, a@, width as int, row as int, word as int, mask); }
                #[cfg_attr(verus_keep_ghost, verus_spec(
                    invariant height == a.len(), row < height, block == row / 64,
                        base == word * 64, base < width,
                        forall|k: u32| k < 64 && #[trigger] set_bits::bit(mask, k) ==> base + k < width,
                        copied(out@, a@, width as int, block as int, word as int, row + 1, mask),
                    decreases mask,
                ))]
                while mask != 0 {
                    #[cfg(verus_keep_ghost)]
                    proof_decl! { let ghost before = out@; }
                    let lane = mask.trailing_zeros();
                    #[cfg(verus_keep_ghost)]
                    proof! { set_bits::clear_lowest(mask, lane); }
                    put(&mut out, base + lane as usize, row, true);
                    #[cfg(verus_keep_ghost)]
                    proof! { copy_bit(before, out@, a@, width as int, row as int, word as int, mask, lane); }
                    mask &= mask - 1;
                }
            }
            #[cfg(verus_keep_ghost)]
            proof! { empty_mask(); }
        }
        #[cfg(verus_keep_ghost)]
        proof! { empty_mask(); }
    }
    #[cfg(verus_keep_ghost)]
    proof! { empty_mask(); finish(out@, width as int, height as int, transposed(a@)); }
    out
}

// a is m by n and b is n by p. Preserve explicit column counts even at m=0.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires shape(a@, a.len() as int, n as int), shape(b@, n as int, p as int),
    ensures represents(r@, a.len() as int, p as int, product(a@, b@)),
))]
#[expect(
    clippy::needless_range_loop,
    reason = "Verus tracks the completed output prefix by row and column index"
)]
pub(super) fn multiply(a: &[Vec<u64>], n: usize, b: &[Vec<u64>], p: usize) -> Vec<Vec<u64>> {
    assert_eq!(n, b.len());
    let m = a.len();
    let mut out = zeros(m, p);
    // An empty output or an empty sum is already complete.
    if m == 0 || p == 0 || n == 0 {
        #[cfg(verus_keep_ghost)]
        proof! { finish(out@, m as int, p as int, product(a@, b@)); }
        return out;
    }
    // A canonical scalar is already its own zero-padded transpose.
    let t: &[Vec<u64>] = if n == 1 && p == 1 && b[0][0] <= 1 {
        #[cfg(verus_keep_ghost)]
        proof! { scalar_transpose(b@); }
        b
    } else {
        &transpose(b, p)
    };
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= m, m == a.len(), n == b.len(), shape(a@, m as int, n as int),
            represents(t@, p as int, n as int, transposed(b@)),
            progress(out@, m as int, p as int, product(a@, b@), i as int, 0),
    ))]
    for i in 0..m {
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant i < m, j <= p, m == a.len(), n == b.len(), shape(a@, m as int, n as int),
                represents(t@, p as int, n as int, transposed(b@)),
                progress(out@, m as int, p as int, product(a@, b@), i as int, j as int),
        ))]
        for j in 0..p {
            let parity = packed_dot(&a[i], &t[j], n);
            #[cfg(verus_keep_ghost)]
            proof_decl! { let ghost before = out@; }
            put(&mut out, i, j, parity != 0);
            #[cfg(verus_keep_ghost)]
            proof! {
                via_transpose(a@, b@, t@, p as int, i as int, j as int, n as int);
                advance(before, out@, m as int, p as int, product(a@, b@), i as int, j as int);
            }
        }
        #[cfg(verus_keep_ghost)]
        proof! { next_row(out@, m as int, p as int, product(a@, b@), i as int); }
    }
    #[cfg(verus_keep_ghost)]
    proof! { finish(out@, m as int, p as int, product(a@, b@)); }
    out
}

// Both inputs may have arbitrary high padding.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires a.len() == b.len(), a.len() == (width + 63) / 64,
    ensures r == dot(a@, b@, width as int),
))]
fn odd_overlap(a: &[u64], b: &[u64], width: usize) -> bool {
    let full = width / 64;
    // Share the fold_word proof with packed_dot, but keep its full-slice loop
    // separate. Passing an explicit word count slows down matrix multiplication.
    let mut folded = 0u64;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= full, full == width / 64,
            a.len() == b.len(), b.len() == (width + 63) / 64,
            odd(folded) == dot(a@, b@, 64 * i),
    ))]
    for i in 0..full {
        #[cfg(verus_keep_ghost)]
        proof! { fold_word(a@, b@, i as int, folded); }
        folded ^= a[i] & b[i];
    }
    let tail_bits = width % 64;
    if tail_bits != 0 {
        let tail = logical_bits(a[full] & b[full], tail_bits);
        #[cfg(verus_keep_ghost)]
        proof! {
            partial_word(a@, b@, full as int, width as int, tail, 0);
            assert(tail >> 0u32 == tail) by (bit_vector);
            parity_xor(folded, tail);
        }
        folded ^= tail;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        let x = folded.count_ones();
        assert(x & 1 == x % 2) by (bit_vector);
    }
    folded.count_ones() & 1 != 0
}

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires shape(a@, a.len() as int, width as int), shape(b@, b.len() as int, width as int),
    ensures first_odd_pair(a@, b@, width as int, r),
))]
#[expect(
    clippy::needless_range_loop,
    reason = "Verus tracks the completed prefix by row index"
)]
pub(super) fn first_odd_overlap(
    a: &[Vec<u64>],
    b: &[Vec<u64>],
    width: usize,
) -> Option<(usize, usize)> {
    if width == 0 || b.is_empty() {
        return None;
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= a.len(), shape(a@, a.len() as int, width as int),
            shape(b@, b.len() as int, width as int), no_hit(a@, b@, width as int, i as int, 0),
    ))]
    for i in 0..a.len() {
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant i < a.len(), j <= b.len(), shape(a@, a.len() as int, width as int),
                shape(b@, b.len() as int, width as int), no_hit(a@, b@, width as int, i as int, j as int),
        ))]
        for j in 0..b.len() {
            if odd_overlap(&a[i], &b[j], width) {
                return Some((i, j));
            }
        }
    }
    None
}
