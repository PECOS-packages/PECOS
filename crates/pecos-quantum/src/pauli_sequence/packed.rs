// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Packed matrix kernels shared with the Verus driver in verification/packed.rs.
//! Each row has ceil(width / 64) words. Only logical bits of the inputs
//! matter. Both operations return rows with unused high bits cleared.

#[cfg(verus_keep_ghost)]
use super::*;

// The transpose supplies zero padding on the right. Left padding is unconstrained.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires a.len() == b.len(), b.len() == (_width + 63) / 64,
        clear_tail(b@, _width as int),
    ensures out == dot(a@, b@, _width as int) as u32,
))]
fn packed_dot(a: &[u64], b: &[u64], _width: usize) -> u32 {
    let mut parity = 0u32;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= a.len(), a.len() == b.len(),
            parity == dot(a@, b@, 64 * i) as u32,
    ))]
    for i in 0..a.len() {
        #[cfg(verus_keep_ghost)]
        proof! { fold_word(a@, b@, i as int, parity); }
        parity ^= (a[i] & b[i]).count_ones() & 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! { trim(a@, b@, _width as int, 64 * b.len()); }
    parity
}

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures shape(r@, h as int, w as int),
        forall|i: int, j: int| 0 <= i < h && 0 <= j < 64*((w + 63) / 64) ==> !cell(r@, i, j),
))]
fn zeros(h: usize, w: usize) -> Vec<Vec<u64>> {
    let words = if w == 0 { 0 } else { (w - 1) / 64 + 1 };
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
fn put(r: &mut [Vec<u64>], i: usize, j: usize, value: bool) {
    if value {
        r[i][j / 64] |= 1u64 << (j % 64);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|u: int, v: int| 0 <= u < r.len() && 0 <= v < 64 * old(r)@[u]@.len() implies
                cell(r@, u, v) == (cell(old(r)@, u, v) || (u == i && v == j)) by {
                if u == i && v / 64 == j / 64 {
                    mark_bit(old(r)@[u]@[v / 64], (j % 64) as u64, (v % 64) as u64);
                }
            }
        }
    }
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
    // Visit each input word once. Only set bits require a write to the
    // zero-initialized transpose. The final word may include dirty padding.
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant row <= height, height == a.len(), shape(a@, height as int, width as int),
            copied(out@, a@, width as int, row as int, 0, 0),
    ))]
    for row in 0..height {
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant row < height, height == a.len(), shape(a@, height as int, width as int),
                word <= a@[row as int]@.len(),
                copied(out@, a@, width as int, row as int, word as int, 0),
        ))]
        for word in 0..a[row].len() {
            let mut mask = a[row][word];
            #[cfg(verus_keep_ghost)]
            proof! { start_word(out@, a@, width as int, row as int, word as int); }
            #[cfg_attr(verus_keep_ghost, verus_spec(
                invariant row < height, height == a.len(), shape(a@, height as int, width as int),
                    word < a@[row as int]@.len(),
                    copied(out@, a@, width as int, row as int, word + 1, mask),
                decreases mask,
            ))]
            while mask != 0 {
                #[cfg(verus_keep_ghost)]
                proof_decl! { let ghost before = out@; }
                let lane = mask.trailing_zeros();
                #[cfg(verus_keep_ghost)]
                proof! { assert(usize::MAX % 64 == 63) by (compute); }
                let col = word * 64 + lane as usize;
                if col < width {
                    put(&mut out, col, row, true);
                }
                #[cfg(verus_keep_ghost)]
                proof! { copy_bit(before, out@, a@, width as int, row as int, word as int, mask, lane); }
                mask &= mask - 1;
            }
        }
        #[cfg(verus_keep_ghost)]
        proof! { empty_mask(); }
    }
    #[cfg(verus_keep_ghost)]
    proof! { finish(out@, width as int, height as int, transposed(a@)); }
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
    // Every row of this transpose meets the padding requirement of packed_dot.
    let t = transpose(b, p);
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
