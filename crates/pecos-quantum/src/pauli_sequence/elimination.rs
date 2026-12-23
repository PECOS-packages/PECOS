// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Packed GF(2) elimination shared by the normal crate and the standalone
//! Verus driver in `verification/elimination.rs`. Rust builds omit the contracts and proofs.

#[cfg(verus_keep_ghost)]
use super::*;

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires i < a.len(), j / 64 < a@[i as int]@.len()
    ensures r == bit(a@, i as int, j as int)
))]
pub(super) fn has_bit(a: &[Vec<u64>], i: usize, j: usize) -> bool {
    (a[i][j / 64] & (1u64 << (j % 64))) != 0
}

// XOR distinct rows in place. Zero padding stays zero under XOR.
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires shape(old(a)@, _width as int), i < old(a).len(), j < old(a).len(), i != j
    ensures
        shape(final(a)@, _width as int), final(a).len() == old(a).len(),
        equivalent(old(a)@, final(a)@, _width as int),
        forall|k: int, c: int| 0 <= k < old(a).len() && 0 <= c < _width ==>
            bit(final(a)@, k, c) == (bit(old(a)@, k, c) != (k == i && bit(old(a)@, j as int, c)))
))]
pub(super) fn xor_row(a: &mut [Vec<u64>], i: usize, j: usize, _width: usize) {
    let mut k = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i < a.len(), j < a.len(), i != j, a.len() == old(a).len(),
            k <= a[i as int]@.len(), shape(a@, _width as int),
            forall|r: int| 0 <= r < a.len() && r != i ==> a[r] == old(a)[r],
            forall|c: int| 0 <= c < a[i as int]@.len() ==> #[trigger] a[i as int]@[c] ==
              (if c < k { old(a)[i as int]@[c] ^ a[j as int]@[c] } else { old(a)[i as int]@[c] }),
        decreases a[i as int]@.len() - k
    ))]
    while k < a[i].len() {
        let word = a[j][k];
        a[i][k] ^= word;
        k += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! { xor_preserves(old(a)@, a@, i as int, j as int, _width as int); }
}

// Gauss-Jordan elimination. Each successful pivot finishes one column
// without disturbing earlier pivots or introducing leading bits below them.
#[cfg_attr(verus_keep_ghost, verus_spec(p =>
    requires shape(old(a)@, w as int)
    ensures stage(old(a)@, final(a)@, w as int, p@, w as int)
))]
pub(super) fn reduce(a: &mut [Vec<u64>], w: usize) -> Vec<usize> {
    let mut pivots = Vec::new();
    let mut c = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant c <= w, stage(old(a)@, a@, w as int, pivots@, c as int)
        decreases w - c
    ))]
    while c < w && pivots.len() < a.len() {
        let pivot = pivots.len();
        let mut found = pivot;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                c < w, shape(a@, w as int),
                pivot <= found <= a.len(),
                forall|r: int| pivot <= r < found ==> !bit(a@, r, c as int),
            decreases a.len() - found
        ))]
        while found < a.len() && !has_bit(a, found, c) {
            found += 1;
        }
        if found < a.len() {
            #[cfg(verus_keep_ghost)]
            proof_decl! { let ghost before = a@; }
            a.swap(pivot, found);
            #[cfg(verus_keep_ghost)]
            proof! { swapped(before, a@, pivot as int, found as int, w as int); }
            let mut i = 0;
            #[cfg_attr(verus_keep_ghost, verus_spec(
                invariant
                    stage(old(a)@, a@, w as int, pivots@, c as int),
                    pivot == pivots.len() < a.len(), c < w, i <= a.len(),
                    bit(a@, pivot as int, c as int),
                    forall|r: int| 0 <= r < i && r != pivot ==> !bit(a@, r, c as int),
                decreases a.len() - i
            ))]
            while i < a.len() {
                if i != pivot && has_bit(a, i, c) {
                    xor_row(a, i, pivot, w);
                }
                i += 1;
            }
            pivots.push(c);
        }
        c += 1;
    }
    pivots
}

#[cfg_attr(verus_keep_ghost, verus_spec(
    requires j / 64 < old(row).len()
    ensures final(row).len() == old(row).len(),
        forall|c: int| 0 <= c < old(row).len() * 64 ==>
            test_bit(final(row)@, c) ==
            (c == j || test_bit(old(row)@, c))
))]
fn mark(row: &mut [u64], j: usize) {
    row[j / 64] |= 1u64 << (j % 64);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|c: int| 0 <= c < row.len() * 64 implies
            test_bit(row@, c) ==
            (c == j || test_bit(old(row)@, c)) by {
            set_bit(old(row)@[c / 64], (j % 64) as u64, (c % 64) as u64);
        }
    }
}

// Overflow-safe ceil(width / 64). Verus lacks a contract for div_ceil.
#[cfg_attr(verus_keep_ghost, verus_spec(words => ensures words == (width + 63) / 64))]
fn word_count(width: usize) -> usize {
    if width == 0 { 0 } else { (width - 1) / 64 + 1 }
}

#[cfg_attr(verus_keep_ghost, verus_spec(v =>
    requires start + n <= usize::MAX, start + n <= packed.len() * 64
    ensures v.len() == n,
        forall|j: int| 0 <= j < n ==> v@[j] == (if test_bit(packed@, start + j) { 1u8 } else { 0u8 })
))]
fn dense_range(packed: &[u64], start: usize, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    let mut j = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            start + n <= usize::MAX, start + n <= packed.len() * 64, v.len() == j <= n,
            forall|k: int| 0 <= k < j ==>
                v@[k] == (if test_bit(packed@, start + k) { 1u8 } else { 0u8 })
        decreases n - j
    ))]
    while j < n {
        let bit = start + j;
        #[expect(
            clippy::cast_lossless,
            reason = "Verus models bool casts but not u8::from(bool)"
        )]
        v.push((packed[bit / 64] & (1u64 << (bit % 64)) != 0) as u8);
        j += 1;
    }
    v
}

// Form [A^T | I] directly, preserving the width of an empty matrix.
#[cfg_attr(verus_keep_ghost, verus_spec(t =>
    requires shape(a@, n as int), a.len() + n <= usize::MAX
    ensures augmented(a@, n as int, t@, n as int)
))]
fn augment(a: &[Vec<u64>], n: usize) -> Vec<Vec<u64>> {
    let m = a.len();
    let width = m + n;
    let words = word_count(width);
    let mut t = Vec::with_capacity(n);
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= n, m == a.len(), shape(a@, n as int), m + n <= usize::MAX,
            words == (m + n + 63) / 64, augmented(a@, n as int, t@, i as int)
        decreases n - i
    ))]
    while i < n {
        let mut row = vec![0u64; words];
        #[cfg(verus_keep_ghost)]
        proof! { zero_bits(row@); }
        let mut j = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant j <= m, m == a.len(), shape(a@, n as int), i < n,
                row.len() == (m + n + 63) / 64,
                forall|c: int| 0 <= c < m + n ==> #[trigger] test_bit(row@, c)
                    == (c < j && bit(a@, c, i as int))
            decreases m - j
        ))]
        while j < m {
            if has_bit(a, j, i) {
                mark(&mut row, j);
            }
            j += 1;
        }
        mark(&mut row, m + i);
        #[cfg(verus_keep_ghost)]
        proof_decl! { let ghost prior = t@; }
        t.push(row);
        #[cfg(verus_keep_ghost)]
        proof! { extend_augmented(a@, n as int, prior, t@, i as int); }
        i += 1;
    }
    t
}

// Only pivots in the right block contribute kernel vectors.
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires m + n <= usize::MAX, shape(b@, m + n), reduced(b@, p@, m + n)
    ensures extracted(b@, p@, m as int, n as int, p.len() - out.len(), out@)
))]
fn extract(b: &[Vec<u64>], p: &[usize], m: usize, n: usize) -> Vec<Vec<u8>> {
    let mut start = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant start <= p.len(), forall|i: int| 0 <= i < start ==> p@[i] < m
        decreases p.len() - start
    ))]
    while start < p.len() && p[start] < m {
        start += 1;
    }
    let mut out = Vec::with_capacity(p.len() - start);
    let mut i = start;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            m + n <= usize::MAX, shape(b@, m + n), reduced(b@, p@, m + n),
            start <= i <= p.len(), out.len() == i - start,
            forall|k: int| 0 <= k < p.len() ==> (p@[k] < m) == (k < start),
            forall|r: int| 0 <= r < out.len() ==> #[trigger] out@[r]@.len() == n,
            forall|r: int, j: int| 0 <= r < out.len() && 0 <= j < n ==>
                out@[r]@[j] == (if bit(b@, start + r, m + j) { 1u8 } else { 0u8 }),
        decreases p.len() - i
    ))]
    while i < p.len() {
        out.push(dense_range(&b[i], m, n));
        i += 1;
    }
    out
}

#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires shape(a@, n as int), a.len() + n <= usize::MAX
    ensures exists|h: Seq<int>| basis(a@, n as int, out@, h)
))]
pub(super) fn kernel(a: &[Vec<u64>], n: usize) -> Vec<Vec<u8>> {
    let mut t = augment(a, n);
    #[cfg(verus_keep_ghost)]
    proof_decl! { let ghost original = t@; }
    let pivots = reduce(&mut t, a.len() + n);
    let out = extract(&t, &pivots, a.len(), n);
    #[cfg(verus_keep_ghost)]
    proof! { kernel_correct(a@, n as int, original, t@, pivots@, out@); }
    out
}
