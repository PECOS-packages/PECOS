// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

#[cfg(verus_keep_ghost)]
use super::*;

/// XOR disjoint rows. Four adjacent words form a 256-bit block. Keep
/// the lane operations visible to both the vectorizer and the verifier.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires old(dst).len() == src.len(),
    ensures xor_prefix(old(dst)@, final(dst)@, src@, src.len() as int)
))]
pub(super) fn row(dst: &mut [u64], src: &[u64]) {
    assert_eq!(dst.len(), src.len());
    // Avoid a block loop for the most common small tableaux.
    if src.len() == 1 {
        dst[0] ^= src[0];
        return;
    }
    if src.len() == 2 {
        dst[0] ^= src[0];
        dst[1] ^= src[1];
        return;
    }
    let mut i = 0;
    let end = src.len() / 4 * 4;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= end, i % 4 == 0, end == src.len() / 4 * 4, xor_prefix(old(dst)@, dst@, src@, i as int),
        decreases src.len() - i
    ))]
    while i < end {
        // One bounds check lets LLVM combine all four lane accesses.
        assert!(i + 3 < src.len());
        dst[i] ^= src[i];
        dst[i + 1] ^= src[i + 1];
        dst[i + 2] ^= src[i + 2];
        dst[i + 3] ^= src[i + 3];
        i += 4;
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= src.len(), xor_prefix(old(dst)@, dst@, src@, i as int),
        decreases src.len() - i
    ))]
    while i < src.len() {
        dst[i] ^= src[i];
        i += 1;
    }
}
