// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;

/// XOR the destination mask into each row selected by one source column word.
///
/// # Safety
/// The stride is nonzero, the destination word is within a row, and all
/// set bits select complete rows. In particular, column padding must be zero.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires valid_rows(old(rows)@, stride, word, block, selected),
    ensures toggled(old(rows)@, final(rows)@, stride, word, mask, block, selected, 0)
))]
pub(super) unsafe fn toggle_rows(
    rows: &mut [u64],
    stride: usize,
    word: usize,
    mask: u64,
    block: usize,
    selected: u64,
) {
    let mut left = selected;
    #[cfg(verus_keep_ghost)]
    proof! { assert(rows@.len() == rows.len()); }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            rows@.len() <= usize::MAX,
            valid_rows(rows@, stride, word, block, left),
            toggled(old(rows)@, rows@, stride, word, mask, block, selected, left),
        decreases left
    ))]
    while left != 0 {
        let lane = left.trailing_zeros();
        #[cfg(verus_keep_ghost)]
        proof! { step(old(rows)@, rows@, stride, word, mask, block, selected, left, lane); }
        let g = block * 64 + lane as usize;
        debug_assert!(g * stride + word < rows.len());
        // SAFETY: the chosen lane is set, so it names an allocated row.
        unsafe {
            *rows.get_unchecked_mut(g * stride + word) ^= mask;
        }
        left &= left - 1;
    }
}
