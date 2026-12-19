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
unsafe fn toggle_rows(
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

/// XOR one column into another. Keep the short cases unrolled and let
/// the compiler vectorize the general loop on targets such as AVX2.
///
/// # Safety
/// Both columns must be complete, nonempty and disjoint.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires valid(old(data)@, words_per_col, col_a, col_b),
    ensures changed(old(data)@, final(data)@, words_per_col, col_a, col_b)
))]
pub(super) unsafe fn xor_column(
    data: &mut [u64],
    words_per_col: usize,
    col_a: usize,
    col_b: usize,
    specialize: bool,
) {
    #[cfg(verus_keep_ghost)]
    proof! { assert(data@.len() == data.len()); }
    let base_a = col_a * words_per_col;
    let base_b = col_b * words_per_col;
    debug_assert!(base_a + words_per_col <= data.len());
    debug_assert!(base_b + words_per_col <= data.len());

    // SAFETY: CX validates both qubits before calling this helper. Each column
    // has words_per_col words, and all loads and stores stay within that width.
    unsafe {
        match words_per_col {
            1 => {
                let a = *data.get_unchecked(base_a);
                *data.get_unchecked_mut(base_b) ^= a;
            }
            2 => {
                let a0 = *data.get_unchecked(base_a);
                let a1 = *data.get_unchecked(base_a + 1);
                *data.get_unchecked_mut(base_b) ^= a0;
                *data.get_unchecked_mut(base_b + 1) ^= a1;
            }
            3 => {
                let a0 = *data.get_unchecked(base_a);
                let a1 = *data.get_unchecked(base_a + 1);
                let a2 = *data.get_unchecked(base_a + 2);
                *data.get_unchecked_mut(base_b) ^= a0;
                *data.get_unchecked_mut(base_b + 1) ^= a1;
                *data.get_unchecked_mut(base_b + 2) ^= a2;
            }
            4 => {
                let a0 = *data.get_unchecked(base_a);
                let a1 = *data.get_unchecked(base_a + 1);
                let a2 = *data.get_unchecked(base_a + 2);
                let a3 = *data.get_unchecked(base_a + 3);
                *data.get_unchecked_mut(base_b) ^= a0;
                *data.get_unchecked_mut(base_b + 1) ^= a1;
                *data.get_unchecked_mut(base_b + 2) ^= a2;
                *data.get_unchecked_mut(base_b + 3) ^= a3;
            }
            // AVX2 benefits from constant trip counts below 16 words.
            // The proof checks both choices of specialize on every host.
            5 if specialize => xor_words(data, 5, col_a, col_b),
            6 if specialize => xor_words(data, 6, col_a, col_b),
            7 if specialize => xor_words(data, 7, col_a, col_b),
            8 if specialize => xor_words(data, 8, col_a, col_b),
            9 if specialize => xor_words(data, 9, col_a, col_b),
            10 if specialize => xor_words(data, 10, col_a, col_b),
            11 if specialize => xor_words(data, 11, col_a, col_b),
            12 if specialize => xor_words(data, 12, col_a, col_b),
            13 if specialize => xor_words(data, 13, col_a, col_b),
            14 if specialize => xor_words(data, 14, col_a, col_b),
            15 if specialize => xor_words(data, 15, col_a, col_b),
            _ => xor_words(data, words_per_col, col_a, col_b),
        }
    }
}

// SAFETY: the caller guarantees complete, disjoint columns.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires valid(old(data)@, width, src, dst),
    ensures changed(old(data)@, final(data)@, width, src, dst)
))]
unsafe fn xor_words(data: &mut [u64], width: usize, src: usize, dst: usize) {
    #[cfg(verus_keep_ghost)]
    proof! { assert(data@.len() == data.len()); }
    let a = src * width;
    let b = dst * width;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= width, data@.len() <= usize::MAX,
            a + width <= data@.len(), b + width <= data@.len(),
            a + width <= b || b + width <= a,
            updated(old(data)@, data@, a as int, b as int, i as int)
    ))]
    for i in 0..width {
        // SAFETY: the caller supplies two complete columns and i is within each.
        unsafe {
            let x = *data.get_unchecked(a + i);
            *data.get_unchecked_mut(b + i) ^= x;
        }
    }
}

/// Apply CX to one generator set. The X and Z updates use opposite directions.
///
/// # Safety
/// Both views of each plane are allocated for the same square tableau.
/// The qubits must be distinct and in range, and column padding must be zero.
#[allow(clippy::too_many_arguments)] // Four planes, two strides and two operands.
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        words_per_row == words_per_col,
        ready(old(row_x)@, old(col_x)@, words_per_row, control, target),
        ready(old(row_z)@, old(col_z)@, words_per_row, target, control),
    ensures
        applied(old(row_x)@, final(row_x)@, old(col_x)@, final(col_x)@, words_per_row, control, target),
        applied(old(row_z)@, final(row_z)@, old(col_z)@, final(col_z)@, words_per_row, target, control)
))]
#[inline(always)]
pub(super) unsafe fn apply(
    row_x: &mut [u64],
    row_z: &mut [u64],
    col_x: &mut [u64],
    col_z: &mut [u64],
    words_per_row: usize,
    words_per_col: usize,
    control: usize,
    target: usize,
) {
    #[cfg(verus_keep_ghost)]
    proof! { assert(col_x@.len() == col_x.len()); assert(col_z@.len() == col_z.len()); }
    let specialize = cfg!(target_feature = "avx2");
    let target_word = target / 64;
    let target_bit = target % 64;
    let target_mask = 1u64 << target_bit;
    let control_word = control / 64;
    let control_bit = control % 64;
    let control_mask = 1u64 << control_bit;

    // For each generator with X on control, toggle X on target
    let col_base = control * words_per_col;
    debug_assert!(col_base + words_per_col <= col_x.len());
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            w <= words_per_col, words_per_col == words_per_row,
            col_base == control * words_per_col, col_x@.len() <= usize::MAX,
            target_word == target / 64, target_mask == 1u64 << (target % 64),
            col_x@ == old(col_x)@, ready(old(row_x)@, col_x@, words_per_col, control, target),
            progress(old(row_x)@, row_x@, col_x@, words_per_col, control, target, w as int)
    ))]
    for w in 0..words_per_col {
        #[cfg(verus_keep_ghost)]
        proof! { advance(old(row_x)@, row_x@, col_x@, words_per_col, control, target, w); }
        // SAFETY: the source column is complete and its padding is zero.
        // Each set bit selects a row containing the destination word.
        unsafe {
            let selected = *col_x.get_unchecked(col_base + w);
            toggle_rows(row_x, words_per_row, target_word, target_mask, w, selected);
        }
    }
    // SAFETY: CX supplies complete, distinct columns.
    unsafe { xor_column(col_x, words_per_col, control, target, specialize) };

    // For each generator with Z on target, toggle Z on control
    let col_base = target * words_per_col;
    debug_assert!(col_base + words_per_col <= col_z.len());
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            w <= words_per_col, words_per_col == words_per_row,
            col_base == target * words_per_col, col_z@.len() <= usize::MAX,
            control_word == control / 64, control_mask == 1u64 << (control % 64),
            col_z@ == old(col_z)@, ready(old(row_z)@, col_z@, words_per_col, target, control),
            progress(old(row_z)@, row_z@, col_z@, words_per_col, target, control, w as int)
    ))]
    for w in 0..words_per_col {
        #[cfg(verus_keep_ghost)]
        proof! { advance(old(row_z)@, row_z@, col_z@, words_per_col, target, control, w); }
        // SAFETY: the source column is complete and its padding is zero.
        // Each set bit selects a row containing the destination word.
        unsafe {
            let selected = *col_z.get_unchecked(col_base + w);
            toggle_rows(
                row_z,
                words_per_row,
                control_word,
                control_mask,
                w,
                selected,
            );
        }
    }
    // SAFETY: CX supplies complete, distinct columns.
    unsafe { xor_column(col_z, words_per_col, target, control, specialize) };
}
