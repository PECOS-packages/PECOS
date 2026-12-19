// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;

/// In the tableau's X-before-Z representation, CX leaves the stored
/// phase unchanged. It adds the control X column into the target X
/// column, and the target Z column into the control Z column.
///
/// # Safety
/// The planes must have equal lengths and contain distinct, complete
/// control and target columns of the given nonzero width.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires valid(old(x)@, width, control, target), old(x)@.len() == old(z)@.len(),
    ensures changed(old(x)@, final(x)@, width, control, target),
            changed(old(z)@, final(z)@, width, target, control)
))]
pub(super) unsafe fn apply(
    x: &mut [u64],
    z: &mut [u64],
    width: usize,
    control: usize,
    target: usize,
) {
    // Keep the common one- and two-word cases out of the wider dispatch.
    // Below 16 words, a variable trip count can leave much of the
    // column to a scalar tail. Use constant widths for these short columns.
    if width <= 2 {
        if width == 1 {
            apply_planes(x, z, 1, control, target);
        } else {
            apply_planes(x, z, 2, control, target);
        }
        return;
    }
    match width {
        3 => apply_planes(x, z, 3, control, target),
        4 => apply_planes(x, z, 4, control, target),
        5 => apply_planes(x, z, 5, control, target),
        6 => apply_planes(x, z, 6, control, target),
        7 => apply_planes(x, z, 7, control, target),
        8 => apply_planes(x, z, 8, control, target),
        9 => apply_planes(x, z, 9, control, target),
        10 => apply_planes(x, z, 10, control, target),
        11 => apply_planes(x, z, 11, control, target),
        12 => apply_planes(x, z, 12, control, target),
        13 => apply_planes(x, z, 13, control, target),
        14 => apply_planes(x, z, 14, control, target),
        15 => apply_planes(x, z, 15, control, target),
        _ => apply_planes(x, z, width, control, target),
    }
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires valid(old(x)@, width, control, target), old(x)@.len() == old(z)@.len(),
    ensures changed(old(x)@, final(x)@, width, control, target),
            changed(old(z)@, final(z)@, width, target, control)
))]
fn apply_planes(x: &mut [u64], z: &mut [u64], width: usize, control: usize, target: usize) {
    xor_cols(x, width, control, target);
    xor_cols(z, width, target, control);
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires valid(old(data)@, width, src, dst),
    ensures changed(old(data)@, final(data)@, width, src, dst)
))]
fn xor_cols(data: &mut [u64], width: usize, src: usize, dst: usize) {
    #[cfg(verus_keep_ghost)]
    proof! { assert(data@.len() == data.len()); }
    let a = src * width;
    let b = dst * width;
    debug_assert!(a + width <= data.len());
    debug_assert!(b + width <= data.len());
    // Stage four loads before writing so the compiler can combine them
    // without a runtime alias check between columns in the same slice.
    let chunks = width / 4;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            block <= chunks, chunks * 4 <= width, data@.len() <= usize::MAX,
            a + width <= data@.len(), b + width <= data@.len(),
            a + width <= b || b + width <= a,
            updated(old(data)@, data@, a as int, b as int, block * 4)
    ))]
    for block in 0..chunks {
        let start = block * 4;
        // SAFETY: start + 4 <= width and both column spans are in bounds.
        unsafe {
            let x0 = *data.get_unchecked(a + start);
            let x1 = *data.get_unchecked(a + start + 1);
            let x2 = *data.get_unchecked(a + start + 2);
            let x3 = *data.get_unchecked(a + start + 3);
            *data.get_unchecked_mut(b + start) ^= x0;
            *data.get_unchecked_mut(b + start + 1) ^= x1;
            *data.get_unchecked_mut(b + start + 2) ^= x2;
            *data.get_unchecked_mut(b + start + 3) ^= x3;
        }
    }
    // Only the final zero to three words remain.
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= width, data@.len() <= usize::MAX,
            a + width <= data@.len(), b + width <= data@.len(),
            a + width <= b || b + width <= a,
            updated(old(data)@, data@, a as int, b as int, i as int)
    ))]
    for i in chunks * 4..width {
        // SAFETY: the caller bounds both qubits against the register.
        // Each allocated column contains width words, and i < width.
        unsafe {
            let x = *data.get_unchecked(a + i);
            *data.get_unchecked_mut(b + i) ^= x;
        }
    }
}
