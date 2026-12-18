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
    // Constant widths let the compiler unroll the same loop up to 512 qubits.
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
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= width, data@.len() <= usize::MAX,
            a + width <= data@.len(), b + width <= data@.len(),
            a + width <= b || b + width <= a,
            updated(old(data)@, data@, a as int, b as int, i as int)
    ))]
    for i in 0..width {
        // SAFETY: the caller bounds both qubits against the register.
        // Each allocated column contains width words, and i < width.
        unsafe {
            let x = *data.get_unchecked(a + i);
            *data.get_unchecked_mut(b + i) ^= x;
        }
    }
}
