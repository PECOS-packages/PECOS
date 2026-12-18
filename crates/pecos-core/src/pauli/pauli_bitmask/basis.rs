// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;

/// With Y = iXZ, each Y contributes i, and each Z or Y acting on a set
/// input bit contributes a minus sign. Each intersection ends at the shorter
/// slice because missing words are zero.
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures result == phases(x@, z@, state@, z@.len()) % 4
))]
pub(super) fn basis_state_phase_exponent_words(x: &[u64], z: &[u64], state: &[u64]) -> u8 {
    let y_end = x.len().min(z.len());
    let mut y_phase = 0u32;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= y_end, y_end <= x.len(), y_end <= z.len(),
            y_phase < 4, y_phase == ys(x@, z@, i as nat)
    ))]
    for i in 0..y_end {
        y_phase = (y_phase + (x[i] & z[i]).count_ones()) % 4;
    }

    // Only the parity matters for the sign. XOR preserves it across words.
    let sign_end = state.len().min(z.len());
    let mut sign = 0u64;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant j <= sign_end, sign_end <= state.len(), sign_end <= z.len(),
            sign == signs(state@, z@, j as nat)
    ))]
    for j in 0..sign_end {
        sign ^= state[j] & z[j];
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        stopped(x@, z@, z@.len());
        stopped(state@, z@, z@.len());
        agreement(x@, z@, state@, z@.len());
    }
    ((y_phase + 2 * sign.count_ones()) % 4) as u8
}
