// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Packed Pauli-frame operations for a Z read in the current basis.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(not(verus_keep_ghost))]
use crate::dense_stab::xor as rows;

/// Parity of anticommutations contributed by one generator family.
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires mask.len() == column.len(),
    ensures result == intersections(mask@, column@, mask.len() as int)
))]
pub(super) fn parity(mask: &[u64], column: &[u64]) -> bool {
    let mut value = false;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant j <= mask.len() == column.len(), value == intersections(mask@, column@, j as int)
    ))]
    for j in 0..mask.len() {
        value ^= (mask[j] & column[j]).count_ones() % 2 == 1;
    }
    value
}

#[cfg_attr(verus_keep_ghost, verus_spec(
    requires p / 64 < old(mask).len(),
    ensures final(mask).len() == old(mask).len(),
        forall|i:int| 0 <= i < 64*old(mask).len() ==> #[trigger] selected(final(mask)@, i)
            == if i == p { value } else { selected(old(mask)@, i) }
))]
fn replace(mask: &mut [u64], p: usize, value: bool) {
    let bit = 1u64 << (p % 64);
    let word = mask[p / 64];
    mask[p / 64] = if value { word | bit } else { word & !bit };
    #[cfg(verus_keep_ghost)]
    proof! { replaced_lane(old(mask)@, mask@, p as int, value); }
}

/// Follow the elimination on both generator families, then install Z and
/// transfer the old pivot to its dual. Read the columns before collapse.
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        old(s).len() == old(d).len() == sx.len() == dx.len(), p / 64 < sx.len(),
    ensures rebased((old(s)@, old(d)@), (final(s)@, final(d)@), sx@, dx@, p as int, flip)
))]
pub(super) fn rebase(s: &mut [u64], d: &mut [u64], sx: &[u64], dx: &[u64], p: usize, flip: bool) {
    let pivot = (s[p / 64] >> (p % 64)) & 1 != 0;
    if pivot {
        rows::row(s, sx);
        rows::row(d, dx);
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        eliminated_mask(old(s)@, s@, sx@, pivot);
        eliminated_mask(old(d)@, d@, dx@, pivot);
    }
    replace(s, p, flip);
    replace(d, p, pivot);
}
