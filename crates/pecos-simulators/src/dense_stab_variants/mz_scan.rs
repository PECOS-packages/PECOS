// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;

/// A nonzero stabilizer X column makes Z random. Otherwise the matching
/// destabilizer X column selects the stabilizers whose product is signed Z.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires
        qubit * width + width <= stab_x@.len() == destab_x@.len(),
    ensures ({
        let start = qubit * width;
        let end = start + width;
        match result {
            Some(m) => clear(stab_x@.subrange(start, end))
                && m@ == destab_x@.subrange(start, end),
            None => !clear(stab_x@.subrange(start, end)),
        }
    })
))]
pub(crate) fn fixed_mask<'a>(
    stab_x: &[u64],
    destab_x: &'a [u64],
    width: usize,
    qubit: usize,
) -> Option<&'a [u64]> {
    #[cfg(verus_keep_ghost)]
    proof! { assert(stab_x@.len() == stab_x.len()); }
    let base = qubit * width;
    let end = base + width;
    if has_x(&stab_x[base..end]) {
        None
    } else {
        Some(&destab_x[base..end])
    }
}

/// Test four words at a time, then the remaining zero to three words.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures result == !clear(words@)
))]
pub(super) fn has_x(words: &[u64]) -> bool {
    let mut rest = words;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant clear(rest@) == clear(words@),
        decreases rest.len()
    ))]
    while rest.len() >= 4 {
        #[cfg(verus_keep_ghost)]
        proof! { four_zero(rest@[0], rest@[1], rest@[2], rest@[3]); }
        if rest[0] | rest[1] | rest[2] | rest[3] != 0 {
            return true;
        }
        #[cfg(verus_keep_ghost)]
        proof! { skip_four(rest@); }
        rest = &rest[4..];
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            j <= rest.len(), clear(rest@) == clear(words@),
            forall|k:int| 0 <= k < j ==> #[trigger] rest@[k] == 0,
    ))]
    #[allow(
        clippy::needless_range_loop,
        reason = "Verus tracks the zero prefix by index"
    )]
    for j in 0..rest.len() {
        if rest[j] != 0 {
            return true;
        }
    }
    false
}
