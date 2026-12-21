// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;

/// The destabilizer inherits both bits of the old X-before-Z phase.
/// The new stabilizer is signed Z, with no factor of i.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        pivot / 64 < old(minus)@.len() == old(dual_minus)@.len(),
        pivot / 64 < old(imag)@.len() == old(dual_imag)@.len(),
    ensures
        transferred(old(minus)@, final(minus)@, old(dual_minus)@, final(dual_minus)@,
                    (pivot / 64) as int, (pivot % 64) as u32, outcome),
        transferred(old(imag)@, final(imag)@, old(dual_imag)@, final(dual_imag)@,
                    (pivot / 64) as int, (pivot % 64) as u32, false)
))]
pub(crate) fn replace_phase(
    minus: &mut [u64],
    imag: &mut [u64],
    dual_minus: &mut [u64],
    dual_imag: &mut [u64],
    pivot: usize,
    outcome: bool,
) {
    let word = pivot / 64;
    let lane = pivot % 64;
    transfer(minus, dual_minus, word, lane, outcome);
    transfer(imag, dual_imag, word, lane, false);
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires word < old(stab)@.len() == old(dual)@.len(), lane < 64,
    ensures transferred(old(stab)@, final(stab)@, old(dual)@, final(dual)@, word as int, lane as u32, value)
))]
fn transfer(stab: &mut [u64], dual: &mut [u64], word: usize, lane: usize, value: bool) {
    let mask = 1u64 << lane;
    let bits = stab[word];
    let copied = (dual[word] & !mask) | (bits & mask);
    let replacement = (bits & !mask) | if value { mask } else { 0 };
    #[cfg(verus_keep_ghost)]
    proof! { transfer_bits(bits, dual[word as int], lane as u32, value, replacement, copied); }
    dual[word] = copied;
    stab[word] = replacement;
}
