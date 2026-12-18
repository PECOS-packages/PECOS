// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;

/// Bit planes of the per-site exponent in the convention Y = iXZ.
/// Anticommuting sites contribute i. XZ, YX and ZY contribute an extra
/// minus sign. Intersecting with `anti` excludes equal factors and identity.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(pair =>
    ensures pair.0 == anti(lx, lz, rx, rz), pair.1 == negative(lx, lz, rx, rz)
))]
pub(super) fn phase_masks(lx: u128, lz: u128, rx: u128, rz: u128) -> (u128, u128) {
    let anti = (lx & rz) ^ (lz & rx);
    let minus = anti & ((lx & rz) ^ (lx & lz) ^ (rx & rz));
    (anti, minus)
}

/// At most three quarter turns per site, or 384 before reduction.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures result == phase(lx, lz, rx, rz), result <= 384
))]
pub(super) fn phase_terms(lx: u128, lz: u128, rx: u128, rz: u128) -> u64 {
    #[cfg(verus_keep_ghost)]
    proof! { phase_correct(lx, lz, rx, rz); }
    let (anti, minus) = phase_masks(lx, lz, rx, rz);
    u64::from(anti.count_ones() + 2 * minus.count_ones())
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures result == phase(lx as u128, lz as u128, rx as u128, rz as u128), result <= 384
))]
pub(super) fn phase_terms_u64(lx: u64, lz: u64, rx: u64, rz: u64) -> u64 {
    phase_terms(lx.into(), lz.into(), rx.into(), rz.into())
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures result as u128 == padded(a@, i as int)
))]
fn word(a: &[u64], i: usize) -> u64 {
    if i < a.len() { a[i] } else { 0 }
}

/// Missing plane words are zero. Beyond the shorter operand every product
/// has an identity factor, so the rest of the phase sum vanishes.
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures result == product_phase(lx@, lz@, rx@, rz@) % 4
))]
pub(super) fn mul_phase_exponent_words(lx: &[u64], lz: &[u64], rx: &[u64], rz: &[u64]) -> u8 {
    let lhs_len = lx.len().max(lz.len());
    let rhs_len = rx.len().max(rz.len());
    let common_len = lhs_len.min(rhs_len);
    let mut total = 0u64;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= common_len, total < 4,
            total == prefix(lx@, lz@, rx@, rz@, i as nat) % 4
    ))]
    for i in 0..common_len {
        let x = word(lx, i);
        let z = word(lz, i);
        let u = word(rx, i);
        let v = word(rz, i);
        // Skip identity words in sparse Paulis. Reduce each step so the
        // accumulator stays bounded regardless of input length.
        if (x | z) != 0 && (u | v) != 0 {
            total = (total + phase_terms_u64(x, z, u, v)) % 4;
        } else {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert((x | z) == 0 ==> x == 0 && z == 0) by (bit_vector);
                assert((u | v) == 0 ==> u == 0 && v == 0) by (bit_vector);
                identity(x as u128, z as u128, u as u128, v as u128);
            }
        }
    }
    #[cfg(verus_keep_ghost)]
    proof! { stopped(lx@, lz@, rx@, rz@, common_len as nat, width(lx@, lz@, rx@, rz@)); }
    (total % 4) as u8
}
