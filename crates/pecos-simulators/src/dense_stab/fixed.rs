// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Deterministic Z measurement with packed stabilizer rows.

#[cfg(verus_keep_ghost)]
use super::*;

/// Count Z crossings against the incoming X support before flipping it.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires base + old(basis)@.len() <= x@.len() == z@.len(),
    ensures
        final(basis)@ == updated(x@, base as int, old(basis)@, old(basis)@.len() as int),
        odd(result) == (odd(folded) != (crossings(z@, base as int, old(basis)@, old(basis)@.len() as int) % 2 == 1))
))]
fn apply_row(x: &[u64], z: &[u64], base: usize, basis: &mut [u64], folded: u64) -> u64 {
    let mut bits = folded;
    #[cfg(verus_keep_ghost)]
    proof! { assert(x@.len() == x.len()); assert(basis@ =~= updated(x@, base as int, basis@, 0)); }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            j <= basis.len(), basis.len() == old(basis)@.len(),
            base + basis.len() <= x@.len() == z@.len() <= usize::MAX,
            basis@ == updated(x@, base as int, old(basis)@, j as int),
            odd(bits) == (odd(folded) != (crossings(z@, base as int, old(basis)@, j as int) % 2 == 1))
    ))]
    for j in 0..basis.len() {
        #[cfg(verus_keep_ghost)]
        proof! { fold(bits, z@[base+j] & basis@[j as int]); }
        bits ^= z[base + j] & basis[j];
        basis[j] ^= x[base + j];
        #[cfg(verus_keep_ghost)]
        proof! { assert(basis@ =~= updated(x@, base as int, old(basis)@, j+1)); }
    }
    bits
}

/// Sign of a product known to be ±Z. The caller zeroes the X accumulator.
/// XOR the minus contributions before counting bits since only parity matters.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires
        fits(selected@, signs@, imag@, x@, z@),
        old(basis)@ == Seq::new(selected@.len(), |j:int| 0u64),
    ensures
        final(basis).len() == old(basis).len(),
        result == (product(selected@, signs@, imag@, x@, z@, selected@.len() as int).phase >= 2)
))]
pub(super) fn product_sign(
    selected: &[u64],
    signs: &[u64],
    imag: &[u64],
    x: &[u64],
    z: &[u64],
    basis: &mut [u64],
) -> bool {
    let width = selected.len();
    let mut minuses = 0u64;
    let mut num_i = 0usize;
    #[cfg(verus_keep_ghost)]
    proof! { assert(x@.len() == x.len()); count_step(0); }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            w <= width, width == selected.len() == basis.len(), num_i <= 64*w,
            x@.len() <= usize::MAX, fits(selected@, signs@, imag@, x@, z@),
            packed(basis@, minuses, num_i) == product(selected@, signs@, imag@, x@, z@, w as int)
    ))]
    for w in 0..width {
        let mut mask = selected[w];
        if mask == 0 {
            continue;
        }
        #[cfg(verus_keep_ghost)]
        proof! { factors(mask, signs@[w as int], imag@[w as int], minuses, num_i); }
        minuses ^= mask & signs[w];
        num_i += (mask & imag[w]).count_ones() as usize;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                w < width, width == selected.len() == basis.len(), num_i <= 64*(w+1),
                x@.len() <= usize::MAX, fits(selected@, signs@, imag@, x@, z@),
                forall|k:u32| k < 64 && #[trigger] bit(mask,k) ==> bit(selected@[w as int],k),
                block(x@, z@, w as int, mask, packed(basis@, minuses, num_i))
                    == product(selected@, signs@, imag@, x@, z@, w+1)
            decreases mask
        ))]
        while mask != 0 {
            let lane = mask.trailing_zeros();
            #[cfg(verus_keep_ghost)]
            proof! { clear_lowest(mask, lane); assert(bit(selected@[w as int],lane)); }
            let row = w * 64 + lane as usize;
            let base = row * width;
            minuses = apply_row(x, z, base, basis, minuses);
            mask &= mask - 1;
        }
    }
    // Each pair of i factors contributes another minus.
    #[cfg(verus_keep_ghost)]
    proof! {
        let k = minuses.count_ones();
        assert((k & 1 != 0) == (k % 2 == 1)) by (bit_vector);
        finish(odd(minuses), num_i);
    }
    (minuses.count_ones() & 1 != 0) ^ (num_i & 2 != 0)
}
