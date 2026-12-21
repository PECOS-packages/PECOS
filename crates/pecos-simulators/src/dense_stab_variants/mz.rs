// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;

/// Return the paired stabilizer sign only for a single selected generator.
/// A singleton suffices only after the caller has ruled out random outcomes.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires selected@.len() == minus@.len(),
    ensures result == single(selected@, minus@)
))]
pub(super) fn single_sign(selected: &[u64], minus: &[u64]) -> Option<bool> {
    let mut sign = None;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant w <= selected.len(), selected@.len() == minus@.len(),
            weight(selected@, w as int) <= 1,
            sign.is_some() == (weight(selected@, w as int) == 1),
            sign == Some(true) <==> negative(selected@, minus@, w as int),
    ))]
    for w in 0..selected.len() {
        let bits = selected[w];
        #[cfg(verus_keep_ghost)]
        proof! { nonempty(bits, minus[w as int]); }
        if bits != 0 {
            if sign.is_some() || bits.count_ones() != 1 {
                #[cfg(verus_keep_ghost)]
                proof! { monotone(selected@, w + 1, selected@.len() as int); }
                return None;
            }
            sign = Some(bits & minus[w] != 0);
        }
    }
    sign
}

/// Apply one selected generator. The incoming X bit determines the sign
/// before that site is flipped.
// Keep the full product's inner loop out of the measurement dispatcher.
#[inline(never)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires
        w < width, lane < 64,
        x@.len() == old(basis)@.len() * width, z@.len() == x@.len(),
    ensures
        final(basis)@ == flip(old(basis)@, x@, width as int, w as int, lane),
        result == (minus != (dot(old(basis)@, z@, width as int, w as int, lane, old(basis)@.len() as int) % 2 == 1)),
))]
fn apply_row(
    basis: &mut [bool],
    x: &[u64],
    z: &[u64],
    width: usize,
    w: usize,
    lane: u32,
    minus: bool,
) -> bool {
    let bit = 1u64 << lane;
    let mut sign = minus;
    let mut q = 0;
    #[cfg(verus_keep_ghost)]
    proof! { assert(x@.len() == x.len()); }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            w < width, lane < 64, bit == 1u64 << lane,
            q <= basis.len(), basis@.len() == old(basis)@.len(),
            x@.len() == basis@.len() * width, x@.len() <= usize::MAX, z@.len() == x@.len(),
            sign == (minus != (dot(old(basis)@, z@, width as int, w as int, lane, q as int) % 2 == 1)),
            forall|j:int| 0 <= j < basis@.len() ==> #[trigger] basis@[j] ==
                if j < q { flip(old(basis)@, x@, width as int, w as int, lane)[j] } else { old(basis)@[j] },
        decreases basis.len() - q
    ))]
    while q < basis.len() {
        #[cfg(verus_keep_ghost)]
        proof! { access(q, basis@.len() as int, width, w); }
        let index = q * width + w;
        #[cfg(verus_keep_ghost)]
        proof! { read(x[index as int], lane); read(z[index as int], lane); }
        sign ^= basis[q] && z[index] & bit != 0;
        basis[q] ^= x[index] & bit != 0;
        q += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! { assert(basis@ =~= flip(old(basis)@, x@, width as int, w as int, lane)); }
    sign
}

/// Sign of a product known to be +/-Z. The caller has ruled out a
/// random outcome and selected the paired stabilizers.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires shape(n, selected@, signs@, imag@, x@, z@),
    ensures 0 <= product(n as int, selected@, signs@, imag@, x@, z@, selected@.len() as int).phase < 4,
            result == (product(n as int, selected@, signs@, imag@, x@, z@, selected@.len() as int).phase >= 2)
))]
pub(super) fn product_sign(
    n: usize,
    selected: &[u64],
    signs: &[u64],
    imag: &[u64],
    x: &[u64],
    z: &[u64],
) -> bool {
    let width = selected.len();
    let mut basis = vec![false; n];
    #[cfg(verus_keep_ghost)]
    proof! { assert(basis@ =~= Seq::new(n as nat, |q:int| false)); }
    let mut minus = false;
    let mut num_i = 0usize;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            shape(n, selected@, signs@, imag@, x@, z@),
            w <= width, width == selected@.len(), basis@.len() == n, num_i <= 64*w,
            packed(basis@, minus, num_i) == product(n as int, selected@, signs@, imag@, x@, z@, w as int),
    ))]
    for w in 0..width {
        let mut mask = selected[w];
        #[cfg(verus_keep_ghost)]
        proof! { add_signs(mask, signs[w as int], imag[w as int], minus, num_i); }
        minus ^= (mask & signs[w]).count_ones() & 1 != 0;
        num_i += (mask & imag[w]).count_ones() as usize;
        // The scalar phases for this word are already included. Applying
        // the remaining lanes must complete the same word product.
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                shape(n, selected@, signs@, imag@, x@, z@),
                w < width, width == selected@.len(), basis@.len() == n, num_i <= 64*(w+1),
                block(x@, z@, width as int, w as int, mask, packed(basis@, minus, num_i))
                    == product(n as int, selected@, signs@, imag@, x@, z@, w+1),
            decreases mask
        ))]
        while mask != 0 {
            let lane = mask.trailing_zeros();
            #[cfg(verus_keep_ghost)]
            proof! { clear_lowest(mask, lane); }
            minus = apply_row(&mut basis, x, z, width, w, lane, minus);
            mask &= mask - 1;
        }
    }
    // Each pair of i factors contributes another minus.
    #[cfg(verus_keep_ghost)]
    proof! { finish(minus, num_i); }
    minus ^ (num_i & 2 != 0)
}
