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

/// Left-multiply the selected rows by the pivot in X-before-Z order.
/// Each crossing of pivot Z with the old destination X adds a minus.
/// The carry from two factors of i uses the old destination phase.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    ensures multiplied(*old(minus), *old(imag), *final(minus), *final(imag), selected, crossings, phase)
))]
fn multiply(minus: &mut u64, imag: &mut u64, selected: u64, crossings: u64, phase: (bool, bool)) {
    let (negative, imaginary) = phase;
    let signs = if negative { !crossings } else { crossings };
    let carry = if imaginary { *imag } else { 0 };
    let next_minus = *minus ^ (selected & (signs ^ carry));
    let next_imag = if imaginary { *imag ^ selected } else { *imag };
    #[cfg(verus_keep_ghost)]
    proof! { product_bits(*minus, *imag, next_minus, next_imag, selected, crossings, phase); }
    *minus = next_minus;
    *imag = next_imag;
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires row / 64 < old(minus)@.len() == old(imag)@.len(),
    ensures ({
        let w = (row / 64) as int;
        &&& final(minus)@ == old(minus)@.update(w, final(minus)@[w])
        &&& final(imag)@ == old(imag)@.update(w, final(imag)@[w])
        &&& row_product(old(minus)@[w], old(imag)@[w], final(minus)@[w], final(imag)@[w],
                        (row % 64) as u32, crossed, phase)
    })
))]
pub(crate) fn multiply_row(
    minus: &mut [u64],
    imag: &mut [u64],
    row: usize,
    crossed: bool,
    phase: (bool, bool),
) {
    let word = row / 64;
    let mask = 1u64 << (row % 64);
    multiply(
        &mut minus[word],
        &mut imag[word],
        mask,
        if crossed { mask } else { 0 },
        phase,
    );
    #[cfg(verus_keep_ghost)]
    proof! {
        single_product(old(minus)@[word as int], old(imag)@[word as int], minus[word as int], imag[word as int],
                       (row % 64) as u32, crossed, phase);
    }
}

/// Add the phases before changing any destination X column. Positive
/// X-only pivots contribute neither a scalar nor a crossing.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        old(minus)@.len() == selected@.len() == old(imag)@.len(),
        valid_sites(x@, sites@, selected@.len() as int),
    ensures
        columns_updated(old(minus)@, old(imag)@, final(minus)@, final(imag)@,
                        selected@, x@, sites@, phase, selected@.len() as int)
))]
pub(crate) fn multiply_columns(
    minus: &mut [u64],
    imag: &mut [u64],
    selected: &[u64],
    x: &[u64],
    sites: &[usize],
    phase: (bool, bool),
) {
    if sites.is_empty() && !phase.0 && !phase.1 {
        #[cfg(verus_keep_ghost)]
        proof! { x_only(minus@, imag@, selected@, x@, sites@); }
        return;
    }
    #[cfg(verus_keep_ghost)]
    proof! { assert(x@.len() == x.len()); }
    let width = selected.len();
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            w <= width, width == selected.len(), x@.len() <= usize::MAX, valid_sites(x@, sites@, width as int),
            columns_updated(old(minus)@, old(imag)@, minus@, imag@,
                            selected@, x@, sites@, phase, w as int)
    ))]
    for w in 0..width {
        let mask = selected[w];
        #[cfg(verus_keep_ghost)]
        proof! {
            if mask == 0 {
                let cross = crossing_word(x@, sites@, width as int, w as int, sites@.len() as int);
                unchanged_product(minus@[w as int], imag@[w as int], mask, cross, phase);
            }
        }
        if mask != 0 {
            let mut crossings = 0;
            #[cfg_attr(verus_keep_ghost, verus_spec(
                invariant
                    j <= sites.len(), w < width, x@.len() <= usize::MAX,
                    valid_sites(x@, sites@, width as int),
                    crossings == crossing_word(x@, sites@, width as int, w as int, j as int)
            ))]
            for j in 0..sites.len() {
                crossings ^= x[sites[j] * width + w];
            }
            multiply(&mut minus[w], &mut imag[w], mask, crossings, phase);
        }
    }
}

/// Left-multiply selected rows by the old pivot. Both planes use the
/// same snapshot, including when an X site is also a Z site.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        old(minus)@.len() == selected@.len() == old(imag)@.len(),
        old(x)@.len() == old(z)@.len(),
        valid_sites(old(x)@, sites.0@, selected@.len() as int),
        valid_sites(old(z)@, sites.1@, selected@.len() as int),
        sites.0@.no_duplicates(), sites.1@.no_duplicates(),
    ensures
        columns_updated(old(minus)@, old(imag)@, final(minus)@, final(imag)@,
                        selected@, old(x)@, sites.1@, phase, selected@.len() as int),
        support_updated(old(x)@, final(x)@, selected@, sites.0@, sites.0@.len() as int, 0),
        support_updated(old(z)@, final(z)@, selected@, sites.1@, sites.1@.len() as int, 0)
))]
pub(crate) fn multiply_selected(
    minus: &mut [u64],
    imag: &mut [u64],
    x: &mut [u64],
    z: &mut [u64],
    selected: &[u64],
    sites: (&[usize], &[usize]),
    phase: (bool, bool),
) {
    let (xs, zs) = sites;
    multiply_columns(minus, imag, selected, x, zs, phase);
    xor_support(x, selected, xs);
    xor_support(z, selected, zs);
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        valid_sites(old(plane)@, sites@, selected@.len() as int),
        sites@.no_duplicates(),
    ensures support_updated(old(plane)@, final(plane)@, selected@, sites@, sites@.len() as int, 0)
))]
pub(super) fn xor_support(plane: &mut [u64], selected: &[u64], sites: &[usize]) {
    let width = selected.len();
    #[cfg(verus_keep_ghost)]
    proof! { assert(plane@.len() == plane.len()); }
    let mut j = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            j <= sites.len(), width == selected.len(), sites@.no_duplicates(),
            old(plane)@.len() <= usize::MAX, valid_sites(old(plane)@, sites@, width as int),
            support_updated(old(plane)@, plane@, selected@, sites@, j as int, 0)
        decreases sites.len() - j
    ))]
    while j < sites.len() {
        let base = sites[j] * width;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                j < sites.len(), width == selected.len(), sites@.no_duplicates(),
                old(plane)@.len() <= usize::MAX, valid_sites(old(plane)@, sites@, width as int),
                base == sites@[j as int] * width, w <= width,
                support_updated(old(plane)@, plane@, selected@, sites@, j as int, w as int)
        ))]
        for w in 0..width {
            #[cfg(verus_keep_ghost)]
            proof! { support_step(old(plane)@, plane@, selected@, sites@, j as int, w as int); }
            plane[base + w] ^= selected[w];
        }
        j += 1;
    }
}
