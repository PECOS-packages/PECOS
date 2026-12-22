// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;

/// Each occurrence toggles one lane, so a pair of H gates cancels.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures forall|k: u32| k < 64 ==> #[trigger] bit(result, k) ==
        (bit(mask, k) != (k == q % 64))
))]
pub(super) fn toggle(mask: u64, q: usize) -> u64 {
    #[cfg(verus_keep_ghost)]
    proof! { toggle_bit(mask, (q % 64) as u32); }
    mask ^ (1u64 << (q % 64))
}

/// Exchange X and Z, negating exactly the generators with Y at this site.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        old(x)@.len() == old(z)@.len(),
        q * old(minus)@.len() + old(minus)@.len() <= old(x)@.len(),
    ensures
        exchanged(old(x)@, old(z)@, final(x)@, q * old(minus)@.len(), old(minus)@.len() as int),
        exchanged(old(z)@, old(x)@, final(z)@, q * old(minus)@.len(), old(minus)@.len() as int),
        signed(old(x)@, old(z)@, old(minus)@, final(minus)@, q * old(minus)@.len(), old(minus)@.len() as int)
))]
pub(super) fn column(x: &mut [u64], z: &mut [u64], minus: &mut [u64], q: usize) {
    let width = minus.len();
    #[cfg(verus_keep_ghost)]
    proof! { assert(x@.len() == x.len()); }
    let base = q * width;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= width, base + width <= x@.len(), x@.len() <= usize::MAX,
            old(x)@.len() == old(z)@.len(), width == old(minus)@.len(),
            exchanged(old(x)@, old(z)@, x@, base as int, i as int),
            exchanged(old(z)@, old(x)@, z@, base as int, i as int),
            signed(old(x)@, old(z)@, old(minus)@, minus@, base as int, i as int)
    ))]
    for i in 0..width {
        let a = x[base + i];
        let b = z[base + i];
        minus[i] ^= a & b;
        x[base + i] = b;
        z[base + i] = a;
    }
}

/// Swap the selected X and Z bits in every generator row.
///
/// # Safety
/// Both planes must contain `n` complete rows of `width` words and
/// `word` must be inside each row.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires word < width, old(x)@.len() == n * width, old(z)@.len() == n * width,
    ensures
        swapped(old(x)@, old(z)@, final(x)@, n, width, word, mask, n as int),
        swapped(old(z)@, old(x)@, final(z)@, n, width, word, mask, n as int)
))]
pub(super) unsafe fn rows(
    x: &mut [u64],
    z: &mut [u64],
    n: usize,
    width: usize,
    word: usize,
    mask: u64,
) {
    #[cfg(verus_keep_ghost)]
    proof! { assert(x@.len() == x.len()); }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            g <= n, word < width, old(x)@.len() == n * width, old(z)@.len() == n * width,
            x@.len() <= usize::MAX,
            swapped(old(x)@, old(z)@, x@, n, width, word, mask, g as int),
            swapped(old(z)@, old(x)@, z@, n, width, word, mask, g as int)
    ))]
    for g in 0..n {
        #[cfg(verus_keep_ghost)]
        proof! { row_slot(g, n, width, word); }
        let i = g * width + word;
        debug_assert!(i < x.len() && i < z.len());
        // SAFETY: g is an allocated row and word is in range.
        unsafe {
            let a = *x.get_unchecked(i);
            let b = *z.get_unchecked(i);
            #[cfg(verus_keep_ghost)]
            proof! { exchange(a, b, mask); }
            let diff = (a ^ b) & mask;
            *x.get_unchecked_mut(i) = a ^ diff;
            *z.get_unchecked_mut(i) = b ^ diff;
        }
    }
}
