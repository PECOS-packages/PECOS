// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(not(verus_keep_ghost))]
use pecos_core::QubitId;

/// Each occurrence toggles one lane, so a pair of H gates cancels.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures forall|k: u32| k < 64 ==> #[trigger] bit(result, k) ==
        (bit(mask, k) != (k == q % 64))
))]
fn toggle(mask: u64, q: usize) -> u64 {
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
fn column(x: &mut [u64], z: &mut [u64], minus: &mut [u64], q: usize) {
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
unsafe fn rows(x: &mut [u64], z: &mut [u64], n: usize, width: usize, word: usize, mask: u64) {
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

/// Apply H in input order, delaying row writes until a word is complete.
///
/// # Safety
/// All IDs must be below n. Each plane must contain n complete rows
/// of ceil(n / 64) words, the same width as the sign vector.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        old(minus)@.len() == (n + 63) / 64,
        old(rx)@.len() == old(rz)@.len() == old(cx)@.len() == old(cz)@.len() == n * old(minus)@.len(),
        forall|i:int| 0 <= i < targets@.len() ==> #[trigger] targets@[i].0 < n,
    ensures
        columns_at(old(cx)@, old(cz)@, final(cx)@, targets@, targets@.len() as int, n, old(minus).len()),
        columns_at(old(cz)@, old(cx)@, final(cz)@, targets@, targets@.len() as int, n, old(minus).len()),
        signs_at(old(cx)@, old(cz)@, old(minus)@, final(minus)@, targets@, targets@.len() as int),
        rows_at(old(rx)@, old(rz)@, final(rx)@, targets@, targets@.len() as int, n, old(minus).len(), 0, 0),
        rows_at(old(rz)@, old(rx)@, final(rz)@, targets@, targets@.len() as int, n, old(minus).len(), 0, 0)
))]
pub(super) unsafe fn batch(
    rx: &mut [u64],
    rz: &mut [u64],
    cx: &mut [u64],
    cz: &mut [u64],
    minus: &mut [u64],
    n: usize,
    targets: &[QubitId],
) {
    let width = minus.len();
    let mut mask = 0u64;
    let mut i = 0;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|k:u32| k < 64 implies !#[trigger] bit(0, k) by {
            assert(!bit(0, k)) by(bit_vector) requires k < 64;
        }
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= targets.len(), i == targets.len() ==> mask == 0,
            width == old(minus).len(), width == (n + 63) / 64,
            old(rx)@.len() == old(rz)@.len() == old(cx)@.len() == old(cz)@.len() == n * width,
            forall|j:int| 0 <= j < targets@.len() ==> #[trigger] targets@[j].0 < n,
            columns_at(old(cx)@, old(cz)@, cx@, targets@, i as int, n, width),
            columns_at(old(cz)@, old(cx)@, cz@, targets@, i as int, n, width),
            signs_at(old(cx)@, old(cz)@, old(minus)@, minus@, targets@, i as int),
            rows_at(old(rx)@, old(rz)@, rx@, targets@, i as int, n, width, current(targets@, i as int), mask),
            rows_at(old(rz)@, old(rx)@, rz@, targets@, i as int, n, width, current(targets@, i as int), mask)
        decreases targets.len() - i
    ))]
    while i < targets.len() {
        let q = targets[i].0;
        let word = q / 64;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(q < n);
            assert(q * width + width <= n * width) by(nonlinear_arith) requires q < n;
        }
        #[cfg(verus_keep_ghost)]
        let (a, b, m) = (snapshot(cx), snapshot(cz), snapshot(minus));
        // Expose a fixed two-word column for short batches across 63/64.
        if width == 2 {
            column(cx, cz, &mut minus[..2], q);
        } else {
            column(cx, cz, minus, q);
        }
        let next = toggle(mask, q);
        #[cfg(verus_keep_ghost)]
        proof! {
            advance_column(old(cx)@, old(cz)@, a@, b@, cx@, targets@, i as int, n, width);
            advance_column(old(cz)@, old(cx)@, b@, a@, cz@, targets@, i as int, n, width);
            advance_signs(old(cx)@, old(cz)@, old(minus)@, a@, b@, m@, minus@, targets@, i as int, n, width);
            defer(old(rx)@, old(rz)@, rx@, targets@, i as int, n, width, word, mask, next);
            defer(old(rz)@, old(rx)@, rz@, targets@, i as int, n, width, word, mask, next);
        }
        mask = next;
        i += 1;
        if i == targets.len() || targets[i].0 / 64 != word {
            #[cfg(verus_keep_ghost)]
            let (x, z) = (snapshot(rx), snapshot(rz));
            // Keep the stride constant for one- and two-word rows.
            // SAFETY: q < n and the caller supplied n complete rows.
            unsafe {
                match width {
                    1 => rows(rx, rz, n, 1, word, mask),
                    2 => rows(rx, rz, n, 2, word, mask),
                    _ => rows(rx, rz, n, width, word, mask),
                }
            }
            #[cfg(verus_keep_ghost)]
            proof! {
                let next_word = current(targets@, i as int);
                flush(old(rx)@, old(rz)@, x@, z@, rx@, targets@, i as int, n, width, word, mask, next_word);
                flush(old(rz)@, old(rx)@, z@, x@, rz@, targets@, i as int, n, width, word, mask, next_word);
            }
            mask = 0;
        }
    }
}
