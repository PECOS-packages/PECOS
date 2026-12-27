// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;

/// Count X and Z positions separately, including two contributions for Y.
// Keep the scoring loop independent of register pressure in the rest of MZ.
#[inline(never)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires planes(n as int, width as int, x@, z@), row < n,
    ensures result == cost(x@, z@, n as int, row as int, n as int)
))]
fn row_cost(n: usize, width: usize, row: usize, x: &[u64], z: &[u64]) -> usize {
    let word = row / 64;
    let mask = 1u64 << (row % 64);
    let mut count = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            planes(n as int, width as int, x@, z@), row < n, word == row / 64,
            mask == 1u64 << (row % 64), q <= n, count <= 2*q,
            count == cost(x@, z@, n as int, row as int, q as int)
    ))]
    for q in 0..n {
        #[cfg(verus_keep_ghost)]
        proof! { access(q, n as int, width, word); }
        let base = q * width + word;
        #[cfg(verus_keep_ghost)]
        proof! {
            read(x[base as int], (row % 64) as u32);
            read(z[base as int], (row % 64) as u32);
        }
        if x[base] & mask != 0 {
            count += 1;
        }
        if z[base] & mask != 0 {
            count += 1;
        }
    }
    count
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires
        planes(n as int, width as int, x@, z@), row < n,
        transposed(n as int, rx@, x@), transposed(n as int, rz@, z@),
    ensures result == cost(x@, z@, n as int, row as int, n as int)
))]
fn packed_cost(
    n: usize,
    width: usize,
    row: usize,
    x: &[u64],
    z: &[u64],
    rx: &[u64],
    rz: &[u64],
) -> usize {
    debug_assert!(row < n && x.len() == rx.len() && z.len() == rz.len());
    #[cfg(verus_keep_ghost)]
    proof! { layout(n, width, row, rx.len()); }
    let base = row * width;
    let mut count = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            planes(n as int, width as int, x@, z@), row < n,
            transposed(n as int, rx@, x@), transposed(n as int, rz@, z@),
            base == row*width, base + width <= rx.len(), j <= width,
            count == cost(x@, z@, n as int, row as int, score::limit(n as int, 64*j))
    ))]
    for j in 0..width {
        #[cfg(verus_keep_ghost)]
        proof! {
            score::lanes(x@, z@, rx@, rz@, n as int, row as int, j as int, 0);
            cost_bounds(x@, z@, n as int, 0, row as int, score::limit(n as int, 64*j+64));
            let a = rx[base+j];
            let b = rz[base+j];
            assert(a >> 0u32 == a && b >> 0u32 == b) by (bit_vector);
        }
        count += rx[base + j].count_ones() as usize + rz[base + j].count_ones() as usize;
    }
    count
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires start <= column.len(),
    ensures result == (forall|j:int| start <= j < column@.len() ==> #[trigger] column@[j] == 0)
))]
pub(in super::super) fn empty_tail(column: &[u64], start: usize) -> bool {
    let mut w = start;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            start <= w <= column.len(),
            forall|j:int| start <= j < w ==> #[trigger] column@[j] == 0,
        decreases column.len() - w
    ))]
    while w < column.len() {
        if column[w] != 0 {
            return false;
        }
        w += 1;
    }
    true
}

/// The random branch has a nonempty, zero-padded X column. Visit its
/// set bits in row order so that equal costs keep the first generator.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires
        qubit < n, width == (n+63)/64,
        x@.len() == z@.len() == n*width,
        padded(column(x@, n as int, qubit as int), n as int),
        !clear(column(x@, n as int, qubit as int)),
        rows matches Some((rx, rz)) ==> transposed(n as int, rx@, x@) && transposed(n as int, rz@, z@),
    ensures chosen(n as int, qubit as int, x@, z@, result as int)
))]
pub(in super::super) fn select(
    n: usize,
    width: usize,
    qubit: usize,
    x: &[u64],
    z: &[u64],
    rows: Option<(&[u64], &[u64])>,
) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! { layout(n, width, qubit, x.len()); empty_mask(); }
    let base = qubit * width;
    let candidates = &x[base..base + width];
    let mut best = usize::MAX;
    let mut pivot = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            candidates@ == column(x@, n as int, qubit as int),
            rows matches Some((rx, rz)) ==> transposed(n as int, rx@, x@) && transposed(n as int, rz@, z@),
            ready(n as int, width as int, qubit as int, x@, z@), w <= width,
            ranked(n as int, qubit as int, x@, z@, w as int, 0, pivot as int, best as int)
    ))]
    for w in 0..width {
        let mut mask = candidates[w];
        #[cfg(verus_keep_ghost)]
        proof! { start_word(n as int, qubit as int, x@, z@, w as int, mask, pivot as int, best as int); }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                candidates@ == column(x@, n as int, qubit as int),
                rows matches Some((rx, rz)) ==> transposed(n as int, rx@, x@) && transposed(n as int, rz@, z@),
                ready(n as int, width as int, qubit as int, x@, z@), w < width,
                ranked(n as int, qubit as int, x@, z@, w+1, mask, pivot as int, best as int)
            decreases mask
        ))]
        while mask != 0 {
            let lane = mask.trailing_zeros();
            #[cfg(verus_keep_ghost)]
            proof! { next_row(n as int, qubit as int, x@, z@, w as int, mask, pivot as int, best as int); }
            let row = w * 64 + lane as usize;
            let rest = mask & (mask - 1);
            // With no competition, skip scanning the whole tableau for a score.
            if best == usize::MAX && rest == 0 && empty_tail(candidates, w + 1) {
                #[cfg(verus_keep_ghost)]
                proof! { only_candidate(n as int, qubit as int, x@, z@, w as int, mask, pivot as int); }
                return row;
            }
            let score = if let Some((rx, rz)) = rows {
                packed_cost(n, width, row, x, z, rx, rz)
            } else {
                row_cost(n, width, row, x, z)
            };
            if score < best {
                pivot = row;
                best = score;
                if best == 1 {
                    return pivot;
                }
            }
            mask = rest;
        }
    }
    #[cfg(verus_keep_ghost)]
    proof! { finish_search(n as int, qubit as int, x@, z@, pivot as int, best as int); }
    pivot
}

/// Copy the old pivot into its paired destabilizer while collecting the
/// sites used by later row products. Run once per plane, before clearing it.
// Keep this loop out of the caller to limit register spills in both scans.
#[inline(never)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        pivot < n, stride == (n+63)/64,
        stab.len() == old(dual).len() == n*stride,
    ensures
        final(dual)@.len() == old(dual)@.len(),
        copied(stab@, old(dual)@, final(dual)@, n as int, pivot as int, n as int),
        final(sites)@.no_duplicates(),
        valid_sites(stab@, final(sites)@, stride as int),
        final(sites)@ == positions(stab@, n as int, pivot as int, n as int)
))]
pub(super) fn copy_support(
    n: usize,
    stride: usize,
    pivot: usize,
    stab: &[u64],
    dual: &mut [u64],
    sites: &mut Vec<usize>,
) {
    let word = pivot / 64;
    let mask = 1u64 << (pivot % 64);
    sites.clear();
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            pivot < n, stride == (n+63)/64, word == pivot/64, mask == 1u64 << (pivot%64),
            stab.len() == old(dual).len() == dual.len() == n*stride, q <= n,
            copied(stab@, old(dual)@, dual@, n as int, pivot as int, q as int),
            sites@.no_duplicates(), valid_sites(stab@, sites@, stride as int),
            forall|j:int| 0 <= j < sites@.len() ==> #[trigger] sites@[j] < q,
            sites@ == positions(stab@, n as int, pivot as int, q as int)
    ))]
    for q in 0..n {
        #[cfg(verus_keep_ghost)]
        proof! {
            access(q, n as int, stride, word);
            layout(n, stride, q, stab.len());
        }
        let i = q * stride + word;
        let bits = stab[i] & mask;
        #[cfg(verus_keep_ghost)]
        proof! {
            let s = stab[i as int];
            let d = dual[i as int];
            let lane = (pivot % 64) as u32;
            let next = (d & !mask) | bits;
            assert(next == (if bits != 0 { d | mask } else { d & !mask })) by (bit_vector)
                requires lane < 64, mask == 1u64 << lane, bits == s & mask,
                    next == (d & !mask) | bits;
            read(s, lane);
            copy_bits(s, d, lane, next);
            copy_step(stab@, old(dual)@, dual@, dual@.update(i as int, next), n as int, pivot as int, q as int);
        }
        // Reuse the site-list branch to set or clear just the pivot lane.
        if bits != 0 {
            dual[i] |= mask;
            sites.push(q);
        } else {
            dual[i] &= !mask;
        }
    }
}

/// Snapshot all rows with X on the measured qubit except the pivot.
/// Reuse the same buffer for the stabilizer and destabilizer products.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires pivot / 64 < column@.len() == old(rows)@.len(),
    ensures
        final(rows)@.len() == column@.len(),
        result == (exists|w:int| 0 <= w < column@.len() && #[trigger] final(rows)@[w] != 0),
        forall|i:int| 0 <= i < 64*column@.len() ==>
            #[trigger] selected(final(rows)@, i) == (i != pivot && selected(column@, i))
))]
pub(in super::super) fn other_rows(column: &[u64], pivot: usize, rows: &mut [u64]) -> bool {
    rows.copy_from_slice(column);
    #[cfg(verus_keep_ghost)]
    proof! { assert(rows@ =~= column@); }
    let word = pivot / 64;
    let mask = 1u64 << (pivot % 64);
    rows[word] &= !mask;
    #[cfg(verus_keep_ghost)]
    proof! { excluded(column@, rows@, pivot as int); }
    !empty_tail(rows, 0)
}
