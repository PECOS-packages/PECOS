// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;

/// Count X and Z positions separately, including two contributions for Y.
#[inline]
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

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires start <= column.len(),
    ensures result == (forall|j:int| start <= j < column@.len() ==> #[trigger] column@[j] == 0)
))]
fn empty_tail(column: &[u64], start: usize) -> bool {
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
    ensures chosen(n as int, qubit as int, x@, z@, result as int)
))]
pub(super) fn select(n: usize, width: usize, qubit: usize, x: &[u64], z: &[u64]) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! { layout(n, width, qubit, x.len()); empty_mask(); }
    let base = qubit * width;
    let candidates = &x[base..base + width];
    let mut best = usize::MAX;
    let mut pivot = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            candidates@ == column(x@, n as int, qubit as int),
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
            let score = row_cost(n, width, row, x, z);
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
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        pivot < n, stride == (n+63)/64,
        stab.len() == old(dual).len() == n*stride,
    ensures
        copied(stab@, old(dual)@, final(dual)@, n as int, pivot as int, n as int),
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
            sites@ == positions(stab@, n as int, pivot as int, q as int)
    ))]
    for q in 0..n {
        #[cfg(verus_keep_ghost)]
        proof! { access(q, n as int, stride, word); }
        let i = q * stride + word;
        let bits = stab[i] & mask;
        let next = (dual[i] & !mask) | bits;
        #[cfg(verus_keep_ghost)]
        proof! {
            read(stab[i as int], (pivot % 64) as u32);
            copy_bits(stab[i as int], dual[i as int], (pivot % 64) as u32, next);
            copy_step(stab@, old(dual)@, dual@, dual@.update(i as int, next), n as int, pivot as int, q as int);
        }
        dual[i] = next;
        if bits != 0 {
            sites.push(q);
        }
    }
}

/// The paired destabilizer already holds the pivot. Exclude it from
/// the rows that will be multiplied by that pivot.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires pivot / 64 < column@.len(),
    ensures
        result@.len() == column@.len(),
        forall|i:int| 0 <= i < 64*column@.len() ==>
            #[trigger] selected(result@, i) == (i != pivot && selected(column@, i))
))]
pub(super) fn other_rows(column: &[u64], pivot: usize) -> Vec<u64> {
    let mut rows = Vec::with_capacity(column.len());
    rows.extend_from_slice(column);
    #[cfg(verus_keep_ghost)]
    proof! { assert(rows@ =~= column@); }
    let word = pivot / 64;
    let mask = 1u64 << (pivot % 64);
    rows[word] &= !mask;
    #[cfg(verus_keep_ghost)]
    proof! { excluded(column@, rows@, pivot as int); }
    rows
}
