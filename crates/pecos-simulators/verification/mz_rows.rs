// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Deterministic Z measurement using the row view of the tableau.
use crate::set_bits::{bit, clear_lowest};
use crate::{count_step, finish, phase, scalar, scalar_counts};
use vstd::prelude::*;

#[path = "../src/dense_stab/fixed.rs"]
mod fixed;
#[path = "mz_layouts.rs"]
pub(super) mod layouts;

verus! {

// Every selected lane addresses a full row. No padded lane may be selected.
spec fn fits(
    selected: Seq<u64>,
    signs: Seq<u64>,
    imag: Seq<u64>,
    x: Seq<u64>,
    z: Seq<u64>,
) -> bool {
    let width = selected.len() as int;
    &&& width == signs.len() == imag.len()
    &&& 64 * width <= usize::MAX
    &&& x.len() == z.len()
    &&& forall|w: int, lane: u32|
        0 <= w < width && lane < 64 && #[trigger] bit(selected[w], lane) ==> (64 * w + lane) * width
            + width <= x.len()
}

// Count every crossing separately, before any X bit of that row is added.
spec fn crossings(z: Seq<u64>, base: int, basis: Seq<u64>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        crossings(z, base, basis, n - 1) + (z[base + n - 1] & basis[n - 1]).count_ones()
    }
}

spec fn updated(x: Seq<u64>, base: int, basis: Seq<u64>, n: int) -> Seq<u64> {
    Seq::new(
        basis.len(),
        |j: int|
            if j < n {
                basis[j] ^ x[base + j]
            } else {
                basis[j]
            },
    )
}

pub(super) struct State {
    pub(super) basis: Seq<u64>,
    pub(super) phase: int,
}

spec fn act(x: Seq<u64>, z: Seq<u64>, base: int, s: State) -> State {
    let width = s.basis.len() as int;
    State {
        basis: updated(x, base, s.basis, width),
        phase: (s.phase + 2 * crossings(z, base, s.basis, width)) % 4,
    }
}

spec fn block(x: Seq<u64>, z: Seq<u64>, w: int, mask: u64, s: State) -> State
    decreases mask,
    via progress
{
    if mask == 0 {
        s
    } else {
        let lane = mask.trailing_zeros();
        let base = (64 * w + lane) * s.basis.len();
        block(x, z, w, mask ^ (1u64 << lane), act(x, z, base, s))
    }
}

#[verifier::decreases_by]
proof fn progress(x: Seq<u64>, z: Seq<u64>, w: int, mask: u64, s: State) {
    if mask != 0 {
        clear_lowest(mask, mask.trailing_zeros());
    }
}

// Use the same per-lane scalar phases as the column-only model.
pub(super) closed spec fn product(
    m: Seq<u64>,
    signs: Seq<u64>,
    imag: Seq<u64>,
    x: Seq<u64>,
    z: Seq<u64>,
    n: int,
) -> State
    decreases n,
{
    if n <= 0 {
        State { basis: Seq::new(m.len(), |i: int| 0u64), phase: 0 }
    } else {
        let w = n - 1;
        let s = product(m, signs, imag, x, z, w);
        let next = State { basis: s.basis, phase: (s.phase + scalar(m[w], signs[w], imag[w])) % 4 };
        block(x, z, w, m[w], next)
    }
}

spec fn odd(x: u64) -> bool {
    x.count_ones() % 2 == 1
}

spec fn packed(basis: Seq<u64>, folded: u64, count: usize) -> State {
    State { basis, phase: phase(odd(folded), count as int) }
}

// Counting after XOR preserves parity even if equal lanes cancel.
proof fn fold(x: u64, y: u64)
    ensures
        odd(x ^ y) == (odd(x) != odd(y)),
    decreases (x as int) + (y as int),
{
    count_step(x);
    count_step(y);
    count_step(x ^ y);
    if x != 0 || y != 0 {
        assert((x ^ y) / 2 == ((x / 2) ^ (y / 2))) by (bit_vector);
        assert(((x ^ y) % 2 == 1) == ((x % 2 == 1) != (y % 2 == 1))) by (bit_vector);
        fold(x / 2, y / 2);
    } else {
        assert(0u64 ^ 0u64 == 0) by (bit_vector);
    }
}

proof fn factors(m: u64, signs: u64, imag: u64, f: u64, c: usize)
    ensures
        (m & imag).count_ones() <= 64,
        phase(odd(f ^ (m & signs)), c + (m & imag).count_ones()) == (phase(odd(f), c as int)
            + scalar(m, signs, imag)) % 4,
{
    fold(f, m & signs);
    scalar_counts(m, signs, imag);
}

} // verus!
