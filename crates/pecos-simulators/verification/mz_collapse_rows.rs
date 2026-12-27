// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Relate the packed row updates in the dual layout to signed collapse.
//! The production kernel establishes these word updates in mz_dual.rs.
use super::*;

verus! {

pub(super) open spec fn plane(a: State, dual: bool, z: bool) -> Seq<u64> {
    if z { group(a, dual).z } else { group(a, dual).x }
}

// Each word uses the *old* stabilizer pivot. Copy it to the paired
// destabilizer, install Z in its place and XOR it into the other selected rows.
pub(super) open spec fn row_words(a: State, q: int, p: int, dual: bool, z: bool,
    old: Seq<u64>, source: Seq<u64>, next: Seq<u64>) -> bool {
    let w = width(a.n);
    &&& next.len() == old.len()
    &&& forall|i: int, j: int| 0 <= i < a.n && 0 <= j < w ==> {
        let r = source[p * w + j];
        let x = old[i * w + j];
        #[trigger] next[i * w + j] == if i == p {
            if dual { r } else if z && j == q / 64 { 1u64 << (q % 64) as u32 } else { 0u64 }
        } else if entry(group(a, dual).x, a.n, q, i) { x ^ r } else { x }
    }
}

// Applies to each of SX, SZ, DX and DZ. Unlike the live-site label
// equality, the transpose also requires all unused row bits to stay zero.
pub(super) proof fn preserve_view(a: State, b: State, q: int, p: int, outcome: bool, dual: bool, z: bool,
    old: Seq<u64>, source: Seq<u64>, next: Seq<u64>)
    requires
        sound(a), pivot(tableau(a), q, p),
        collapsed(a, b, q, p, outcome),
        transposed(a.n, old, plane(a, dual, z)),
        transposed(a.n, source, plane(a, false, z)),
        row_words(a, q, p, dual, z, old, source, next),
    ensures
        transposed(b.n, next, plane(b, dual, z)),
{
    let n = a.n;
    let w = width(n);
    let t = tableau(a);
    assert forall|i: int, j: int, k: u32| 0 <= i < n && 0 <= j < w && k < 64 implies
        #[trigger] bit(next[i * w + j], k) ==
            (64 * j + k < n && entry(plane(b, dual, z), n, 64 * j + k, i)) by {
        let x = old[i * w + j];
        let r = source[p * w + j];
        let site = 64 * j + k;
        let lane = (q % 64) as u32;
        assert(bit(x, k) == (site < n && entry(plane(a, dual, z), n, site, i)));
        assert(bit(r, k) == (site < n && entry(plane(a, false, z), n, site, p)));
        if i == p && !dual {
            empty_mask();
            assert(bit(1u64 << lane, k) == (lane == k)) by (bit_vector)
                requires lane < 64, k < 64;
            assert((site == q) == (j == q / 64 && lane == k));
        } else {
            assert(bit(x ^ r, k) == (bit(x, k) != bit(r, k))) by (bit_vector);
        }
        if site < n {
            let before = row(t, i, dual);
            let pivot_row = row(t, p, false);
            let after = row(tableau(b), i, dual);
            assert(after == next_row(t, q, p, i, dual));
            assert(before[q].x == entry(group(a, dual).x, n, q, i));
            assert(bit(x, k) == if z { before[site].z } else { before[site].x });
            assert(bit(r, k) == if z { pivot_row[site].z } else { pivot_row[site].x });
            assert(entry(plane(b, dual, z), n, site, i) ==
                if z { after[site].z } else { after[site].x });
        }
    }
}

// The row-based deterministic product and the column shortcut agree on
// the next readout. Only the two stabilizer row planes are used here.
pub(super) fn check_dual_repeat(
    Ghost(a): Ghost<State>, Ghost(b): Ghost<State>, Ghost(p): Ghost<int>,
    Ghost(old_x): Ghost<Seq<u64>>, Ghost(old_z): Ghost<Seq<u64>>,
    n: usize, q: usize, outcome: bool, m: &[u64], signs: &[u64], imag: &[u64],
    x: &[u64], z: &[u64], rx: &[u64], rz: &[u64], scratch: &mut [u64],
) -> (repeat: bool)
    requires
        a.n == n, sound(a), pivot(tableau(a), q as int, p),
        collapsed(a, b, q as int, p, outcome),
        transposed(a.n, old_x, a.s.x), transposed(a.n, old_z, a.s.z),
        row_words(a, q as int, p, false, false, old_x, old_x, rx@),
        row_words(a, q as int, p, false, true, old_z, old_z, rz@),
        m@ == column(b.d.x, b.n, q as int),
        signs@ == b.s.minus, imag@ == b.s.imag, x@ == b.s.x, z@ == b.s.z,
        old(scratch)@ == Seq::new(m@.len(), |j: int| 0u64),
    ensures
        final(scratch).len() == old(scratch).len(),
        repeat == outcome,
        transposed(b.n, rx@, b.s.x), transposed(b.n, rz@, b.s.z),
{
    proof {
        preserve(a, b, q as int, p, outcome);
        preserve_view(a, b, q as int, p, outcome, false, false, old_x, old_x, rx@);
        preserve_view(a, b, q as int, p, outcome, false, true, old_z, old_z, rz@);
        packed_steps::repeat_sign(b, q as int, p, outcome);
    }
    check_layouts(Ghost(tableau(b)), q, n, m, signs, imag, x, z, rx, rz, scratch)
}

} // verus!
