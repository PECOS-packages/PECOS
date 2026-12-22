// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0
//! Check both storage updates for a packed Hadamard batch.
use super::bit;
use vstd::prelude::*;

#[path = "../src/dense_stab/h.rs"]
mod h;

verus! {

proof fn toggle_bit(mask: u64, lane: u32)
    requires
        lane < 64,
    ensures
        forall|k: u32|
            k < 64 ==> #[trigger] bit(mask ^ (1u64 << lane), k) == (bit(mask, k) != (k == lane)),
{
    assert forall|k: u32| k < 64 implies #[trigger] bit(mask ^ (1u64 << lane), k) == (bit(mask, k)
        != (k == lane)) by {
        assert((((mask ^ (1u64 << lane)) >> k) & 1 != 0) == ((((mask >> k) & 1) != 0) != (k
            == lane))) by (bit_vector)
            requires
                k < 64,
                lane < 64,
        ;
    }
}

spec fn exchanged(x: Seq<u64>, z: Seq<u64>, after: Seq<u64>, base: int, done: int) -> bool {
    &&& after.len() == x.len()
    &&& forall|j: int|
        0 <= j < x.len() ==> #[trigger] after[j] == (if base <= j < base + done {
            z[j]
        } else {
            x[j]
        })
}

spec fn signed(
    x: Seq<u64>,
    z: Seq<u64>,
    before: Seq<u64>,
    after: Seq<u64>,
    base: int,
    done: int,
) -> bool {
    &&& after.len() == before.len()
    &&& forall|j: int|
        0 <= j < before.len() ==> #[trigger] after[j] == (if j < done {
            before[j] ^ (x[base + j] & z[base + j])
        } else {
            before[j]
        })
}

// Specify the selected bits from the other plane, not the kernel's XOR swap.
spec fn swapped(
    x: Seq<u64>,
    z: Seq<u64>,
    after: Seq<u64>,
    n: usize,
    width: usize,
    word: usize,
    mask: u64,
    done: int,
) -> bool {
    &&& after.len() == x.len()
    &&& forall|r: int, j: int|
        0 <= r < n && 0 <= j < width ==> #[trigger] after[r * width + j] == (if r < done && j
            == word {
            (x[r * width + j] & !mask) | (z[r * width + j] & mask)
        } else {
            x[r * width + j]
        })
}

proof fn row_slot(g: usize, n: usize, w: usize, word: usize)
    requires
        g < n,
        word < w,
    ensures
        g * w + word < n * w,
        forall|r: int, j: int|
            0 <= r < n && 0 <= j < w && #[trigger] (r * w + j) == g * w + word ==> r == g && j
                == word,
{
    assert(g * w + word < n * w) by (nonlinear_arith)
        requires
            g < n,
            word < w,
    ;
    assert forall|r: int, j: int|
        0 <= r < n && 0 <= j < w && #[trigger] (r * w + j) == g * w + word implies r == g && j
        == word by {
        assert(r == g) by (nonlinear_arith)
            requires
                0 <= j < w,
                word < w,
                r * w + j == g * w + word,
        ;
    }
}

proof fn exchange(a: u64, b: u64, mask: u64)
    ensures
        a ^ ((a ^ b) & mask) == (a & !mask) | (b & mask),
        b ^ ((a ^ b) & mask) == (b & !mask) | (a & mask),
{
    assert(a ^ ((a ^ b) & mask) == (a & !mask) | (b & mask)) by (bit_vector);
    assert(b ^ ((a ^ b) & mask) == (b & !mask) | (a & mask)) by (bit_vector);
}

// For any generator, relate one H target to the local Pauli rule.
// The mask contract and the row postcondition above also cover arbitrary
// combinations of target bits. Grouping IDs is tested through DenseStab.
fn check_site(
    rx: &mut [u64],
    rz: &mut [u64],
    cx: &mut [u64],
    cz: &mut [u64],
    minus: &mut [u64],
    n: usize,
    q: usize,
    g: usize,
)
    requires
        q < n,
        g < n,
        old(minus)@.len() == (n + 63) / 64,
        old(rx)@.len() == old(rz)@.len() == old(cx)@.len() == old(cz)@.len() == n * old(
            minus,
        )@.len(),
        site(old(rx)@, n, g, q) == site(old(cx)@, n, q, g),
        site(old(rz)@, n, g, q) == site(old(cz)@, n, q, g),
    ensures
        site(final(rx)@, n, g, q) == site(final(cx)@, n, q, g),
        site(final(cx)@, n, q, g) == site(old(rz)@, n, g, q),
        site(final(rz)@, n, g, q) == site(final(cz)@, n, q, g),
        site(final(cz)@, n, q, g) == site(old(rx)@, n, g, q),
        bit(final(minus)@[g as int / 64], (g % 64) as u32) == (bit(
            old(minus)@[g as int / 64],
            (g % 64) as u32,
        ) != (site(old(rx)@, n, g, q) && site(old(rz)@, n, g, q))),
{
    let w = minus.len();
    let mask = h::toggle(0, q);
    proof {
        assert(q * w + w <= n * w) by (nonlinear_arith)
            requires
                q < n,
        ;
    }
    h::column(cx, cz, minus, q);
    unsafe {
        h::rows(rx, rz, n, w, q / 64, mask);
    }
    proof {
        let lane = (q % 64) as u32;
        assert(((0u64 >> lane) & 1) == 0) by (bit_vector);
        assert(bit(mask, lane));
        selected(old(rx)@[g * w + q / 64], old(rz)@[g * w + q / 64], mask, lane);
        selected(old(rz)@[g * w + q / 64], old(rx)@[g * w + q / 64], mask, lane);
        let a = old(cx)@[q * w + g / 64];
        let b = old(cz)@[q * w + g / 64];
        let k = (g % 64) as u32;
        super::xor_bit(old(minus)@[g as int / 64], a & b, k);
        assert((((a & b) >> k) & 1 != 0) == (((a >> k) & 1 != 0) && ((b >> k) & 1 != 0)))
            by (bit_vector);
    }
}

spec fn site(plane: Seq<u64>, n: usize, r: usize, q: usize) -> bool {
    bit(plane[r * ((n + 63) / 64) + q / 64], (q % 64) as u32)
}

proof fn selected(a: u64, b: u64, mask: u64, k: u32)
    requires
        k < 64,
        bit(mask, k),
    ensures
        bit((a & !mask) | (b & mask), k) == bit(b, k),
{
    assert(((((a & !mask) | (b & mask)) >> k) & 1) == ((b >> k) & 1)) by (bit_vector)
        requires
            ((mask >> k) & 1) != 0,
    ;
}

} // verus!
