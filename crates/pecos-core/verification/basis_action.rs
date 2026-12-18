// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Verus driver for the production word-backed basis phase. Run `just verus`.
//!
//! The loop invariants connect the Rust accumulators to `ys` and `signs`.
//! `agreement` relates these to the one-qubit action table over an arbitrary
//! prefix. Taking the Z length suffices because sites with Z clear have
//! zero phase. Kani separately checks both outputs of the public operation
//! for u128 and for Vec inputs of up to two words per plane.
#![feature(proc_macro_hygiene)]
use vstd::bits::nat_count_ones;
use vstd::prelude::*;

#[path = "../src/pauli/pauli_bitmask/basis.rs"]
mod basis;

verus! {

// Require the production helper to expose the complete phase contract.
// Without this call the model can still verify if the helper loses its annotation.
fn check_basis_phase_contract(x: &[u64], z: &[u64], state: &[u64]) -> (result: u8)
    ensures
        result == phases(x@, z@, state@, z@.len()) % 4,
{
    basis::basis_state_phase_exponent_words(x, z, state)
}

spec fn low(x: u64) -> bool {
    x & 1 != 0
}

proof fn popcount_step(x: u64)
    ensures
        x.count_ones() == (if low(x) {
            1int
        } else {
            0int
        }) + (x / 2).count_ones() as int,
{
    assert((x & 1) == x % 2) by (bit_vector);
    vstd::bits::lemma_unsigned_int_max_is_pow2_minus_1();
    vstd::bits::lemma_nat_count_ones_bound(x as nat, 64);
    vstd::bits::lemma_nat_count_ones_bound((x / 2) as nat, 64);
    assert(x.count_ones() == nat_count_ones(x as nat));
    assert((x / 2).count_ones() == nat_count_ones((x / 2) as nat));
    reveal_with_fuel(nat_count_ones, 2);
}

// Quarter turns for I and X are zero. Y contributes 1 on zero and 3 on one.
// A pure Z contributes 2 on one.
#[verifier::opaque]
spec fn action(x: u64, z: u64, r: u64) -> nat
    decreases x as nat + z as nat + r as nat,
{
    if x == 0 && z == 0 && r == 0 {
        0
    } else {
        let single = if !low(z) {
            0nat
        } else if low(x) {
            if low(r) {
                3nat
            } else {
                1nat
            }
        } else if low(r) {
            2nat
        } else {
            0nat
        };
        single + action(x / 2, z / 2, r / 2)
    }
}

// Induct over bits, carrying an arbitrary XOR accumulator from earlier words.
// Some SMT seeds exhaust the default budget for this induction.
#[verifier::rlimit(20)]
proof fn word(x: u64, z: u64, r: u64, acc: u64)
    ensures
        ((x & z).count_ones() as int + 2 * (acc ^ (r & z)).count_ones() as int) % 4 == (action(
            x,
            z,
            r,
        ) + 2 * acc.count_ones() as nat) % 4,
    decreases x as nat + z as nat + r as nat + acc as nat,
{
    reveal(action);
    assert((x & z) / 2 == ((x / 2) & (z / 2))) by (bit_vector);
    assert((acc ^ (r & z)) / 2 == ((acc / 2) ^ ((r / 2) & (z / 2)))) by (bit_vector);
    assert(((x & z) & 1 != 0) == ((x & 1 != 0) && (z & 1 != 0))) by (bit_vector);
    assert(((acc ^ (r & z)) & 1 != 0) == ((acc & 1 != 0) != ((r & 1 != 0) && (z & 1 != 0))))
        by (bit_vector);
    if x == 0 && z == 0 && r == 0 {
        assert((acc ^ (0u64 & 0u64)) == acc) by (bit_vector);
        assert(0u64.count_ones() == 0) by (compute);
    } else {
        word(x / 2, z / 2, r / 2, acc / 2);
        popcount_step(x & z);
        popcount_step(acc ^ (r & z));
        popcount_step(acc);
    }
}

spec fn padded(a: Seq<u64>, i: int) -> u64 {
    if 0 <= i < a.len() {
        a[i]
    } else {
        0
    }
}

spec fn phases(x: Seq<u64>, z: Seq<u64>, r: Seq<u64>, n: nat) -> nat
    decreases n,
{
    if n == 0 {
        0
    } else {
        phases(x, z, r, (n - 1) as nat) + action(
            padded(x, n - 1),
            padded(z, n - 1),
            padded(r, n - 1),
        )
    }
}

// Each intersection stops at the shorter plane.
spec fn ys(x: Seq<u64>, z: Seq<u64>, n: nat) -> nat
    decreases n,
{
    if n == 0 {
        0
    } else {
        let prev = ys(x, z, (n - 1) as nat);
        if n <= x.len() && n <= z.len() {
            (prev + (x[n - 1] & z[n - 1]).count_ones() as nat) % 4
        } else {
            prev
        }
    }
}

spec fn signs(r: Seq<u64>, z: Seq<u64>, n: nat) -> u64
    decreases n,
{
    if n == 0 {
        0
    } else {
        let prev = signs(r, z, (n - 1) as nat);
        if n <= r.len() && n <= z.len() {
            prev ^ (r[n - 1] & z[n - 1])
        } else {
            prev
        }
    }
}

// After the shorter input ends, extra zero-padded words change neither fold.
proof fn stopped(a: Seq<u64>, z: Seq<u64>, n: nat)
    ensures
        n > a.len() ==> ys(a, z, n) == ys(a, z, a.len()),
        n > a.len() ==> signs(a, z, n) == signs(a, z, a.len()),
    decreases n,
{
    if n > a.len() {
        stopped(a, z, (n - 1) as nat);
    }
}

// Separate modular arithmetic from the sequence induction.
#[verifier::rlimit(20)]
proof fn combine(y: nat, s: nat, p: nat, extra: nat, added: nat, next: nat)
    requires
        (y + 2 * s) % 4 == p % 4,
        (extra + 2 * next) % 4 == (added + 2 * s) % 4,
    ensures
        ((y + extra) % 4 + 2 * next) % 4 == (p + added) % 4,
{
}

proof fn agreement(x: Seq<u64>, z: Seq<u64>, r: Seq<u64>, n: nat)
    ensures
        ys(x, z, n) < 4,
        (ys(x, z, n) + 2 * signs(r, z, n).count_ones() as nat) % 4 == phases(x, z, r, n) % 4,
    decreases n,
{
    assert(0u64.count_ones() == 0) by (compute);
    if n > 0 {
        let prev = (n - 1) as nat;
        let a = signs(r, z, prev);
        let xi = padded(x, n - 1);
        let zi = padded(z, n - 1);
        let ri = padded(r, n - 1);
        agreement(x, z, r, prev);
        word(xi, zi, ri, a);
        assert((xi == 0 || zi == 0) ==> (xi & zi) == 0) by (bit_vector);
        assert((ri == 0 || zi == 0) ==> (a ^ (ri & zi)) == a) by (bit_vector);
        assert(signs(r, z, n) == a ^ (ri & zi));
        assert(ys(x, z, n) == (ys(x, z, prev) + (xi & zi).count_ones() as nat) % 4);
        combine(
            ys(x, z, prev),
            a.count_ones() as nat,
            phases(x, z, r, prev),
            (xi & zi).count_ones() as nat,
            action(xi, zi, ri),
            signs(r, z, n).count_ones() as nat,
        );
    }
}

} // verus!
