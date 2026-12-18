// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Verus driver for the production Pauli product phase. Run `just verus`.
//! The site table must agree with applying the right factor first. The
//! word proof sums those entries exactly, and the slice proof reduces
//! the sum modulo four over the full zero-padded input.
#![feature(proc_macro_hygiene)]
use vstd::bits::nat_count_ones;
use vstd::prelude::*;

#[path = "../src/pauli/pauli_bitmask/product.rs"]
mod product;

verus! {

// Keep both entry points tied to their full contracts.
fn check_fixed(x: u128, z: u128, u: u128, v: u128) -> (result: u64)
    ensures
        result == phase(x, z, u, v),
{
    product::phase_terms(x, z, u, v)
}

fn check_words(x: &[u64], z: &[u64], u: &[u64], v: &[u64]) -> (result: u8)
    ensures
        result == product_phase(x@, z@, u@, v@) % 4,
{
    product::mul_phase_exponent_words(x, z, u, v)
}

spec fn low(x: u128) -> bool {
    x & 1 != 0
}

// Single-site multiplication table in the convention Y = iXZ.
spec fn local(x: bool, z: bool, u: bool, v: bool) -> nat {
    if (!x && !z) || (!u && !v) || (x == u && z == v) {
        0
    } else if (x && !z && u && v) || (x && z && !u && v) || (!x && z && u && !v) {
        1
    } else {
        3
    }
}

// On |s>, i^(xz) X^x Z^z flips s by x and contributes xz + 2zs quarter turns.
spec fn action(x: bool, z: bool, s: bool) -> nat {
    (if x && z {
        1nat
    } else {
        0nat
    }) + (if z && s {
        2nat
    } else {
        0nat
    })
}

// Check the sign convention and the XOR label against sequential application.
proof fn local_product(x: bool, z: bool, u: bool, v: bool, s: bool)
    ensures
        ((s != u) != x) == (s != (x != u)),
        (action(u, v, s) + action(x, z, s != u)) % 4 == (local(x, z, u, v) + action(
            x != u,
            z != v,
            s,
        )) % 4,
{
}

spec fn phase(x: u128, z: u128, u: u128, v: u128) -> nat
    decreases (x as nat) + (z as nat) + (u as nat) + (v as nat),
{
    if x == 0 && z == 0 && u == 0 && v == 0 {
        0
    } else {
        local(low(x), low(z), low(u), low(v)) + phase(x / 2, z / 2, u / 2, v / 2)
    }
}

proof fn pop_step(x: u128)
    ensures
        x.count_ones() == (if low(x) {
            1int
        } else {
            0int
        }) + (x / 2).count_ones() as int,
{
    assert((x & 1) == x % 2) by (bit_vector);
    vstd::bits::lemma_unsigned_int_max_is_pow2_minus_1();
    vstd::bits::lemma_nat_count_ones_bound(x as nat, 128);
    vstd::bits::lemma_nat_count_ones_bound((x / 2) as nat, 128);
    assert(x.count_ones() == nat_count_ones(x as nat));
    assert((x / 2).count_ones() == nat_count_ones((x / 2) as nat));
    reveal_with_fuel(nat_count_ones, 2);
}

spec fn anti(x: u128, z: u128, u: u128, v: u128) -> u128 {
    (x & v) ^ (z & u)
}

spec fn negative(x: u128, z: u128, u: u128, v: u128) -> u128 {
    anti(x, z, u, v) & ((x & v) ^ (x & z) ^ (u & v))
}

// AND and XOR act independently on the low bit and on the remaining bits.
proof fn split(x: u128, y: u128)
    ensures
        (x & y) / 2 == ((x / 2) & (y / 2)),
        (x ^ y) / 2 == ((x / 2) ^ (y / 2)),
        low(x & y) == (low(x) && low(y)),
        low(x ^ y) == (low(x) != low(y)),
{
    assert((x & y) / 2 == ((x / 2) & (y / 2))) by (bit_vector);
    assert((x ^ y) / 2 == ((x / 2) ^ (y / 2))) by (bit_vector);
    assert(((x & y) & 1 != 0) == ((x & 1 != 0) && (y & 1 != 0))) by (bit_vector);
    assert(((x ^ y) & 1 != 0) == ((x & 1 != 0) != (y & 1 != 0))) by (bit_vector);
}

proof fn phase_correct(x: u128, z: u128, u: u128, v: u128)
    ensures
        phase(x, z, u, v) == anti(x, z, u, v).count_ones() + 2 * negative(x, z, u, v).count_ones(),
    decreases (x as nat) + (z as nat) + (u as nat) + (v as nat),
{
    split(x, v);
    split(z, u);
    split(x, z);
    split(u, v);
    split(x & v, z & u);
    split(x & v, x & z);
    split((x & v) ^ (x & z), u & v);
    split(anti(x, z, u, v), (x & v) ^ (x & z) ^ (u & v));
    let a = anti(x, z, u, v);
    let b = negative(x, z, u, v);
    if x == 0 && z == 0 && u == 0 && v == 0 {
        assert(a == 0 && b == 0);
    } else {
        phase_correct(x / 2, z / 2, u / 2, v / 2);
        pop_step(a);
        pop_step(b);
        assert(local(low(x), low(z), low(u), low(v)) == (if low(a) {
            1int
        } else {
            0int
        }) + (if low(b) {
            2int
        } else {
            0int
        }));
    }
}

proof fn identity(x: u128, z: u128, u: u128, v: u128)
    requires
        (x == 0 && z == 0) || (u == 0 && v == 0),
    ensures
        phase(x, z, u, v) == 0,
    decreases x as nat + z as nat + u as nat + v as nat,
{
    assert(!low(0u128)) by (compute);
    if x != 0 || z != 0 || u != 0 || v != 0 {
        identity(x / 2, z / 2, u / 2, v / 2);
    }
}

spec fn padded(a: Seq<u64>, i: int) -> u128 {
    if 0 <= i < a.len() {
        a[i] as u128
    } else {
        0
    }
}

spec fn prefix(x: Seq<u64>, z: Seq<u64>, u: Seq<u64>, v: Seq<u64>, n: nat) -> nat
    decreases n,
{
    if n == 0 {
        0
    } else {
        prefix(x, z, u, v, (n - 1) as nat) + phase(
            padded(x, n - 1),
            padded(z, n - 1),
            padded(u, n - 1),
            padded(v, n - 1),
        )
    }
}

spec fn width(x: Seq<u64>, z: Seq<u64>, u: Seq<u64>, v: Seq<u64>) -> nat {
    vstd::math::max(
        vstd::math::max(x.len() as int, z.len() as int),
        vstd::math::max(u.len() as int, v.len() as int),
    ) as nat
}

spec fn product_phase(x: Seq<u64>, z: Seq<u64>, u: Seq<u64>, v: Seq<u64>) -> nat {
    prefix(x, z, u, v, width(x, z, u, v))
}

// The shorter operand can end even when the longer one has set bits left.
proof fn stopped(x: Seq<u64>, z: Seq<u64>, u: Seq<u64>, v: Seq<u64>, end: nat, n: nat)
    requires
        end <= n,
        (end >= x.len() && end >= z.len()) || (end >= u.len() && end >= v.len()),
    ensures
        prefix(x, z, u, v, end) == prefix(x, z, u, v, n),
    decreases n,
{
    if end < n {
        stopped(x, z, u, v, end, (n - 1) as nat);
        identity(padded(x, n - 1), padded(z, n - 1), padded(u, n - 1), padded(v, n - 1));
    }
}

} // verus!
