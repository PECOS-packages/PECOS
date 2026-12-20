// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Generator selection and product phase for deterministic Z measurement.
#![feature(proc_macro_hygiene)]
use vstd::prelude::*;

#[path = "../src/dense_stab_variants/mz.rs"]
mod mz;
mod set_bits;
use set_bits::{bit, clear_lowest};

verus! {

spec fn weight(m: Seq<u64>, n: int) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        weight(m, n - 1) + m[n - 1].count_ones() as nat
    }
}

spec fn negative(m: Seq<u64>, signs: Seq<u64>, n: int) -> bool
    decreases n,
{
    n > 0 && (negative(m, signs, n - 1) || (m[n - 1] & signs[n - 1]) != 0)
}

spec fn single(m: Seq<u64>, signs: Seq<u64>) -> Option<bool> {
    if weight(m, m.len() as int) == 1 {
        Some(negative(m, signs, m.len() as int))
    } else {
        None
    }
}

proof fn monotone(m: Seq<u64>, i: int, j: int)
    requires
        0 <= i <= j <= m.len(),
    ensures
        weight(m, i) <= weight(m, j),
    decreases j - i,
{
    if i < j {
        monotone(m, i, j - 1);
    }
}

proof fn nonempty(bits: u64, sign: u64)
    ensures
        (bits != 0) == (bits.count_ones() > 0),
        bits == 0 ==> (bits & sign) == 0,
    decreases bits,
{
    assert(0u64 & sign == 0) by (bit_vector);
    reveal_with_fuel(vstd::bits::nat_count_ones, 2);
    if bits > 1 {
        nonempty(bits / 2, sign);
    }
}

fn check_single(m: &[u64], signs: &[u64]) -> (result: Option<bool>)
    requires
        m@.len() == signs@.len(),
    ensures
        result == single(m@, signs@),
{
    mz::single_sign(m, signs)
}

// Apply the selected stabilizers to |0...0>. In X-before-Z order, each
// generator acts on the incoming basis label b by a sign (-1)^(z.b),
// followed by b -> b XOR x. Phase is in quarter turns, modulo four.
struct Action {
    basis: Seq<bool>,
    phase: int,
}

spec fn dot(b: Seq<bool>, z: Seq<u64>, width: int, w: int, lane: u32, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        dot(b, z, width, w, lane, n - 1) + if b[n - 1] && bit(z[(n - 1) * width + w], lane) {
            1int
        } else {
            0int
        }
    }
}

spec fn flip(b: Seq<bool>, x: Seq<u64>, width: int, w: int, lane: u32) -> Seq<bool> {
    Seq::new(b.len(), |q: int| b[q] != bit(x[q * width + w], lane))
}

spec fn act(x: Seq<u64>, z: Seq<u64>, width: int, w: int, lane: u32, a: Action) -> Action {
    Action {
        basis: flip(a.basis, x, width, w, lane),
        phase: (a.phase + 2 * dot(a.basis, z, width, w, lane, a.basis.len() as int)) % 4,
    }
}

// Each set lane acts once, in ascending order. The Rust loop uses
// mask & (mask - 1) instead of toggling the selected lane explicitly.
spec fn block(x: Seq<u64>, z: Seq<u64>, width: int, w: int, mask: u64, a: Action) -> Action
    decreases mask,
    via block_progress
{
    if mask == 0 {
        a
    } else {
        let lane = mask.trailing_zeros();
        block(x, z, width, w, mask ^ (1u64 << lane), act(x, z, width, w, lane, a))
    }
}

#[verifier::decreases_by]
proof fn block_progress(x: Seq<u64>, z: Seq<u64>, width: int, w: int, mask: u64, a: Action) {
    if mask != 0 {
        clear_lowest(mask, mask.trailing_zeros());
    }
}

// Scalar phases commute with every factor. Count each selected minus
// as two quarter turns and each selected i as one.
spec fn scalar(m: u64, signs: u64, imag: u64) -> int {
    2 * (m & signs).count_ones() + (m & imag).count_ones() as int
}

spec fn product(
    n: int,
    m: Seq<u64>,
    signs: Seq<u64>,
    imag: Seq<u64>,
    x: Seq<u64>,
    z: Seq<u64>,
    words: int,
) -> Action
    decreases words,
{
    if words <= 0 {
        Action { basis: Seq::new(n as nat, |q: int| false), phase: 0 }
    } else {
        let w = words - 1;
        let a = product(n, m, signs, imag, x, z, w);
        let turns = scalar(m[w], signs[w], imag[w]);
        block(
            x,
            z,
            m.len() as int,
            w,
            m[w],
            Action { basis: a.basis, phase: (a.phase + turns) % 4 },
        )
    }
}

// The implementation stores a minus parity and a count of i factors.
spec fn phase(minus: bool, num_i: int) -> int {
    ((if minus {
        2int
    } else {
        0int
    }) + num_i) % 4
}

spec fn packed(basis: Seq<bool>, minus: bool, num_i: usize) -> Action {
    Action { basis, phase: phase(minus, num_i as int) }
}

proof fn access(q: usize, n: int, width: usize, w: usize)
    requires
        q < n,
        w < width,
        n * width <= usize::MAX,
    ensures
        q * width + w < n * width,
{
    assert(q * width + w < n * width) by (nonlinear_arith)
        requires
            q < n,
            w < width,
    ;
}

proof fn read(word: u64, lane: u32)
    requires
        lane < 64,
    ensures
        (word & (1u64 << lane) != 0) == bit(word, lane),
{
    assert((word & (1u64 << lane) != 0) == ((word >> lane) & 1 != 0)) by (bit_vector)
        requires
            lane < 64,
    ;
}

spec fn shape(
    n: usize,
    m: Seq<u64>,
    signs: Seq<u64>,
    imag: Seq<u64>,
    x: Seq<u64>,
    z: Seq<u64>,
) -> bool {
    &&& signs.len() == m.len() && imag.len() == m.len()
    &&& x.len() == n * m.len() && z.len() == x.len()
    &&& 64 * m.len() <= usize::MAX
}

proof fn add_signs(m: u64, signs: u64, imag: u64, minus: bool, count: usize)
    ensures
        (m & imag).count_ones() <= 64,
        phase(minus != ((m & signs).count_ones() & 1 != 0), count + (m & imag).count_ones()) == (
        phase(minus, count as int) + scalar(m, signs, imag)) % 4,
{
    let k = (m & signs).count_ones();
    assert((k & 1 != 0) == (k % 2 == 1)) by (bit_vector);
}

proof fn finish(minus: bool, count: usize)
    ensures
        (minus != (count & 2 != 0)) == (phase(minus, count as int) >= 2),
{
    assert((count & 2 != 0) == (count % 4 >= 2)) by (bit_vector);
}

// The caller supplies the allocated column planes and a selection whose
// product is signed Z. Only the reality of its phase on |0> is needed
// to turn the high phase bit into the exact exponent.
fn check_product(n: usize, m: &[u64], signs: &[u64], imag: &[u64], x: &[u64], z: &[u64]) -> (result:
    bool)
    requires
        m@.len() == (n + 63) / 64,
        signs@.len() == m@.len(),
        imag@.len() == m@.len(),
        x@.len() == n * m@.len(),
        z@.len() == x@.len(),
        product(n as int, m@, signs@, imag@, x@, z@, m@.len() as int).phase % 2 == 0,
    ensures
        product(n as int, m@, signs@, imag@, x@, z@, m@.len() as int).phase == if result {
            2int
        } else {
            0int
        },
{
    proof {
        if n >= 64 {
            assert(64 * m@.len() <= n * m@.len()) by (nonlinear_arith)
                requires
                    n >= 64,
            ;
            assert(x@.len() == x.len());
        }
    }
    mz::product_sign(n, m, signs, imag, x, z)
}

} // verus!
