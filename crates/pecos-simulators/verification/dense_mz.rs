// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Single-generator selection for deterministic Z measurement.
#![feature(proc_macro_hygiene)]
use vstd::prelude::*;

#[path = "../src/dense_stab_variants/mz.rs"]
mod mz;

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

} // verus!
