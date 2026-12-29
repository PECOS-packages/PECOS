// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Row/column agreement shared by the dense gate and measurement drivers.
use super::set_bits::bit;
use vstd::prelude::*;

verus! {

// Each row is the transpose of the live column bits, extended with zeros.
// Column padding is handled separately by the gate or selection contract.
// A stray padding bit can contribute to a crossing in the last word.
pub(crate) open spec fn transposed(n: int, rows: Seq<u64>, cols: Seq<u64>) -> bool {
    let width = (n + 63) / 64;
    &&& rows.len() == cols.len() == n * width
    &&& forall|i: int, j: int, k: u32|
        0 <= i < n && 0 <= j < width && k < 64 ==>
            #[trigger] bit(rows[i * width + j], k) == (64 * j + k < n &&
                bit(cols[(64 * j + k) * width + i / 64], (i % 64) as u32))
}

} // verus!
