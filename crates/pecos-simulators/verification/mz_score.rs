// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Count the packed row in the dual layout using the same X-plus-Z
//! cost and tie rule as column-only selection.
use super::*;

verus! {

pub(super) open spec fn limit(n: int, k: int) -> int {
    if k < n { k } else { n }
}

pub(super) proof fn lanes(x: Seq<u64>, z: Seq<u64>, rx: Seq<u64>, rz: Seq<u64>,
    n: int, i: int, j: int, k: u32)
    requires
        transposed(n, rx, x), transposed(n, rz, z),
        0 <= i < n, 0 <= j < width(n), k < 64,
    ensures ({
        let idx = i * width(n) + j;
        cost(x, z, n, i, limit(n, 64 * j + k)) + (rx[idx] >> k).count_ones()
            + (rz[idx] >> k).count_ones() == cost(x, z, n, i, limit(n, 64 * j + 64))
    }),
    decreases 64 - k,
{
    let idx = i * width(n) + j;
    let a = rx[idx];
    let b = rz[idx];
    let q = 64 * j + k;
    crate::count_step(a >> k);
    crate::count_step(b >> k);
    assert(((a >> k) % 2 == 1) == bit(a, k)) by (bit_vector);
    assert(((b >> k) % 2 == 1) == bit(b, k)) by (bit_vector);
    assert(bit(a, k) == (q < n && entry(x, n, q, i)));
    assert(bit(b, k) == (q < n && entry(z, n, q, i)));
    if k == 63 {
        assert((a >> 63u32) / 2 == 0 && (b >> 63u32) / 2 == 0) by (bit_vector);
        crate::count_step(0);
    } else {
        assert((a >> k) / 2 == a >> add(k, 1u32) && (b >> k) / 2 == b >> add(k, 1u32))
            by (bit_vector) requires k < 63;
        lanes(x, z, rx, rz, n, i, j, (k + 1) as u32);
    }
}

} // verus!
