// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Packed generator masks shared by the CX and measurement proofs.
use vstd::prelude::*;

verus! {

pub(super) open spec fn bit(word: u64, k: u32) -> bool {
    (word >> k) & 1 != 0
}

// The least set bit is the only lane removed by m & (m - 1).
pub(super) proof fn clear_lowest(m: u64, i: u32)
    requires
        m != 0,
        i == m.trailing_zeros(),
    ensures
        i < 64,
        bit(m, i),
        (m & ((m - 1) as u64)) == (m ^ (1u64 << i)),
        (m & ((m - 1) as u64)) < m,
        forall|k: u32| k < 64 ==> #[trigger] bit(m & ((m - 1) as u64), k) == (k != i && bit(m, k)),
{
    assert(i < 64 && (m >> i) & 1 == 1);
    assert(1u64 << i > 0) by (bit_vector)
        requires
            i < 64,
    ;
    let low = m & (((1u64 << i) - 1) as u64);
    if low != 0 {
        let k = low.trailing_zeros();
        assert(k < 64 && (low >> k) & 1 == 1);
        assert(k < i && (m >> k) & 1 == 1) by (bit_vector)
            requires
                i < 64,
                k < 64,
                (low >> k) & 1 == 1,
                low == m & (((1u64 << i) - 1) as u64),
        ;
        assert((m >> k) & 1 == 0);
    }
    assert((m & ((m - 1) as u64)) == (m ^ (1u64 << i))) by (bit_vector)
        requires
            i < 64,
            (m >> i) & 1 == 1,
            (m & (((1u64 << i) - 1) as u64)) == 0,
    ;
    assert((m & ((m - 1) as u64)) < m) by (bit_vector)
        requires
            m != 0,
    ;
    assert forall|k: u32| k < 64 implies #[trigger] bit(m & ((m - 1) as u64), k) == (k != i && bit(
        m,
        k,
    )) by {
        assert((((m ^ (1u64 << i)) >> k) & 1 != 0) == (k != i && (m >> k) & 1 != 0)) by (bit_vector)
            requires
                i < 64,
                k < 64,
                (m >> i) & 1 == 1,
        ;
    }
}

} // verus!
