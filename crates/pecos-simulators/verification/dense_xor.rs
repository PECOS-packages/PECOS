// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Exercise the optimized native code generated for the verified row XOR.
//! This standalone test needs only rustc. See .github/workflows/verus.yml.
#[path = "../src/dense_stab/xor.rs"]
mod xor;

#[test]
fn blocks_offsets_and_tails() {
    for n in 0..=257 {
        for (a, b) in [(0, 1), (1, 0), (2, 3)] {
            // Leave guard words around the destination and vary the alignment
            // of both slices independently of the loop trip count.
            let mut dst: Vec<_> = (0..n + 8)
                .map(|i| (i as u64 + 1).wrapping_mul(0xf0da_6e74_231b_911f))
                .collect();
            let src: Vec<_> = (0..n + 8)
                .map(|i| (i as u64 + 3).wrapping_mul(0x6288_3a07_9b42_2bb1))
                .collect();
            let mut expected = dst.clone();
            for i in 0..n {
                expected[a + i] ^= src[b + i];
            }
            xor::row(&mut dst[a..a + n], &src[b..b + n]);
            assert_eq!(dst, expected, "width {n}, offsets {a} and {b}");
        }
    }
}
