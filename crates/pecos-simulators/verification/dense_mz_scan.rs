// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Run with `kani crates/pecos-simulators/verification/dense_mz_scan.rs`.
#[path = "../src/dense_stab_variants/mz_scan.rs"]
mod mz_scan;

// Check every prefix of the same arbitrary array. Both the reference
// loop and a bytewise comparison of four u64s can take 32 iterations.
#[kani::proof]
#[kani::unwind(34)]
fn detects_any_stabilizer_x() {
    let words: [u64; 32] = kani::any();
    assert!(!mz_scan::has_x(&[]));

    let mut any = false;
    for i in 0..words.len() {
        if i == words.len() - 1 {
            kani::cover!(!any && words[i] == 1 << 63);
        }
        any |= words[i] != 0;
        assert_eq!(mz_scan::has_x(&words[..=i]), any);
    }
    kani::cover!(!any);
}
