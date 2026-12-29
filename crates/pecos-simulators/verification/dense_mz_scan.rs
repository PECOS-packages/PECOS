// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Run with `kani crates/pecos-simulators/verification/dense_mz_scan.rs`.
#[allow(
    unexpected_cfgs,
    reason = "Standalone Kani lacks Cargo's verus_keep_ghost declaration"
)]
#[path = "../src/dense_stab_variants/mz_scan.rs"]
mod mz_scan;

// Check every prefix of the same arbitrary array, including a single
// high bit in the last word. The reference loop takes 32 iterations.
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

// Compare each possible column against a scalar reference. The adjacent
// columns and the two X planes vary independently.
#[kani::proof]
#[kani::unwind(10)]
fn dispatches_on_the_requested_column() {
    let sx: [u64; 24] = kani::any();
    let dx: [u64; 24] = kani::any();
    let q: usize = kani::any();
    kani::assume(q < 3);
    let mut any = false;
    for i in 0..8 {
        any |= sx[q * 8 + i] != 0;
    }
    let selected = mz_scan::fixed_mask(&sx, &dx, 8, q);
    assert_eq!(selected.is_none(), any);
    if let Some(mask) = selected {
        assert_eq!(mask.len(), 8);
        for i in 0..8 {
            assert_eq!(mask[i], dx[q * 8 + i]);
        }
        kani::cover!(q == 1 && sx[7] != 0 && sx[16] != 0 && mask[7] != 0);
    }
    kani::cover!(q == 2 && any);
}
