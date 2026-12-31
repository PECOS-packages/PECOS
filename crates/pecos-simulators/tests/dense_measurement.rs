// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Branch-conditioned readout with an analytic oracle for both dense layouts.
use pecos_simulators::{DenseStab, DenseStabColOnly, QubitId, StabilizerSimulator};

fn check_ghz<S: StabilizerSimulator>() {
    for [a, b, c] in [
        [0, 1, 2],
        [0, 63, 64],
        [64, 0, 63],
        [127, 128, 0],
        [0, 255, 256],
    ] {
        let mut ghz = S::with_seed(1 + a.max(b).max(c), 42);
        let (qa, qb, qc) = (QubitId(a), QubitId(b), QubitId(c));
        ghz.h(&[qa]).cx(&[(qa, qb)]).cx(&[(qa, qc)]).h(&[qa]);

        // X measurement of a leaves (|00> + (-1)^m |11>)/sqrt(2).
        // The relative sign is invisible in Z. In X the parity must be m.
        for m in [false, true] {
            let mut pair = ghz.clone();
            let first = pair.mz_forced(a, m);
            assert!(
                !first.is_deterministic && first.outcome == m,
                "a={a}, m={m}"
            );
            pair.h(&[qb, qc]);
            for r in [false, true] {
                let mut branch = pair.clone();
                let second = branch.mz_forced(b, r);
                assert!(
                    !second.is_deterministic && second.outcome == r,
                    "b={b}, m={m}, r={r}"
                );
                // Ask for the impossible outcome to exclude a spurious random result.
                let last = branch.mz_forced(c, !(m ^ r));
                assert!(
                    last.is_deterministic && last.outcome == (m ^ r),
                    "c={c}, m={m}, r={r}"
                );
            }
        }
    }
}

#[test]
fn dense_ghz_branch_parity() {
    check_ghz::<DenseStab>();
}

#[test]
fn column_only_ghz_branch_parity() {
    check_ghz::<DenseStabColOnly>();
}
