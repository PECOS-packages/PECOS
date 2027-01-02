// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Explicit six-wire complex-amplitude simulation of a noisy extractor.
//! No binary propagation or fault compiler in the reference calculation.
use super::product::{apply, factors};
use super::{EPS, check_ket, fair_bits, prepare};
use num_complex::Complex64;
use pecos_core::Pauli::{I, X, Y, Z};
use pecos_core::{Pauli, PauliString, QuarterPhase, QubitId, RngManageable};
use pecos_simulators::{
    CliffordGateable, DenseStab, StabilizerTableauSimulator, StateVecSoA, SyndromeEffect,
    SyndromeFaults,
};

fn input() -> Vec<Complex64> {
    let mut state = StateVecSoA::new(5);
    prepare(&mut state, [0, 1, 2, 3, 4]);
    state.state()
}

// Two checks, −X0 Y1 Z2 and Z0 Y1 Z2. The ancilla occupies the high
// bit. Each slot inserts the specified physical Pauli after that gate.
fn physical(
    data: &[Complex64],
    wires: [usize; 6],
    b: &SyndromeFaults,
    second: bool,
    reported: bool,
) -> (f64, Vec<Complex64>) {
    let mut v = data.to_vec();
    v.resize(64, Complex64::ZERO);
    for k in 0..=7 {
        match k {
            0 => {}
            1 | 7 => {
                let (lo, hi) = v.split_at_mut(32);
                for (a, c) in lo.iter_mut().zip(hi) {
                    (*a, *c) = ((*a + *c) / 2_f64.sqrt(), (*a - *c) / 2_f64.sqrt());
                }
            }
            2 | 6 if k == 2 || second => {
                let mask = if k == 2 { 4 } else { 1 };
                for (x, amp) in v.iter_mut().enumerate() {
                    if x & 32 != 0 && x & mask != 0 {
                        *amp = -*amp;
                    }
                }
            }
            3 | 5 => {
                for (x, amp) in v.iter_mut().enumerate() {
                    if x & 2 != 0 {
                        *amp *= if k == 3 { -Complex64::I } else { Complex64::I };
                    }
                }
            }
            4 | 6 => {
                let mask = if k == 4 { 2 } else { 1 };
                for x in 32..64 {
                    if x & mask == 0 {
                        v.swap(x, x | mask);
                    }
                }
            }
            _ => unreachable!(),
        }
        if let Some(p) = b.paulis.get(k) {
            v = apply(&v, &wires.map(|q| p.get(q)));
        }
    }
    // Project the physical bit and put the ancilla back into |0⟩.
    let raw = reported ^ !second ^ b.readout_flip;
    let mut result = v[usize::from(raw) * 32..][..32].to_vec();
    let prob = result.iter().map(Complex64::norm_sqr).sum::<f64>();
    if prob > EPS {
        for amp in &mut result {
            *amp /= prob.sqrt();
        }
    }
    (prob, result)
}

fn single(slot: usize, error: PauliString, readout_flip: bool) -> SyndromeFaults {
    let mut paulis = vec![PauliString::identity(); slot];
    paulis.push(error);
    SyndromeFaults {
        paulis,
        readout_flip,
    }
}

#[test]
fn every_gate_boundary_and_correlated_four_wire_pauli_matches_both_branches() {
    let wires = [0, 1, 2, 3, 4];
    let ket = input();
    let check = PauliString::from_paulis_with_phase(QuarterPhase::MinusOne, &[X, Y, Z]);
    let corrections = [PauliString::identity()];
    let mut initial = DenseStab::with_rng(6, fair_bits(0, 1));
    prepare(&mut initial, wires);
    for slot in 0..=7 {
        for code in 0..256 {
            let [x, y, z] = factors(code & 63);
            let a = [I, X, Y, Z][code >> 6];
            let p = PauliString::from_paulis(&[x, y, z, I, I, a]);
            for flip in [false, true] {
                let faults = [vec![single(slot, p.clone(), flip)]];
                let mut seen = [false; 2];
                for tape in [0, 1] {
                    let mut sim = initial.clone();
                    *sim.rng_mut() = fair_bits(tape, 1);
                    let rows = sim
                        .extract_noisy_syndrome_rounds(
                            QubitId(5),
                            std::slice::from_ref(&check),
                            &corrections,
                            &faults,
                        )
                        .unwrap();
                    let bit = &rows[0][0];
                    let (prob, expected) =
                        physical(&ket, [0, 1, 2, 3, 4, 5], &faults[0][0], false, bit.outcome);
                    assert!(!bit.is_deterministic && (prob - 0.5).abs() < EPS);
                    assert_eq!(sim.rng().0.len(), 0);
                    check_ket(&sim, wires, &expected);
                    seen[usize::from(bit.outcome)] = true;
                }
                assert_eq!(seen, [true, true]);
            }
        }
    }
}

#[test]
fn noncommuting_rounds_match_physical_insertion_across_words() {
    let wires = [0, 63, 65, 127, 128];
    let all = [0, 63, 65, 127, 128, 64];
    let sparse = |axes: [Pauli; 6]| {
        PauliString::with_phase_and_paulis(
            QuarterPhase::PlusOne,
            axes.into_iter().zip(all.map(QubitId)).collect(),
        )
        .unwrap()
    };
    let mut checks = [sparse([X, Y, Z, I, I, I]), sparse([Z, Y, Z, I, I, I])];
    checks[0].set_phase(QuarterPhase::MinusOne);
    let mut first = single(1, sparse([I, X, I, I, I, X]), false);
    first.paulis[0] = sparse([Y, I, I, Z, I, I]);
    first.paulis[0].set_phase(QuarterPhase::MinusI);
    let mut last = single(7, sparse([X, I, Y, I, Z, Y]), true);
    last.paulis[4] = sparse([I, Z, I, I, X, Z]);
    let faults = [
        vec![first, single(2, PauliString::y(64), true)],
        vec![
            single(3, PauliString::x(63), false),
            SyndromeFaults::default(),
        ],
        vec![single(0, PauliString::x(64), true), last],
    ];
    let corrections = [
        PauliString::x(65),
        sparse([Y, Z, I, I, X, I]),
        PauliString::z(127),
    ];
    let mut records = std::collections::BTreeSet::new();
    let effect = SyndromeEffect::compile(129, QubitId(64), &checks, &faults).unwrap();
    let residual = effect.data_error();
    assert_eq!(residual.get(64), I);
    let ket = input();
    for tape in 0..64 {
        let mut sim = DenseStab::with_rng(129, fair_bits(tape, 7));
        prepare(&mut sim, wires);
        let mut ideal = sim.clone();
        let rows = sim
            .extract_noisy_syndrome_rounds(QubitId(64), &checks, &corrections, &faults)
            .unwrap();
        let clean = ideal
            .extract_syndrome_rounds(QubitId(64), &checks, &corrections)
            .unwrap();
        let mut data = ket.clone();
        let mut log = Vec::new();
        let mut weight = 1.0;
        for (i, row) in rows.iter().enumerate() {
            data = apply(&data, &wires.map(|q| corrections[i].get(q)));
            for (j, bit) in row.iter().enumerate() {
                assert!(!bit.is_deterministic);
                assert_eq!(bit.outcome, clean[i][j].outcome ^ effect.flips[i][j]);
                let (p, next) = physical(&data, all, &faults[i][j], j == 1, bit.outcome);
                assert!((p - 0.5).abs() < EPS);
                weight *= p;
                data = next;
                log.push(bit.outcome);
            }
        }
        assert!(records.insert(log));
        assert!((weight - 1. / 64.).abs() < EPS);
        assert_eq!(sim.rng().0.len(), 1);
        assert_eq!(sim.rng().0.as_slice(), ideal.rng().0.as_slice());
        check_ket(&sim, wires, &data);
        check_ket(
            &ideal,
            wires,
            &apply(&data, &wires.map(|q| residual.get(q))),
        );
        let a = &sim.mz(&[QubitId(64)])[0];
        assert!(a.is_deterministic && !a.outcome);
    }
}

#[test]
fn hook_spreads_only_to_later_targets_and_readout_does_not_corrupt_reset() {
    // X on the control after CX to 3 and 2 propagates to 1 and 0.
    // Z0 Z2 commutes with XXXX and detects exactly one leg of the hook.
    let checks = [PauliString::xs(&[0, 1, 2, 3]), PauliString::zs(&[0, 2])];
    let none = SyndromeFaults::default();
    let faults = [
        vec![single(3, PauliString::x(4), true), none.clone()],
        vec![none.clone(), none.clone()],
        vec![none.clone(), single(4, PauliString::x(4), true)],
    ];
    let effect = SyndromeEffect::compile(5, QubitId(4), &checks, &faults).unwrap();
    assert_eq!(effect.data_error(), PauliString::xs(&[0, 1]));
    assert_eq!(effect.flips, [[true, true], [false, true], [false, true]]);
    let rounds = [
        PauliString::identity(),
        PauliString::identity(),
        PauliString::x(0),
    ];
    for word in 0..2 {
        let mut sim = DenseStab::with_rng(5, fair_bits(word, 1));
        let rows = sim
            .extract_noisy_syndrome_rounds(QubitId(4), &checks, &rounds, &faults)
            .unwrap();
        for (k, row) in rows.iter().enumerate() {
            assert_eq!(row[0].outcome, (word == 1) ^ (k == 0));
            assert_eq!(row[0].is_deterministic, k != 0);
            assert_eq!(row[1].outcome, k < 2);
            assert!(row[1].is_deterministic);
        }
        let a = &sim.mz(&[QubitId(4)])[0];
        assert!(a.is_deterministic && !a.outcome);
        assert_eq!(sim.rng().0.len(), 0);
    }
}

#[test]
fn unrepresentable_fault_register_returns_an_error() {
    // The compiler can be called without allocating a DenseStab first.
    assert!(SyndromeEffect::compile(usize::MAX, QubitId(0), &[], &[]).is_err());
}

#[test]
fn validation_is_atomic_for_all_fault_rows() {
    let mut sim = DenseStab::with_rng(2, fair_bits(1, 1));
    let a = QubitId(1);
    let id = PauliString::identity();
    let check = PauliString::x(0);
    let corrections = [id.clone(), PauliString::z(0)];
    let ok = vec![single(0, PauliString::x(0), false)];
    let original = sim.full_tableau();
    for faults in [
        vec![ok.clone()],
        vec![ok.clone(), vec![]],
        vec![ok.clone(), vec![single(4, id.clone(), false)]],
        vec![ok.clone(), vec![single(3, PauliString::x(2), false)]],
    ] {
        assert!(
            sim.extract_noisy_syndrome_rounds(
                a,
                std::slice::from_ref(&check),
                &corrections,
                &faults
            )
            .is_err()
        );
        assert_eq!(sim.full_tableau(), original);
        assert_eq!(sim.rng().0.len(), 1);
    }
    assert!(SyndromeEffect::compile(2, a, &[PauliString::y(1)], &[]).is_err());
    assert!(
        SyndromeEffect::compile(
            2,
            a,
            &[PauliString::from_paulis_with_phase(
                QuarterPhase::PlusI,
                &[Z]
            )],
            &[]
        )
        .is_err()
    );
    assert!(SyndromeEffect::compile(2, QubitId(2), &[], &[]).is_err());
    sim.h(&[a]).cx(&[(a, QubitId(0))]);
    let before = sim.full_tableau();
    assert!(
        sim.extract_noisy_syndrome_rounds(a, &[check], &corrections, &[ok.clone(), ok])
            .is_err()
    );
    assert_eq!(before, sim.full_tableau());
    assert_eq!(sim.rng().0.len(), 1);
}

#[test]
fn identity_reads_and_empty_rounds_consume_no_randomness() {
    let a = QubitId(0);
    let mut sim = DenseStab::with_rng(2, fair_bits(0, 0));
    let id = PauliString::identity();
    let mut negative = id.clone();
    negative.set_phase(QuarterPhase::MinusOne);
    assert!(
        sim.extract_noisy_syndrome_rounds(a, std::slice::from_ref(&id), &[], &[])
            .unwrap()
            .is_empty()
    );
    let log = sim
        .extract_noisy_syndrome_rounds(a, &[], &[PauliString::x(1)], &[vec![]])
        .unwrap();
    assert_eq!(log.len(), 1);
    assert!(log[0].is_empty());
    let faults = [vec![
        single(1, PauliString::z(0), false),
        single(0, PauliString::x(0), true),
    ]];
    let log = sim
        .extract_noisy_syndrome_rounds(a, &[negative, id.clone()], &[id], &faults)
        .unwrap();
    assert!(log[0].iter().all(|r| r.is_deterministic && !r.outcome));
    let z = sim.mz(&[a, QubitId(1)]);
    assert!(!z[0].outcome && z[1].outcome);
}

#[test]
fn overlapping_histories_compose_by_xor_including_cancellation() {
    let a = QubitId(3);
    let checks = [
        PauliString::from_paulis(&[X, Y, Z]),
        PauliString::xs(&[1, 2]),
    ];
    let none = SyndromeFaults::default();
    let compile = |p, report, last| {
        let faults = [
            vec![single(3, p, report), single(1, last, false)],
            vec![none.clone(), none.clone()],
        ];
        SyndromeEffect::compile(4, a, &checks, &faults).unwrap()
    };
    let first = compile(PauliString::x(1), true, PauliString::x(3));
    let second = compile(PauliString::y(1), true, PauliString::x(3));
    let both = compile(PauliString::z(1), false, PauliString::identity());
    for i in 0..2 {
        for j in 0..2 {
            assert_eq!(both.flips[i][j], first.flips[i][j] ^ second.flips[i][j]);
        }
    }
    let bits = |p: Pauli| (matches!(p, X | Y), matches!(p, Z | Y));
    for q in 0..4 {
        let (x, z) = bits(first.data_error().get(q));
        let (u, v) = bits(second.data_error().get(q));
        assert_eq!(bits(both.data_error().get(q)), (x ^ u, z ^ v));
    }
}

#[test]
fn difference_detectors_separate_persistent_faults_from_report_errors() {
    let a = QubitId(2);
    let check = PauliString::zs(&[0, 1]);
    let mut faults = vec![vec![SyndromeFaults::default()]; 6];
    faults[1][0].readout_flip = true;
    faults[3][0] = single(0, PauliString::x(0), false);
    let mut corrections = vec![PauliString::identity(); 6];
    corrections[5] = PauliString::x(0);
    let mut sim = DenseStab::with_rng(3, fair_bits(1, 1));
    sim.h(&[QubitId(0)]);
    let rows = sim
        .extract_noisy_syndrome_rounds(a, &[check], &corrections, &faults)
        .unwrap();
    assert!(!rows[0][0].is_deterministic);
    let changes: Vec<_> = rows
        .windows(2)
        .enumerate()
        .map(|(i, pair)| {
            assert!(pair[1][0].is_deterministic);
            pair[0][0].outcome ^ pair[1][0].outcome ^ (i == 4)
        })
        .collect();
    // One reporting error creates two events. The persistent X gives
    // a single event, and the known correction is accounted for.
    assert_eq!(changes, [true, true, true, false, false]);
    assert_eq!(sim.rng().0.len(), 0);
}

#[test]
fn distant_anticommuting_check_can_change_a_bit_without_faults() {
    // Z0 commutes with both adjacent checks. The intervening X0
    // destroys its eigenvalue, even with an entirely clean history.
    let checks = [
        PauliString::z(0),
        PauliString::z(1),
        PauliString::x(0),
        PauliString::z(2),
    ];
    let a = QubitId(3);
    let corrections = [PauliString::identity(), PauliString::identity()];
    let faults = vec![vec![SyndromeFaults::default(); 4]; 2];
    let effect = SyndromeEffect::compile(4, a, &checks, &faults).unwrap();
    assert_eq!(effect.data_error(), PauliString::identity());
    assert_eq!(effect.flips, [[false; 4]; 2]);
    let mut sim = DenseStab::with_rng(4, fair_bits(0b010, 3));
    let mut ideal = sim.clone();
    let clean = ideal
        .extract_syndrome_rounds(a, &checks, &corrections)
        .unwrap();
    let rows = sim
        .extract_noisy_syndrome_rounds(a, &checks, &corrections, &faults)
        .unwrap();
    assert!(rows[0][0].is_deterministic && !rows[0][0].outcome);
    assert!(!rows[1][0].is_deterministic && rows[1][0].outcome);
    for (r, s) in rows.iter().flatten().zip(clean.iter().flatten()) {
        assert_eq!(
            (r.outcome, r.is_deterministic),
            (s.outcome, s.is_deterministic)
        );
    }
    assert_eq!(sim.full_tableau(), ideal.full_tableau());
    assert_eq!(sim.rng().0.len(), 0);
}
