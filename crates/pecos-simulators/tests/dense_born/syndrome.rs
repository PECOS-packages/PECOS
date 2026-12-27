// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Cross-check the ancilla circuit against independent matrix projectors
//! and the direct, in-place product measurement on the same RNG words.
use super::product::{apply, factors, project};
use super::{EPS, check_ket, fair_bits, prepare};
use pecos_core::{Pauli, PauliString, QuarterPhase, QubitId, RngManageable};
use pecos_simulators::{CliffordGateable, DenseStab, StabilizerTableauSimulator, StateVecSoA};

#[test]
fn every_three_site_frame_and_signed_check_matches_the_projector() {
    let mut oracle = StateVecSoA::new(5);
    let wires = [0, 1, 2, 3, 4];
    prepare(&mut oracle, wires);
    let ket = oracle.state();
    for mask in 0..64 {
        let input = apply(&ket, &factors(mask));
        let correction = PauliString::from_paulis(&factors(mask));
        for code in 0..64 {
            let axes = factors(code);
            for sign in [QuarterPhase::PlusOne, QuarterPhase::MinusOne] {
                let check = PauliString::from_paulis_with_phase(sign, &axes);
                for minus in [false, true] {
                    let (prob, expected) = project(&input, &axes, minus);
                    if prob < EPS {
                        continue;
                    }
                    let fixed = (prob - 1.).abs() < EPS;
                    assert!(fixed || (prob - 0.5).abs() < EPS);
                    let mut sim =
                        DenseStab::with_rng(6, fair_bits(usize::from(minus), usize::from(!fixed)));
                    prepare(&mut sim, wires);
                    let rows = sim
                        .extract_syndrome_rounds(
                            QubitId(5),
                            std::slice::from_ref(&check),
                            std::slice::from_ref(&correction),
                        )
                        .unwrap();
                    let bit = &rows[0][0];
                    assert_eq!(bit.outcome, minus ^ (sign == QuarterPhase::MinusOne));
                    assert_eq!(bit.is_deterministic, fixed);
                    assert_eq!(sim.rng().0.len(), 0);
                    check_ket(&sim, wires, &expected);
                }
            }
        }
    }
}

#[test]
fn noncommuting_rounds_match_every_tape_and_final_amplitude() {
    use Pauli::{I, X, Y, Z};
    let wires = [128, 0, 65, 63, 127];
    let sparse = |axes: [Pauli; 5]| {
        PauliString::with_phase_and_paulis(
            QuarterPhase::PlusOne,
            axes.into_iter().zip(wires.map(QubitId)).collect(),
        )
        .unwrap()
    };
    // The two nonidentity checks anticommute. Signed identities between
    // reads expose an incorrect reset based on the reported check sign.
    let terms = [[Y, X, Z, I, I], [I; 5], [Z, X, Z, I, I], [I; 5]];
    let signs = [true, true, false, false];
    let mut checks = terms.map(sparse);
    checks[0].set_phase(QuarterPhase::MinusOne);
    checks[1].set_phase(QuarterPhase::MinusOne);
    let frames = [[X, Z, I, Y, Z], [I; 5], [Z, Y, X, I, I]];
    let mut corrections = frames.map(sparse);
    corrections[2].set_phase(QuarterPhase::MinusI);
    let mut oracle = StateVecSoA::new(5);
    prepare(&mut oracle, [0, 1, 2, 3, 4]);
    let input = oracle.state();
    for bits in 0..64 {
        let mut sim = DenseStab::with_rng(129, fair_bits(bits, 7));
        prepare(&mut sim, wires);
        let mut direct = sim.clone();
        let rows = sim
            .extract_syndrome_rounds(QubitId(64), &checks, &corrections)
            .unwrap();
        assert_eq!(rows.len(), 3);
        let mut state = input.clone();
        let mut draws = 0;
        for (j, row) in rows.iter().enumerate() {
            let reference = direct
                .measure_pauli_products_with_frame(&corrections[j], &checks)
                .unwrap();
            assert_eq!(row.len(), checks.len());
            state = apply(&state, &frames[j]);
            for (k, bit) in row.iter().enumerate() {
                assert_eq!(
                    (bit.outcome, bit.is_deterministic),
                    (reference[k].outcome, reference[k].is_deterministic)
                );
                let minus = bit.outcome ^ signs[k];
                let (p, next) = project(&state, &terms[k], minus);
                assert!((p - if bit.is_deterministic { 1. } else { 0.5 }).abs() < EPS);
                if !bit.is_deterministic {
                    assert_eq!(minus, (bits >> draws) & 1 != 0);
                    draws += 1;
                }
                state = next;
            }
        }
        assert_eq!(sim.rng().0.len(), 7 - draws);
        assert_eq!(sim.rng().0.as_slice(), direct.rng().0.as_slice());
        check_ket(&sim, wires, &state);
        check_ket(&direct, wires, &state);
        let ancilla = &sim.mz(&[QubitId(64)])[0];
        assert!(ancilla.is_deterministic && !ancilla.outcome);
    }
}

#[test]
fn one_random_bell_bit_fixes_all_later_signed_syndromes() {
    // On |00⟩, measuring −XX gives a random Bell state. Since (−XX) YY
    // equals ZZ, the first two reported bits agree while ZZ is positive.
    let mut negative_xx = PauliString::xs(&[1, 2]);
    negative_xx.set_phase(QuarterPhase::MinusOne);
    let checks = [
        negative_xx,
        PauliString::ys(&[1, 2]),
        PauliString::zs(&[1, 2]),
    ];
    let rounds = [
        PauliString::identity(),
        PauliString::identity(),
        PauliString::x(1),
        PauliString::z(2),
    ];
    for unsigned in [false, true] {
        let mut sim = DenseStab::with_rng(3, fair_bits(usize::from(unsigned), 1));
        let rows = sim
            .extract_syndrome_rounds(QubitId(0), &checks, &rounds)
            .unwrap();
        let v = !unsigned;
        let expected = [[v, v, false], [v, v, false], [v, !v, true], [!v, v, true]];
        assert_eq!(rows.len(), expected.len());
        for (j, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), checks.len());
            for (i, bit) in row.iter().enumerate() {
                assert_eq!(bit.is_deterministic, (j, i) != (0, 0));
                assert_eq!(bit.outcome, expected[j][i]);
            }
        }
        assert_eq!(sim.rng().0.len(), 0);
        let ancilla = &sim.mz(&[QubitId(0)])[0];
        assert!(ancilla.is_deterministic && !ancilla.outcome);
    }
}

#[test]
fn steane_rounds_locate_all_single_qubit_faults_and_restore_the_codeword() {
    // The rows of the binary parity-check matrix have columns 1..7.
    let supports = [[0, 2, 4, 6], [1, 2, 5, 6], [3, 4, 5, 6]];
    let mut code = DenseStab::with_rng(8, fair_bits(0, 0));
    for &[a, b, c, d] in &supports {
        code.h(&[QubitId(a)]);
        for q in [b, c, d] {
            code.cx(&[(QubitId(a), QubitId(q))]);
        }
    }
    let checks = supports
        .iter()
        .map(|s| PauliString::xs(s))
        .chain(supports.iter().map(|s| PauliString::zs(s)))
        .collect::<Vec<_>>();
    for q in 0..7 {
        for axis in [Pauli::X, Pauli::Y, Pauli::Z] {
            let fault =
                PauliString::with_phase_and_paulis(QuarterPhase::PlusOne, vec![(axis, QubitId(q))])
                    .unwrap();
            let rounds = [
                PauliString::identity(),
                fault.clone(),
                PauliString::identity(),
                fault,
            ];
            let mut sim = code.clone();
            let rows = sim
                .extract_syndrome_rounds(QubitId(7), &checks, &rounds)
                .unwrap();
            assert_eq!(rows.len(), 4);
            for (j, row) in rows.iter().enumerate() {
                assert_eq!(row.len(), 6);
                for (i, b) in row.iter().enumerate() {
                    let anti = if i < 3 {
                        axis != Pauli::X
                    } else {
                        axis != Pauli::Z
                    };
                    let hit = (q + 1) & (1 << (i % 3)) != 0;
                    assert!(b.is_deterministic);
                    assert_eq!(b.outcome, matches!(j, 1 | 2) && anti && hit);
                }
            }
            let logical = sim
                .measure_pauli_product(&PauliString::zs(&[0, 1, 2, 3, 4, 5, 6]))
                .unwrap();
            assert!(logical.is_deterministic && !logical.outcome);
        }
    }
}

#[test]
fn ancilla_guard_and_all_rounds_are_validated_before_mutation() {
    let a = QubitId(1);
    let x = PauliString::x(0);
    let id = PauliString::identity();
    let mut sim = DenseStab::with_rng(2, fair_bits(1, 1));
    let before = sim.full_tableau();
    for bad in [PauliString::y(1), PauliString::z(2)] {
        assert!(
            sim.extract_syndrome_rounds(a, &[x.clone(), bad.clone()], std::slice::from_ref(&id))
                .is_err()
        );
        assert!(
            sim.extract_syndrome_rounds(a, std::slice::from_ref(&x), &[id.clone(), bad])
                .is_err()
        );
    }
    let imaginary = PauliString::from_paulis_with_phase(QuarterPhase::PlusI, &[Pauli::Z]);
    assert!(
        sim.extract_syndrome_rounds(a, &[x.clone(), imaginary], std::slice::from_ref(&id))
            .is_err()
    );
    assert!(sim.extract_syndrome_rounds(QubitId(2), &[], &[]).is_err());
    assert!(
        sim.extract_syndrome_rounds(a, std::slice::from_ref(&x), &[])
            .unwrap()
            .is_empty()
    );
    assert_eq!(before, sim.full_tableau());
    sim.x(&[a]);
    for entangled in [false, true] {
        if entangled {
            sim.h(&[a]).cx(&[(a, QubitId(0))]);
        }
        let original = sim.full_tableau();
        assert!(
            sim.extract_syndrome_rounds(a, std::slice::from_ref(&x), std::slice::from_ref(&id))
                .is_err()
        );
        assert_eq!(original, sim.full_tableau());
        assert_eq!(sim.rng().0.len(), 1);
    }
    let mut sim = DenseStab::with_rng(2, fair_bits(0, 0));
    let rows = sim.extract_syndrome_rounds(a, &[], &[id, x]).unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(Vec::is_empty));
    assert!(sim.mz(&[QubitId(0)])[0].outcome);
}
