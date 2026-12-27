// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Independent column action and spectral projectors on five active wires.
use super::{EPS, check_ket, fair_bits, prepare};
use num_complex::Complex64;
use pecos_core::{Pauli, PauliString, QuarterPhase, QubitId, RngManageable};
use pecos_simulators::{CliffordGateable, DenseStab, StabilizerTableauSimulator, StateVecSoA};

pub(super) fn factors(code: usize) -> [Pauli; 3] {
    std::array::from_fn(|i| [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z][(code >> (2 * i)) & 3])
}

// Apply the elementary 2x2 matrices directly. This oracle has no
// accumulator, CX gates, tableau representation, or measurement calls.
pub(super) fn apply(ket: &[Complex64], axes: &[Pauli]) -> Vec<Complex64> {
    let mut result = vec![Complex64::ZERO; ket.len()];
    for (x, &a) in ket.iter().enumerate() {
        let mut y = x;
        let mut z = a;
        for (j, axis) in axes.iter().enumerate() {
            let one = x & (1 << j) != 0;
            match axis {
                Pauli::I => (),
                Pauli::X => y ^= 1 << j,
                Pauli::Z => {
                    if one {
                        z = -z;
                    }
                }
                Pauli::Y => {
                    y ^= 1 << j;
                    z *= if one { -Complex64::I } else { Complex64::I };
                }
            }
        }
        result[y] = z;
    }
    result
}

pub(super) fn project(ket: &[Complex64], axes: &[Pauli], minus: bool) -> (f64, Vec<Complex64>) {
    let mut state = apply(ket, axes);
    for (x, y) in ket.iter().zip(&mut state) {
        *y = (*x + if minus { -*y } else { *y }) * 0.5;
    }
    let prob = state.iter().map(Complex64::norm_sqr).sum::<f64>();
    if prob > EPS {
        for y in &mut state {
            *y /= prob.sqrt();
        }
    }
    (prob, state)
}

#[test]
fn all_three_site_products_and_frames_match_both_projectors() {
    let wires = [0, 1, 2, 3, 4];
    let mut oracle = StateVecSoA::new(5);
    prepare(&mut oracle, wires);
    let ket = oracle.state();
    for mask in 0..64 {
        let correction = PauliString::from_paulis(&factors(mask));
        let input = apply(&ket, &factors(mask));
        for code in 0..64 {
            let axes = factors(code);
            for neg in [false, true] {
                let phase = if neg {
                    QuarterPhase::MinusOne
                } else {
                    QuarterPhase::PlusOne
                };
                let product = PauliString::from_paulis_with_phase(phase, &axes);
                let mut total = 0.;
                for value in [false, true] {
                    let (prob, expected) = project(&input, &axes, value ^ neg);
                    total += prob;
                    if prob < EPS {
                        continue;
                    }
                    let fixed = (prob - 1.).abs() < EPS;
                    assert!(fixed || (prob - 0.5).abs() < EPS);
                    let tape = fair_bits(usize::from(value ^ neg), usize::from(!fixed));
                    let mut sim = DenseStab::with_rng(5, tape);
                    prepare(&mut sim, wires);
                    let r = sim
                        .measure_pauli_products_with_frame(
                            &correction,
                            &[product.clone(), product.clone()],
                        )
                        .unwrap();
                    assert_eq!(r.len(), 2);
                    assert_eq!((r[0].outcome, r[0].is_deterministic), (value, fixed));
                    assert_eq!((r[1].outcome, r[1].is_deterministic), (value, true));
                    assert_eq!(sim.rng().0.len(), 0);
                    check_ket(&sim, wires, &expected);
                }
                assert!((total - 1.).abs() < EPS);
            }
        }
    }
}

#[test]
fn overlapping_checks_match_ordered_projections_across_word_boundaries() {
    use Pauli::{I, X, Y, Z};
    let wires = [128, 0, 65, 63, 64];
    let sparse = |axes: [Pauli; 5]| {
        PauliString::with_phase_and_paulis(
            QuarterPhase::PlusOne,
            axes.into_iter().zip(wires.map(QubitId)).collect(),
        )
        .unwrap()
    };
    let frame = [Y, X, Z, Y, I];
    let terms = [
        [X, Z, Y, I, I],
        [Y, Z, Y, I, I],
        [Z, X, Y, Z, Y],
        [Z, Z, Z, Z, Z],
    ];
    let checks = terms.map(sparse);
    let mut oracle = StateVecSoA::new(5);
    prepare(&mut oracle, [0, 1, 2, 3, 4]);
    let ket = apply(&oracle.state(), &frame);
    for bits in 0..16 {
        let mut sim = DenseStab::with_rng(129, fair_bits(bits, 4));
        prepare(&mut sim, wires);
        let mut eager = sim.clone();
        eager
            .y(&[QubitId(128), QubitId(63)])
            .x(&[QubitId(0)])
            .z(&[QubitId(65)]);
        let results = sim
            .measure_pauli_products_with_frame(&sparse(frame), &checks)
            .unwrap();
        let mut state = ket.clone();
        assert_eq!(results.len(), checks.len());
        for ((r, check), axes) in results.iter().zip(&checks).zip(terms) {
            let other = eager.measure_pauli_product(check).unwrap();
            assert_eq!(
                (r.outcome, r.is_deterministic),
                (other.outcome, other.is_deterministic)
            );
            let (prob, next) = project(&state, &axes, r.outcome);
            assert!((prob - if r.is_deterministic { 1. } else { 0.5 }).abs() < EPS);
            state = next;
        }
        check_ket(&sim, wires, &state);
        assert_eq!(sim.full_tableau(), eager.full_tableau());
        assert_eq!(sim.rng().0.as_slice(), eager.rng().0.as_slice());
    }
}

#[test]
fn high_weight_parity_preserves_coherence() {
    // A Z parity measurement on |+>^n preserves all neighboring XX checks.
    // Measuring the factors individually would destroy those correlations.
    let wires = (0..513).collect::<Vec<_>>();
    let parity = PauliString::zs(&wires);
    for bit in [false, true] {
        let mut sim = DenseStab::with_rng(513, fair_bits(usize::from(bit), 1));
        sim.h(&wires.iter().copied().map(QubitId).collect::<Vec<_>>());
        let checks = [
            parity.clone(),
            PauliString::xs(&[0, 512]),
            PauliString::xs(&[63, 64]),
            PauliString::xs(&[255, 256]),
            parity.clone(),
        ];
        let results = sim
            .measure_pauli_products_with_frame(&PauliString::x(512), &checks)
            .unwrap();
        assert_eq!(
            results
                .iter()
                .map(|r| (r.outcome, r.is_deterministic))
                .collect::<Vec<_>>(),
            [
                (bit, false),
                (false, true),
                (false, true),
                (false, true),
                (bit, true)
            ]
        );
        assert_eq!(sim.rng().0.len(), 0);
    }
}

#[test]
fn validation_precedes_mutation_and_empty_batch_still_corrects() {
    let mut sim = DenseStab::with_rng(2, fair_bits(1, 1));
    let start = sim.full_tableau();
    let correction = PauliString::x(1);
    for bad in [
        PauliString::y(2),
        PauliString::from_paulis_with_phase(QuarterPhase::PlusI, &[Pauli::X]),
        PauliString::from_paulis_with_phase(QuarterPhase::MinusI, &[]),
    ] {
        assert!(sim.measure_pauli_product(&bad).is_err());
        assert!(
            sim.measure_pauli_products_with_frame(&correction, &[PauliString::x(0), bad])
                .is_err()
        );
    }
    assert!(
        sim.measure_pauli_products_with_frame(&PauliString::z(2), &[])
            .is_err()
    );
    assert_eq!(sim.full_tableau(), start);
    assert_eq!(sim.rng().0.len(), 1);
    let mut imaginary = correction;
    imaginary.set_phase(QuarterPhase::MinusI);
    assert!(
        sim.measure_pauli_products_with_frame(&imaginary, &[])
            .unwrap()
            .is_empty()
    );
    let zz = sim
        .measure_pauli_product(&PauliString::zs(&[0, 1]))
        .unwrap();
    assert!(zz.outcome && zz.is_deterministic);
    assert_eq!(sim.rng().0.len(), 1);
}
