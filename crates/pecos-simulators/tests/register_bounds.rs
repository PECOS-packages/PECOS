//! Every fixed-register simulator rejects a qubit outside its register, and the
//! sparse layouts index every qubit of a register above 65,536 qubits.

use num_complex::Complex64;
use pecos_core::{Angle64, QubitId};
use pecos_simulators::clifford_test_utils::{
    OUT_OF_RANGE_QUBITS, assert_rejects_qubit, assert_rejects_unchanged,
    verify_clifford_register_bounds,
};
use pecos_simulators::rotation_test_utils::verify_rotation_register_bounds;
use pecos_simulators::stab_tn::stab_mps::PauliKind;
use pecos_simulators::symbolic_sparse_stab::SymbolicSparseStabVecSet;
use pecos_simulators::{
    ArbitraryRotationGateable, CHForm, CliffordGateable, CoinToss, DenseStab, DenseStabColOnly,
    DenseStabRowOnly, DensityMatrix, ForcedMeasurement, GpuStab, GpuStabOpt, GpuStabParallel,
    GraphStateSim, Mast, SparseColOnly, SparseRowOnly, SparseStab, SparseStabHybrid, SparseStabY,
    SparseStateVecAoS, StabMps, StabVec, Stabilizer, StabilizerSimulator, StateVec, StateVecAoS,
    StateVecSoA, StateVecSoA32, SymbolicSparseStab,
};
use std::f64::consts::FRAC_1_SQRT_2;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Amplitude arrays cannot hold the 65-qubit register.
const STATE_VECTOR_CASES: &[(usize, usize)] = OUT_OF_RANGE_QUBITS.split_at(3).0;

/// Forced measurement is not a [`CliffordGateable`] method.
fn verify_forced<S: CliffordGateable + ForcedMeasurement>(name: &str, new: impl Fn(usize) -> S) {
    for case in OUT_OF_RANGE_QUBITS {
        assert_rejects_unchanged(name, "mz_forced", case, &new, |sim| {
            let _ = sim.mz_forced(case.1, true);
        });
    }
}

fn verify_stabilizer<S: CliffordGateable + ForcedMeasurement>(
    name: &str,
    new: impl Fn(usize) -> S,
) {
    verify_clifford_register_bounds(name, &OUT_OF_RANGE_QUBITS, true, &new);
    verify_forced(name, &new);
}

#[test]
fn dense_and_word_layouts_reject_out_of_range_qubits() {
    // Its single-qubit batches check each operand as they reach it.
    let dense = |n| DenseStab::with_seed(n, 42);
    verify_clifford_register_bounds("DenseStab", &OUT_OF_RANGE_QUBITS, false, dense);
    verify_forced("DenseStab", dense);
    verify_stabilizer("DenseStabColOnly", |n| DenseStabColOnly::with_seed(n, 42));
    verify_stabilizer("DenseStabRowOnly", |n| DenseStabRowOnly::with_seed(n, 42));
    verify_stabilizer("GpuStab", |n| GpuStab::with_seed(n, 42));
    verify_stabilizer("GpuStabOpt", |n| GpuStabOpt::with_seed(n, 42));
    verify_stabilizer("GpuStabParallel", |n| GpuStabParallel::with_seed(n, 42));
}

#[test]
fn sparse_layouts_reject_out_of_range_qubits() {
    verify_stabilizer("SparseColOnly", |n| SparseColOnly::with_seed(n, 42));
    verify_stabilizer("SparseRowOnly", |n| SparseRowOnly::with_seed(n, 42));
    verify_stabilizer("SparseStab", |n| SparseStab::with_seed(n, 42));
    verify_stabilizer("SparseStabHybrid", |n| <SparseStabHybrid>::with_seed(n, 42));
    verify_stabilizer("SparseStabY", |n| SparseStabY::with_seed(n, 42));
    // The wrapper reports the layout it delegates to.
    verify_stabilizer("SparseStab", |n| Stabilizer::with_seed(n, 42));
}

#[test]
fn preparation_with_a_forced_outcome_rejects_out_of_range_qubits() {
    for case in OUT_OF_RANGE_QUBITS {
        let (n, index) = case;
        assert_rejects_qubit("SparseStab", "pz_forced", case, || {
            SparseStab::with_seed(n, 42).pz_forced(index, true);
        });
        assert_rejects_qubit("SparseStabHybrid", "pz_forced", case, || {
            <SparseStabHybrid>::with_seed(n, 42).pz_forced(index, true);
        });
        assert_rejects_qubit("SparseStabY", "pz_forced", case, || {
            SparseStabY::with_seed(n, 42).pz_forced(index, true);
        });
    }
}

/// A `StabVec` in |0...0> that uses its state-vector representation.
fn dense_stab_vec(num_qubits: usize) -> StabVec {
    let mut sim = StabVec::new_with_seed(num_qubits, 42);
    let qubits: Vec<_> = (0..num_qubits).map(QubitId).collect();
    let angle = Angle64::QUARTER_TURN / 3u64;
    for _ in 0..4 {
        sim.h(&qubits).rz(angle, &qubits);
    }
    for _ in 0..4 {
        sim.rz(-angle, &qubits).h(&qubits);
    }
    assert!(sim.is_dense());
    sim
}

#[test]
fn structured_representations_reject_out_of_range_qubits() {
    verify_stabilizer("GraphStateSim", |n| GraphStateSim::with_seed(n, 42));
    verify_stabilizer("CHForm", |n| {
        <CHForm as StabilizerSimulator>::with_seed(n, 42)
    });
    let stab_vec = |n| StabVec::new_with_seed(n, 42);
    verify_clifford_register_bounds("StabVec", &OUT_OF_RANGE_QUBITS, true, stab_vec);
    verify_rotation_register_bounds("StabVec", &OUT_OF_RANGE_QUBITS, stab_vec);
    let dense_cases = &OUT_OF_RANGE_QUBITS[1..3];
    verify_clifford_register_bounds("StabVec", dense_cases, true, dense_stab_vec);
    verify_rotation_register_bounds("StabVec", dense_cases, dense_stab_vec);
    let coin_toss = |n| CoinToss::with_seed(n, Some(42));
    verify_clifford_register_bounds("CoinToss", &OUT_OF_RANGE_QUBITS, true, coin_toss);
    verify_rotation_register_bounds("CoinToss", &OUT_OF_RANGE_QUBITS, coin_toss);
}

#[test]
fn tensor_network_simulators_reject_out_of_range_qubits() {
    let cases = &OUT_OF_RANGE_QUBITS[1..];
    for merge_rz in [false, true] {
        let stab_mps = |n| StabMps::builder(n).seed(42).merge_rz(merge_rz).build();
        verify_clifford_register_bounds("StabMps", cases, true, stab_mps);
        verify_rotation_register_bounds("StabMps", cases, stab_mps);
        // The ancilla sites follow the data qubits, so an unchecked data index
        // would reach an ancilla.
        let mast = |n| Mast::with_seed(n, 4, 42).with_merge_rz(merge_rz);
        verify_clifford_register_bounds("Mast", cases, true, mast);
        verify_rotation_register_bounds("Mast", cases, mast);
        let counter = |n| mast(n).injection_counter();
        verify_clifford_register_bounds("MastInjectionCounter", cases, true, counter);
        verify_rotation_register_bounds("MastInjectionCounter", cases, counter);
    }
}

#[test]
fn stab_mps_noise_and_syndromes_reject_out_of_range_qubits() {
    let (case, valid, invalid) = ((4, 4), QubitId(0), QubitId(4));
    let framed = |n| {
        StabMps::builder(n)
            .seed(42)
            .merge_rz(true)
            .pauli_frame_tracking(true)
            .build()
    };
    let rejects = |method: &str, apply: &dyn Fn(&mut StabMps)| {
        assert_rejects_unchanged("StabMps", method, case, framed, apply);
    };
    // At zero probability the operand must be checked before the early return.
    for p in [0.0, 1.0] {
        rejects("apply_bit_flip", &|sim| {
            sim.apply_bit_flip(invalid, p);
        });
        rejects("apply_phase_flip", &|sim| {
            sim.apply_phase_flip(invalid, p);
        });
        rejects("apply_depolarizing", &|sim| {
            sim.apply_depolarizing(invalid, p);
        });
        rejects("apply_depolarizing_all", &|sim| {
            sim.apply_depolarizing_all(&[valid, invalid], p);
        });
    }
    rejects("inject_x_in_frame", &|sim| sim.inject_x_in_frame(invalid));
    rejects("inject_y_in_frame", &|sim| sim.inject_y_in_frame(invalid));
    rejects("inject_z_in_frame", &|sim| sim.inject_z_in_frame(invalid));
    rejects("inject_paulis_in_frame", &|sim| {
        sim.inject_paulis_in_frame(&[(valid, PauliKind::X), (invalid, PauliKind::Z)]);
    });
    let check = |data: QubitId| vec![(data.index(), PauliKind::Z)];
    rejects("extract_syndromes", &|sim| {
        sim.extract_syndromes(&[check(valid), check(invalid)], &[QubitId(1), QubitId(2)]);
    });
    rejects("extract_syndromes", &|sim| {
        sim.extract_syndromes(&[check(valid), check(valid)], &[QubitId(1), invalid]);
    });
}

/// An X error in the frame negates a pending rotation.
#[test]
fn a_rejected_frame_batch_keeps_the_pending_rotation() {
    let mut sim = StabMps::builder(4)
        .seed(42)
        .merge_rz(true)
        .pauli_frame_tracking(true)
        .build();
    sim.h(&[QubitId(0)]);
    sim.rz(Angle64::QUARTER_TURN / 3u64, &[QubitId(0)]);
    assert_rejects_qubit("StabMps", "inject_paulis_in_frame", (4, 4), || {
        sim.inject_paulis_in_frame(&[(QubitId(0), PauliKind::X), (QubitId(4), PauliKind::Z)]);
    });
    sim.flush();
    let y = sim.pauli_expectation(&[(0, PauliKind::Y)]);
    assert!((y - 0.5).abs() < 1e-12, "{y}");
}

#[test]
#[should_panic(expected = "extract_syndromes: ancilla 1 is also a data qubit of a generator")]
fn stab_mps_rejects_an_ancilla_that_is_a_data_qubit() {
    // Qubit 1 is the ancilla of the first generator and data of the second.
    let generators = [0, 1].map(|q| vec![(q, PauliKind::Z)]);
    StabMps::with_seed(3, 42).extract_syndromes(&generators, &[QubitId(1), QubitId(2)]);
}

#[test]
fn state_vectors_reject_out_of_range_qubits() {
    macro_rules! verify {
        ($($simulator:ident),*) => {$(
            let new = |n| $simulator::with_seed(n, 42);
            verify_clifford_register_bounds(stringify!($simulator), STATE_VECTOR_CASES, true, new);
            verify_rotation_register_bounds(stringify!($simulator), STATE_VECTOR_CASES, new);
        )*};
    }
    verify!(
        StateVec,
        SparseStateVecAoS,
        StateVecAoS,
        StateVecSoA,
        StateVecSoA32,
        DensityMatrix
    );
}

#[test]
fn unitary_and_fused_gates_reject_invalid_operands() {
    let (zero, one) = (Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0));
    let mut identity = [[zero; 4]; 4];
    for (i, row) in identity.iter_mut().enumerate() {
        row[i] = one;
    }
    let (case, valid, invalid) = ((4, 4), QubitId(0), QubitId(4));
    let aos = |n| StateVecAoS::with_seed(n, 42);
    let soa = |n| StateVecSoA::with_seed(n, 42);
    assert_rejects_unchanged("StateVecAoS", "single_qubit_rotation", case, aos, |sim| {
        sim.single_qubit_rotation(4, one, zero, zero, one);
    });
    assert_rejects_unchanged("StateVecSoA", "single_qubit_unitary", case, soa, |sim| {
        sim.single_qubit_unitary(4, one, zero, zero, one);
    });
    for (a, b) in [(0, 4), (4, 0)] {
        assert_rejects_qubit("StateVecAoS", "two_qubit_unitary", case, || {
            aos(4).two_qubit_unitary(a, b, identity);
        });
        assert_rejects_qubit("StateVecSoA", "two_qubit_unitary", case, || {
            soa(4).two_qubit_unitary(a, b, identity);
        });
        assert_rejects_qubit("StateVec", "two_qubit_unitary", case, || {
            StateVec::new(4).two_qubit_unitary(a, b, identity);
        });
        assert_rejects_unchanged("StateVecSoA", "h_then_cx", case, soa, |sim| {
            sim.h_then_cx(QubitId(a), QubitId(b));
        });
        assert_rejects_unchanged("StateVecSoA", "cx_then_h", case, soa, |sim| {
            sim.cx_then_h(QubitId(a), QubitId(b));
        });
    }
    let repeated: [(&str, &dyn Fn()); 3] = [
        ("StateVecAoS", &|| {
            aos(4).two_qubit_unitary(1, 1, identity);
        }),
        ("StateVecSoA", &|| {
            soa(4).two_qubit_unitary(1, 1, identity);
        }),
        ("StateVec", &|| {
            StateVec::new(4).two_qubit_unitary(1, 1, identity);
        }),
    ];
    for (name, apply) in repeated {
        let message = panic_message(apply);
        assert!(
            message.contains("two_qubit_unitary requires distinct qubits; repeated qubit 1"),
            "{name}: {message}"
        );
    }
    for fused in [
        StateVecSoA::hz,
        StateVecSoA::zh,
        StateVecSoA::hs,
        StateVecSoA::sh,
        StateVecSoA::hx,
        StateVecSoA::xh,
    ] {
        assert_rejects_unchanged("StateVecSoA", "fused gate", case, soa, |sim| {
            fused(sim, &[valid, invalid]);
        });
    }
}

fn panic_message(apply: impl Fn()) -> String {
    let panic = catch_unwind(AssertUnwindSafe(apply)).expect_err("invalid input was accepted");
    *panic.downcast::<String>().expect("missing diagnostic")
}

/// The symbolic simulators take plain indices and do not implement [`CliffordGateable`].
#[test]
fn symbolic_simulators_reject_invalid_operands() {
    macro_rules! verify {
        ($simulator:ident: $($single:ident)*; $($pair:ident)*) => {
            let name = stringify!($simulator);
            // Qubit 0 is random and entangled, and qubit 2 carries a measurement.
            let new = || {
                let mut sim = $simulator::new(4);
                sim.h(&[0, 2]).cx(&[(0, 1)]);
                sim.mz(&[2]);
                sim
            };
            let state = format!("{:?}", new());
            let verify = |method: &str, expected: &str, apply: &dyn Fn(&mut $simulator)| {
                let mut sim = new();
                let panic = catch_unwind(AssertUnwindSafe(|| apply(&mut sim))).expect_err(method);
                let message = panic.downcast_ref::<String>().expect("missing diagnostic");
                assert!(message.contains(expected), "{name}::{method}: {message}");
                assert_eq!(format!("{sim:?}"), state, "{name}::{method}");
            };
            let outside = format!("{name}: qubit 4 is out of range for a 4-qubit register");
            $(
                for qubits in [&[4][..], &[0, 4]] {
                    verify(stringify!($single), &outside, &|sim| _ = sim.$single(qubits));
                }
            )*
            verify("pz", &outside, &|sim| _ = sim.pz(4));
            $(
                for pairs in [&[(0, 4)][..], &[(4, 0)], &[(0, 1), (3, 4)]] {
                    verify(stringify!($pair), &outside, &|sim| _ = sim.$pair(pairs));
                }
                for pairs in [&[(1, 1)][..], &[(0, 2), (1, 1)]] {
                    let repeated = format!(
                        "{} requires distinct qubits; repeated qubit 1",
                        stringify!($pair).to_uppercase()
                    );
                    verify(stringify!($pair), &repeated, &|sim| _ = sim.$pair(pairs));
                }
            )*
        };
    }
    verify!(SymbolicSparseStab: x y z h sz szdg sx sxdg sy sydg mz mz_unrecorded;
        cx cy cz swap sxx sxxdg syy syydg szz szzdg);
    verify!(SymbolicSparseStabVecSet: x y z h sz mz mz_unrecorded; cx);
}

#[test]
fn counted_measurement_rejects_an_out_of_range_qubit() {
    let message = panic_message(|| {
        let _ = SparseStab::with_seed(3, 42).mz_with_work(3);
    });
    let expected = "SparseStab: qubit 3 is out of range for a 3-qubit register";
    assert!(message.starts_with(expected), "{message}");
}

/// The number of basis states must fit in `usize`.
#[test]
fn state_vectors_reject_registers_wider_than_their_index() {
    let max = usize::BITS as usize - 1;
    macro_rules! verify {
        ($max:expr => $($simulator:ident)*) => {$(
            // Just too large, sizes whose shift wraps to a small one, and a size
            // that wraps to zero when doubled.
            for n in [$max + 1, max + 1, max + 4, usize::MAX / 2 + 1] {
                assert_eq!(
                    panic_message(|| drop($simulator::with_seed(n, 42))),
                    format!(
                        "{}: a {n}-qubit register is too large; \
                         its basis-state indices allow at most {} qubits",
                        stringify!($simulator),
                        $max
                    )
                );
            }
        )*};
    }
    verify!(max => StateVec SparseStateVecAoS StateVecAoS StateVecSoA StateVecSoA32);
    verify!(max / 2 => DensityMatrix);
}

#[test]
fn sparse_state_vectors_accept_the_widest_register() {
    let last = QubitId(usize::BITS as usize - 2);
    let mut aos = SparseStateVecAoS::with_seed(last.index() + 1, 42);
    let mut soa = StateVec::with_seed(last.index() + 1, 42);
    for result in [
        aos.x(&[last]).mz(&[QubitId(0), last]),
        soa.x(&[last]).mz(&[QubitId(0), last]),
    ] {
        assert!(!result[0].outcome && result[1].outcome);
    }
    // One amplitude in 2^63 is sparse.
    assert!(!aos.should_convert_to_dense());
}

/// The check must come before the pending gates expand into terms.
#[test]
fn stab_vec_rejects_a_state_vector_export_that_cannot_be_indexed() {
    let mut sim = StabVec::new_with_seed(usize::BITS as usize, 42);
    sim.h(&[QubitId(0)]);
    let message = panic_message(|| drop(sim.clone().state_vector()));
    let expected = format!("StabVec: a {}-qubit register is too large", usize::BITS);
    assert!(message.starts_with(&expected), "{message}");
}

/// A rejected index must leave the prepared basis state 5 in place.
macro_rules! assert_rejects_basis_state {
    ($name:literal, $new:expr, [$($method:ident($($arg:expr)?)),+]) => {$(
        let mut sim = $new;
        sim.x(&[QubitId(0), QubitId(2)]);
        let panic = catch_unwind(AssertUnwindSafe(|| {
            let _ = sim.$method(8 $(, $arg)?);
        }))
        .expect_err(concat!($name, "::", stringify!($method)));
        assert_eq!(
            panic.downcast_ref::<String>().map(String::as_str),
            Some(concat!($name, ": basis state 8 is out of range for a 3-qubit register")),
            stringify!($method)
        );
        assert!((sim.probability(5) - 1.0).abs() < 1e-6, stringify!($method));
    )+};
}

#[test]
fn state_vectors_reject_a_basis_state_outside_the_register() {
    let one = Complex64::new(1.0, 0.0);
    assert_rejects_basis_state!(
        "StateVec",
        StateVec::with_seed(3, 42),
        [
            prepare_computational_basis(),
            get_amplitude(),
            probability()
        ]
    );
    assert_rejects_basis_state!(
        "SparseStateVecAoS",
        SparseStateVecAoS::with_seed(3, 42),
        [get_amplitude(), probability()]
    );
    assert_rejects_basis_state!(
        "StateVecSoA",
        StateVecSoA::with_seed(3, 42),
        [
            prepare_computational_basis(),
            get_amplitude(),
            probability(),
            set_amplitude(one)
        ]
    );
    assert_rejects_basis_state!(
        "StateVecSoA32",
        StateVecSoA32::with_seed(3, 42),
        [get_amplitude(), probability()]
    );
    assert_rejects_basis_state!(
        "StateVecAoS",
        StateVecAoS::with_seed(3, 42),
        [prepare_computational_basis(), probability()]
    );
    assert_rejects_basis_state!(
        "DensityMatrix",
        DensityMatrix::with_seed(3, 42),
        [prepare_computational_basis(), probability()]
    );
}

/// The state is the same after a flush, so only the stored amplitudes show one.
#[test]
fn dense_state_vector_rejects_a_basis_state_before_applying_pending_gates() {
    let mut sim = StateVecSoA::with_seed(3, 42);
    sim.h(&[QubitId(0)]);
    let stored = sim.state_no_flush();
    for access in [
        |sim: &mut StateVecSoA| _ = sim.probability(8),
        |sim: &mut StateVecSoA| _ = sim.get_amplitude(8),
        |sim: &mut StateVecSoA| sim.set_amplitude(8, Complex64::new(1.0, 0.0)),
    ] {
        catch_unwind(AssertUnwindSafe(|| access(&mut sim))).expect_err("index 8 was accepted");
        assert_eq!(sim.state_no_flush(), stored);
    }
    let _ = sim.probability(0);
    assert_ne!(sim.state_no_flush(), stored);
}

/// Each flushed H swaps the two buffers and leaves them with different lengths.
#[test]
fn sparse_state_vector_replaces_all_terms_whatever_the_buffers_hold() {
    type ApplyGates = fn(&mut StateVec);
    let half = Complex64::new(0.5, 0.0);
    let half_i = Complex64::new(0.0, 0.5);
    let (o, h) = (Complex64::default(), Complex64::new(FRAC_1_SQRT_2, 0.0));
    // The first unitary doubles the number of terms. The second one acts on both
    // qubits and is not symmetric.
    let unitaries: [([[Complex64; 4]; 4], ApplyGates); 2] = [
        (
            [[h, o, h, o], [o, h, o, h], [h, o, -h, o], [o, h, o, -h]],
            |sim| _ = sim.h(&[QubitId(0)]),
        ),
        (
            [
                [half, half, half, half],
                [half_i, -half_i, half_i, -half_i],
                [half, half, -half, -half],
                [half_i, -half_i, -half_i, half_i],
            ],
            |sim| _ = sim.h(&[QubitId(0), QubitId(1)]).sz(&[QubitId(1)]),
        ),
    ];
    for prepare_first in [false, true] {
        for num_flushes in 0..6 {
            let new = || {
                let mut sim = StateVec::with_seed(2, 42);
                sim.set_epsilon(1e-12);
                if prepare_first {
                    sim.h(&[QubitId(0)]);
                    sim.flush_all_frames();
                    sim.prepare_computational_basis(0);
                }
                for flush in 0..num_flushes {
                    sim.h(&[QubitId(flush % 2)]);
                    sim.flush_all_frames();
                }
                sim
            };
            let mut plus = new();
            plus.prepare_plus_state();
            for index in 0..4 {
                assert!((plus.get_amplitude(index) - half).norm() < 1e-12);
            }
            for (matrix, apply_gates) in unitaries {
                let (mut unitary, mut gates) = (new(), new());
                unitary.two_qubit_unitary(0, 1, matrix);
                apply_gates(&mut gates);
                for index in 0..4 {
                    let difference = unitary.get_amplitude(index) - gates.get_amplitude(index);
                    assert!(
                        difference.norm() < 1e-12,
                        "{num_flushes} flushes, index {index}"
                    );
                }
            }
        }
    }
}

/// Each flushed H moves the terms to the other buffer. The last Y stays pending.
#[test]
fn sparse_state_vector_rejects_a_plus_state_that_cannot_be_stored() {
    for num_flushes in 0..3 {
        let mut sim = StateVec::with_seed(usize::BITS as usize - 1, 42);
        for flush in 0..num_flushes {
            sim.h(&[QubitId(flush)]);
            sim.flush_all_frames();
        }
        sim.y(&[QubitId(5)]);
        let mut expected = sim.clone();
        catch_unwind(AssertUnwindSafe(|| _ = sim.prepare_plus_state()))
            .expect_err("a state with 2^63 terms was accepted");
        for index in 0..1 << 6 {
            assert_eq!(
                sim.get_amplitude(index),
                expected.get_amplitude(index),
                "{num_flushes} flushes, index {index}"
            );
        }
        assert!(sim.probability(1 << 5) > 0.2);
    }
}

#[test]
fn sparse_state_vector_prepares_a_basis_state_after_truncation_removed_every_term() {
    let mut sim = StateVec::with_seed(1, 42);
    sim.set_epsilon(0.75);
    sim.h(&[QubitId(0)]);
    sim.flush_all_frames();
    sim.prepare_computational_basis(1);
    assert!((sim.probability(1) - 1.0).abs() < 1e-12);
}

#[test]
fn ch_form_observables_reject_out_of_range_qubits() {
    let state = || <CHForm as StabilizerSimulator>::with_seed(4, 42);
    for case in [(4, 4), (4, 64)] {
        let q = case.1;
        assert_rejects_qubit("CHForm", "expectation_value_zq", case, || {
            let _ = state().expectation_value_zq(q);
        });
        assert_rejects_qubit("CHForm", "prob_z_zero", case, || {
            let _ = state().prob_z_zero(q);
        });
        assert_rejects_qubit("CHForm", "inner_product_z", case, || {
            let _ = state().inner_product_z(&mut state(), q);
        });
        assert_rejects_qubit("CHForm", "inner_product_pair", case, || {
            let _ = state().inner_product_pair(&state(), q);
        });
        assert_rejects_qubit("CHForm", "inner_product_pair_shared", case, || {
            let _ = state().inner_product_pair_shared(&state(), q);
        });
    }
}

#[test]
fn ch_form_inner_products_reject_unequal_registers() {
    let new = |n| <CHForm as StabilizerSimulator>::with_seed(n, 42);
    let (narrow, wide) = (new(2), new(3));
    let products: [&dyn Fn() -> Complex64; 4] = [
        &|| wide.inner_product(&narrow),
        &|| wide.inner_product_z(&mut narrow.clone(), 0),
        &|| wide.inner_product_pair(&narrow, 0).1,
        &|| wide.inner_product_pair_shared(&narrow, 0).1,
    ];
    for product in products {
        let message = panic_message(|| {
            let _ = product();
        });
        assert!(message.contains("registers of equal size"), "{message}");
    }
}

#[test]
fn density_matrix_channels_reject_out_of_range_qubits() {
    for channel in [
        DensityMatrix::apply_depolarizing_noise,
        DensityMatrix::apply_amplitude_damping,
        DensityMatrix::apply_phase_damping,
        DensityMatrix::apply_bit_flip,
        DensityMatrix::apply_phase_flip,
    ] {
        // Zero probability: the operand must be checked before the early return.
        for probability in [0.0, 0.25] {
            assert_rejects_qubit("DensityMatrix", "channel", (4, 4), || {
                channel(&mut DensityMatrix::new(4), 4, probability);
            });
        }
    }
}

/// The last qubit of a register is distinct from qubit 0 on both sides of the
/// 16-bit index boundary.
fn verify_large_register<S: CliffordGateable>(new: impl Fn(usize) -> S) {
    for num_qubits in [65_536, 65_537] {
        let (first, last) = (QubitId(0), QubitId(num_qubits - 1));
        let mut sim = new(num_qubits);
        sim.x(&[last]);
        let outcomes = |sim: &mut S| {
            sim.mz(&[first, last])
                .iter()
                .map(|m| (m.outcome, m.is_deterministic))
                .collect::<Vec<_>>()
        };
        let basis = [(false, true), (true, true)];
        assert_eq!(outcomes(&mut sim), basis, "{num_qubits} qubits");
        sim.reset();
        assert_eq!(
            outcomes(&mut sim),
            [(false, true); 2],
            "{num_qubits} qubits"
        );
        // A Bell pair: the first outcome is random and fixes the second.
        sim.h(&[last]).cx(&[(last, first)]);
        let bell = outcomes(&mut sim);
        assert!(!bell[0].1 && bell[1].1, "{num_qubits} qubits: {bell:?}");
        assert_eq!(bell[0].0, bell[1].0, "{num_qubits} qubits");
    }
}

#[test]
fn sparse_layouts_index_registers_above_65536_qubits() {
    verify_large_register(|n| SparseColOnly::with_seed(n, 42));
    verify_large_register(|n| SparseRowOnly::with_seed(n, 42));
}
