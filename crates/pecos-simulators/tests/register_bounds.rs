//! Every fixed-register simulator rejects a qubit outside its register, and the
//! sparse layouts index every qubit of a register above 65,536 qubits.

use num_complex::Complex64;
use pecos_core::QubitId;
use pecos_simulators::clifford_test_utils::{
    OUT_OF_RANGE_QUBITS, assert_rejects_qubit, verify_clifford_register_bounds,
};
use pecos_simulators::rotation_test_utils::verify_rotation_register_bounds;
use pecos_simulators::stab_tn::stab_mps::compile::StabMpsCompile;
use pecos_simulators::{
    CHForm, CliffordGateable, CoinToss, DenseStab, DenseStabColOnly, DenseStabRowOnly,
    DensityMatrix, ForcedMeasurement, GpuStab, GpuStabOpt, GpuStabParallel, GraphStateSim, Mast,
    SparseColOnly, SparseRowOnly, SparseStab, SparseStabHybrid, SparseStabY, SparseStateVecAoS,
    StabMps, StabVec, Stabilizer, StabilizerSimulator, StateVec, StateVecAoS, StateVecSoA,
    StateVecSoA32,
};

/// Amplitude arrays cannot hold the 65-qubit register.
const STATE_VECTOR_CASES: &[(usize, usize)] = OUT_OF_RANGE_QUBITS.split_at(3).0;

/// Forced measurement is not a [`CliffordGateable`] method.
fn verify_forced<S: ForcedMeasurement>(name: &str, new: impl Fn(usize) -> S) {
    for case in OUT_OF_RANGE_QUBITS {
        assert_rejects_qubit(name, "mz_forced", case, || {
            let _ = new(case.0).mz_forced(case.1, true);
        });
    }
}

fn verify_stabilizer<S: CliffordGateable + ForcedMeasurement>(
    name: &str,
    new: impl Fn(usize) -> S,
) {
    verify_clifford_register_bounds(name, &OUT_OF_RANGE_QUBITS, &new);
    verify_forced(name, &new);
}

#[test]
fn dense_and_word_layouts_reject_out_of_range_qubits() {
    verify_stabilizer("DenseStab", |n| DenseStab::with_seed(n, 42));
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

#[test]
fn structured_representations_reject_out_of_range_qubits() {
    verify_stabilizer("GraphStateSim", |n| GraphStateSim::with_seed(n, 42));
    verify_stabilizer("CHForm", |n| {
        <CHForm as StabilizerSimulator>::with_seed(n, 42)
    });
    verify_clifford_register_bounds("StabVec", &OUT_OF_RANGE_QUBITS, StabVec::new);
    verify_rotation_register_bounds("StabVec", &OUT_OF_RANGE_QUBITS, StabVec::new);
    let coin_toss = |n| CoinToss::with_seed(n, Some(42));
    verify_clifford_register_bounds("CoinToss", &OUT_OF_RANGE_QUBITS, coin_toss);
    verify_rotation_register_bounds("CoinToss", &OUT_OF_RANGE_QUBITS, coin_toss);
}

#[test]
fn tensor_network_simulators_reject_out_of_range_qubits() {
    let cases = &OUT_OF_RANGE_QUBITS[1..];
    for merge_rz in [false, true] {
        let stab_mps = |n| StabMps::builder(n).seed(42).merge_rz(merge_rz).build();
        verify_clifford_register_bounds("StabMps", cases, stab_mps);
        verify_rotation_register_bounds("StabMps", cases, stab_mps);
        // The ancilla sites follow the data qubits, so an unchecked data index
        // would reach an ancilla.
        let mast = |n| Mast::with_seed(n, 4, 42).with_merge_rz(merge_rz);
        verify_clifford_register_bounds("Mast", cases, mast);
        verify_rotation_register_bounds("Mast", cases, mast);
        let counter = |n| mast(n).injection_counter();
        verify_clifford_register_bounds("MastInjectionCounter", cases, counter);
        verify_rotation_register_bounds("MastInjectionCounter", cases, counter);
    }
    verify_clifford_register_bounds("StabMpsCompile", cases, StabMpsCompile::new);
    verify_rotation_register_bounds("StabMpsCompile", cases, StabMpsCompile::new);
}

#[test]
fn stab_mps_noise_rejects_out_of_range_qubits() {
    let (case, qubit) = ((3, 3), QubitId(3));
    // Zero probability: the operand must be checked before the early return.
    assert_rejects_qubit("StabMps", "apply_bit_flip", case, || {
        StabMps::new(3).apply_bit_flip(qubit, 0.0);
    });
    assert_rejects_qubit("StabMps", "apply_phase_flip", case, || {
        StabMps::new(3).apply_phase_flip(qubit, 0.0);
    });
    assert_rejects_qubit("StabMps", "apply_depolarizing", case, || {
        StabMps::new(3).apply_depolarizing(qubit, 0.0);
    });
    assert_rejects_qubit("StabMps", "apply_depolarizing_all", case, || {
        StabMps::new(3).apply_depolarizing_all(&[QubitId(0), qubit], 0.0);
    });
    let framed = || StabMps::builder(3).pauli_frame_tracking(true).build();
    for inject in [
        StabMps::inject_x_in_frame,
        StabMps::inject_y_in_frame,
        StabMps::inject_z_in_frame,
    ] {
        assert_rejects_qubit("StabMps", "inject_pauli_in_frame", case, || {
            inject(&mut framed(), qubit);
        });
    }
}

#[test]
fn state_vectors_reject_out_of_range_qubits() {
    macro_rules! verify {
        ($($simulator:ident),*) => {$(
            let new = |n| $simulator::with_seed(n, 42);
            verify_clifford_register_bounds(stringify!($simulator), STATE_VECTOR_CASES, new);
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
fn unitary_and_fused_gates_reject_out_of_range_qubits() {
    let (zero, one) = (Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0));
    let mut identity = [[zero; 4]; 4];
    for (i, row) in identity.iter_mut().enumerate() {
        row[i] = one;
    }
    let (case, qubit) = ((3, 3), QubitId(3));
    assert_rejects_qubit("StateVecAoS", "single_qubit_rotation", case, || {
        StateVecAoS::new(3).single_qubit_rotation(3, one, zero, zero, one);
    });
    assert_rejects_qubit("StateVecSoA", "single_qubit_unitary", case, || {
        StateVecSoA::new(3).single_qubit_unitary(3, one, zero, zero, one);
    });
    for (a, b) in [(0, 3), (3, 0)] {
        assert_rejects_qubit("StateVecAoS", "two_qubit_unitary", case, || {
            StateVecAoS::new(3).two_qubit_unitary(a, b, identity);
        });
        assert_rejects_qubit("StateVecSoA", "two_qubit_unitary", case, || {
            StateVecSoA::new(3).two_qubit_unitary(a, b, identity);
        });
        assert_rejects_qubit("StateVec", "two_qubit_unitary", case, || {
            StateVec::new(3).two_qubit_unitary(a, b, identity);
        });
        assert_rejects_qubit("StateVecSoA", "h_then_cx", case, || {
            StateVecSoA::new(3).h_then_cx(QubitId(a), QubitId(b));
        });
        assert_rejects_qubit("StateVecSoA", "cx_then_h", case, || {
            StateVecSoA::new(3).cx_then_h(QubitId(a), QubitId(b));
        });
    }
    for fused in [
        StateVecSoA::hz,
        StateVecSoA::zh,
        StateVecSoA::hs,
        StateVecSoA::sh,
        StateVecSoA::hx,
        StateVecSoA::xh,
    ] {
        assert_rejects_qubit("StateVecSoA", "fused gate", case, || {
            fused(&mut StateVecSoA::new(3), &[qubit]);
        });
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
            assert_rejects_qubit("DensityMatrix", "channel", (3, 3), || {
                channel(&mut DensityMatrix::new(3), 3, probability);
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
