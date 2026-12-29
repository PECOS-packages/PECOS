use pecos_core::QubitId;
use pecos_simulators::{CliffordGateable, DenseStab, DenseStabColOnly, PauliProp};
use std::panic::{UnwindSafe, catch_unwind};

#[test]
fn tracker_dense_string_width_returns_error() {
    let mut prop = PauliProp::new();
    prop.track_z(&[5]);
    let error = prop.dense_string_width(3).unwrap_err();
    assert_eq!(error.qubit, 5);
    assert_eq!(error.num_qubits, 3);
    assert_eq!(prop.dense_string(), "IIIIIZ");
}

#[test]
fn tracker_to_dense_string_width_returns_error() {
    let mut prop = PauliProp::new();
    prop.track_z(&[5]);
    let error = prop.to_dense_string_width(3).unwrap_err();
    assert_eq!(error.qubit, 5);
    assert_eq!(error.num_qubits, 3);
    assert_eq!(prop.dense_string(), "IIIIIZ");
}

// Direct calls must guard unchecked accesses. Whole-circuit validation and
// rejection before mutation are tested separately in circuit_executor.
fn assert_bounds_panic(name: &str, apply: impl FnOnce() + UnwindSafe) {
    let panic = catch_unwind(apply).expect_err("invalid qubit was accepted");
    let message = panic.downcast_ref::<String>().expect("missing diagnostic");
    let expected = format!("{name}: qubit 3 is out of range for a 3-qubit register");
    assert!(message.contains(&expected), "{message}");
}

#[test]
fn dense_stab_guards_gate_and_measurement_accesses() {
    let invalid = QubitId(3);
    for gate in [
        DenseStab::h,
        DenseStab::sz,
        DenseStab::szdg,
        DenseStab::x,
        DenseStab::y,
        DenseStab::z,
    ] {
        assert_bounds_panic("DenseStab", || {
            gate(&mut DenseStab::with_seed(3, 42), &[invalid]);
        });
    }
    assert_bounds_panic("DenseStab", || {
        DenseStab::with_seed(3, 42).mz(&[invalid]);
    });
    assert_bounds_panic("DenseStab", || {
        DenseStab::with_seed(3, 42).mz_forced(invalid.index(), true);
    });
}

#[test]
fn dense_stab_guards_both_operands_in_single_and_batched_pairs() {
    let (a, b, c, invalid) = (QubitId(0), QubitId(1), QubitId(2), QubitId(3));
    for pair in [(c, invalid), (invalid, c)] {
        let batch = [(a, b), pair];
        for pairs in [&batch[1..], &batch[..]] {
            for gate in [DenseStab::cx, DenseStab::cz] {
                assert_bounds_panic("DenseStab", || {
                    gate(&mut DenseStab::with_seed(3, 42), pairs);
                });
            }
            assert_bounds_panic("DenseStabColOnly", || {
                DenseStabColOnly::with_seed(3, 42).cx(pairs);
            });
        }
    }
}

#[test]
fn dense_stab_col_only_guards_measurement_accesses() {
    let invalid = QubitId(3);
    assert_bounds_panic("DenseStabColOnly", || {
        DenseStabColOnly::with_seed(3, 42).mz(&[invalid]);
    });
    assert_bounds_panic("DenseStabColOnly", || {
        DenseStabColOnly::with_seed(3, 42).mz_forced(invalid.index(), true);
    });
}

// An empty register has empty columns, so no slice access rejects the qubit.
#[test]
#[should_panic(expected = "DenseStabColOnly: qubit 0 is out of range for a 0-qubit register")]
fn dense_stab_col_only_rejects_measurement_of_an_empty_register() {
    let _ = DenseStabColOnly::with_seed(0, 42).mz(&[QubitId(0)]);
}

#[test]
#[should_panic(expected = "DenseStab tableau size overflows usize")]
fn dense_stab_rejects_tableau_size_overflow() {
    let _ = DenseStab::with_seed(usize::MAX, 42);
}

#[test]
#[should_panic(expected = "DenseStabColOnly tableau size overflows usize")]
fn dense_stab_col_only_rejects_tableau_size_overflow() {
    let _ = DenseStabColOnly::with_seed(usize::MAX, 42);
}
