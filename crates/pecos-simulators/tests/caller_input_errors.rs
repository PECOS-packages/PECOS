use pecos_core::QubitId;
use pecos_simulators::{DenseStab, DenseStabColOnly, PauliProp, StabilizerSimulator};
use std::panic::{AssertUnwindSafe, catch_unwind};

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

fn check_dense_bounds<S: StabilizerSimulator>(name: &str) {
    let mut sim = S::with_seed(2, 42);
    let (a, b, invalid) = (QubitId(0), QubitId(1), QubitId(2));
    // Measuring the first qubit would collapse it if validation ran too late.
    sim.h(&[a]);
    let before = sim.full_tableau();
    let expected = format!("{name}: qubit 2 is out of range for a 2-qubit register");

    let mut rejects = |apply: &dyn Fn(&mut S)| {
        let panic = catch_unwind(AssertUnwindSafe(|| apply(&mut sim)))
            .expect_err("invalid qubit was accepted");
        let message = panic.downcast_ref::<String>().expect("missing diagnostic");
        assert!(message.contains(&expected), "{message}");
        assert_eq!(sim.full_tableau(), before);
    };

    for gate in [S::h, S::sz, S::szdg, S::x, S::y, S::z, S::sx] {
        rejects(&|sim| {
            gate(sim, &[a, invalid]);
        });
    }
    for gate in [S::cx, S::cz, S::cy] {
        for bad_pair in [(a, invalid), (invalid, b)] {
            // DenseStab uses different CX paths for single pairs and batches.
            rejects(&|sim| {
                gate(sim, &[bad_pair]);
            });
            rejects(&|sim| {
                gate(sim, &[(a, b), bad_pair]);
            });
        }
    }
    rejects(&|sim| {
        sim.mz(&[a, invalid]);
    });
    rejects(&|sim| {
        sim.mz_forced(invalid.index(), true);
    });
}

#[test]
fn dense_stab_rejects_out_of_range_qubits_before_mutation() {
    check_dense_bounds::<DenseStab>("DenseStab");
}

#[test]
fn dense_stab_col_only_rejects_out_of_range_qubits_before_mutation() {
    check_dense_bounds::<DenseStabColOnly>("DenseStabColOnly");
}
