//! The C++ state does not check its indices, so the wrapper must reject every
//! operand that is not a distinct qubit of the register.

use pecos_core::QubitId;
use pecos_cppsparsestab::CppSparseStab;
use pecos_simulators::CliffordGateable;
use pecos_simulators::clifford_test_utils::{
    OUT_OF_RANGE_QUBITS, assert_rejects_unchanged, verify_clifford_register_bounds,
};
use std::panic::catch_unwind;

type PairGate = for<'a> fn(&'a mut CppSparseStab, &[(QubitId, QubitId)]) -> &'a mut CppSparseStab;

const INHERENT_PAIR_GATES: [PairGate; 3] =
    [CppSparseStab::g2, CppSparseStab::sxx, CppSparseStab::sxxdg];

#[test]
fn rejects_out_of_range_qubits() {
    let new = |n| CppSparseStab::with_seed(n, 42);
    verify_clifford_register_bounds("CppSparseStab", &OUT_OF_RANGE_QUBITS, true, new);
    let rejects = |method, case, apply: &dyn Fn(&mut CppSparseStab)| {
        assert_rejects_unchanged("CppSparseStab", method, case, new, apply);
    };
    for case in OUT_OF_RANGE_QUBITS {
        let invalid = QubitId(case.1);
        // An empty register has no valid operand to put first.
        let first = if case.0 == 0 { invalid } else { QubitId(0) };
        rejects("force_measure", case, &|sim| {
            sim.force_measure(&[first, invalid], true);
        });
        rejects("peek_measure", case, &|sim| {
            sim.peek_measure(&[first, invalid]);
        });
        for gate in INHERENT_PAIR_GATES {
            rejects("inherent pair gate", case, &|sim| {
                gate(sim, &[(invalid, QubitId(0))]);
            });
            if case.0 > 0 {
                rejects("inherent pair gate", case, &|sim| {
                    gate(sim, &[(first, QubitId(1)), (QubitId(2), invalid)]);
                });
            }
        }
    }
}

#[test]
fn rejects_a_pair_that_repeats_a_qubit() {
    let trait_gates: [PairGate; 4] = [
        CppSparseStab::cx,
        CppSparseStab::cy,
        CppSparseStab::cz,
        CppSparseStab::swap,
    ];
    for gate in trait_gates.into_iter().chain(INHERENT_PAIR_GATES) {
        let panic = catch_unwind(|| {
            gate(
                &mut CppSparseStab::with_seed(3, 42),
                &[(QubitId(1), QubitId(1))],
            );
        })
        .expect_err("a repeated qubit was accepted");
        let message = panic.downcast_ref::<String>().expect("missing diagnostic");
        assert!(
            message.contains("requires distinct qubits; repeated qubit 1"),
            "{message}"
        );
    }
}
