//! The C++ state does not check its indices, so the wrapper must reject every
//! operand that is not a distinct qubit of the register.

use pecos_core::QubitId;
use pecos_cppsparsestab::CppSparseStab;
use pecos_simulators::CliffordGateable;
use pecos_simulators::clifford_test_utils::{
    OUT_OF_RANGE_QUBITS, assert_rejects_qubit, verify_clifford_register_bounds,
};
use std::panic::catch_unwind;

type PairGate = for<'a> fn(&'a mut CppSparseStab, &[(QubitId, QubitId)]) -> &'a mut CppSparseStab;

const INHERENT_PAIR_GATES: [PairGate; 3] =
    [CppSparseStab::g2, CppSparseStab::sxx, CppSparseStab::sxxdg];

#[test]
fn rejects_out_of_range_qubits() {
    let new = |n| CppSparseStab::with_seed(n, 42);
    verify_clifford_register_bounds("CppSparseStab", &OUT_OF_RANGE_QUBITS, new);
    for case in OUT_OF_RANGE_QUBITS {
        let (n, qubit) = (case.0, QubitId(case.1));
        assert_rejects_qubit("CppSparseStab", "force_measure", case, || {
            new(n).force_measure(&[qubit], true);
        });
        assert_rejects_qubit("CppSparseStab", "peek_measure", case, || {
            new(n).peek_measure(&[qubit]);
        });
        for gate in INHERENT_PAIR_GATES {
            for pair in [(qubit, QubitId(0)), (QubitId(0), qubit)] {
                // Both operands are invalid in an empty register.
                if n == 0 && pair.0 != qubit {
                    continue;
                }
                assert_rejects_qubit("CppSparseStab", "inherent pair gate", case, || {
                    gate(&mut new(n), &[pair]);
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
