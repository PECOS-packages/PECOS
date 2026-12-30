// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
// in compliance with the License.You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under
// the License.

//! Rejected messages must leave both the state and the measurement stream untouched.

use pecos_core::{Angle64, Gate, QubitId, errors::PecosError};
use pecos_engines::quantum::{
    CoinTossEngine, QuantumEngine, SparseStabEngine, StabVecEngine, StabilizerEngine,
    StateVecEngine,
};
use pecos_engines::{ByteMessage, GateType};

fn assert_atomic<E: QuantumEngine>(
    with_seed: fn(usize, u64) -> E,
    suffix: &[Gate],
    expected: PecosError,
) {
    let mut engine = with_seed(2, 42);
    let mut twin = with_seed(2, 42);

    // X leaves a deterministic marker. MZ draws randomness and puts a final MZ in lookahead.
    let mut message = ByteMessage::quantum_operations_builder();
    message.x(&[0]).h(&[1]).mz(&[1]).add_gate_commands(suffix);
    let Err(error) = engine.process(message.build()) else {
        panic!("expected {expected}")
    };
    match (error, expected) {
        (PecosError::Processing(actual), PecosError::Processing(expected))
        | (PecosError::Generic(actual), PecosError::Generic(expected)) => {
            assert_eq!(actual, expected);
        }
        (actual, expected) => panic!("expected {expected:?}, got {actual:?}"),
    }

    let mut probe = ByteMessage::quantum_operations_builder();
    probe.mz(&[0, 1]);
    for _ in 0..32 {
        probe.h(&[1]).mz(&[1]);
    }
    let probe = probe.build();
    let actual = engine.process(probe.clone()).unwrap().outcomes().unwrap();
    let untouched = twin.process(probe).unwrap().outcomes().unwrap();
    assert_eq!(actual, untouched);
}

fn capacity_error(kind: GateType) -> PecosError {
    PecosError::Generic(format!(
        "quantum op {kind:?} targets qubit 2 but the simulator holds 2 qubits (dynamic allocation \
         exceeded the configured capacity; construct the engine or builder with a qubit count \
         greater than the targeted index)"
    ))
}

#[test]
fn sparse_stab_unsupported_kind_is_atomic() {
    assert_atomic(
        SparseStabEngine::with_seed,
        &[Gate::t(&[0])],
        PecosError::Processing("Gate T is not supported by the stabilizer simulator.".into()),
    );
}

fn assert_bad_rz<E: QuantumEngine>(with_seed: fn(usize, u64) -> E) {
    let angle = Angle64::from_turn_ratio(1, 8);
    assert_atomic(
        with_seed,
        &[Gate::rz(angle, &[0])],
        PecosError::Processing(format!("RZ({angle}) is not a Clifford rotation")),
    );
}

#[test]
fn sparse_stab_rz_is_atomic() {
    assert_bad_rz(SparseStabEngine::with_seed);
}

#[test]
fn stabilizer_rz_is_atomic() {
    assert_bad_rz(StabilizerEngine::with_seed);
}

#[test]
fn sparse_stab_u_is_atomic() {
    let zero = Angle64::ZERO;
    let angle = Angle64::from_turn_ratio(1, 8);
    assert_atomic(
        SparseStabEngine::with_seed,
        &[Gate::u(zero, angle, zero, &[0])],
        PecosError::Processing(format!(
            "U(theta={zero}, phi={angle}, lambda={zero}) is not a Clifford rotation"
        )),
    );
}

#[test]
fn sparse_stab_rxxryyrzz_is_atomic() {
    let zero = Angle64::ZERO;
    let angle = Angle64::from_turn_ratio(1, 8);
    assert_atomic(
        SparseStabEngine::with_seed,
        &[Gate::rxxryyrzz(zero, zero, angle, &[(0, 1)])],
        PecosError::Processing(format!(
            "RXXRYYRZZ(alpha={zero}, beta={zero}, gamma={angle}) is not a Clifford rotation"
        )),
    );
}

#[test]
fn sparse_stab_u2q_is_atomic() {
    let zero = [Angle64::ZERO; 3];
    let mut before = [zero; 2];
    before[1][2] = Angle64::from_turn_ratio(1, 8);
    assert_atomic(
        SparseStabEngine::with_seed,
        &[Gate::u2q(before, zero, [zero; 2], &[(0, 1)])],
        PecosError::Processing("U2q is not a Clifford rotation".into()),
    );
}

#[test]
fn custom_angles_are_atomic() {
    // Arity takes precedence over both capacity and unsupported kind.
    let custom = Gate::with_angles(GateType::Custom, vec![Angle64::ZERO], vec![QubitId(2)]);
    assert_atomic(
        SparseStabEngine::with_seed,
        &[custom],
        PecosError::Processing("Gate Custom expected 0 angle parameters, got 1".into()),
    );
}

#[test]
fn first_command_error_wins() {
    let angle = Angle64::from_turn_ratio(1, 8);
    let custom = Gate::with_angles(GateType::Custom, vec![angle], vec![QubitId(0)]);
    assert_atomic(
        SparseStabEngine::with_seed,
        &[Gate::rz(angle, &[0]), Gate::h(&[2]), custom.clone()],
        PecosError::Processing(format!("RZ({angle}) is not a Clifford rotation")),
    );
    assert_atomic(
        SparseStabEngine::with_seed,
        &[Gate::rz(angle, &[2]), custom],
        capacity_error(GateType::RZ),
    );
}

macro_rules! capacity_tests {
    ($engine:ty, $gate:ident, $lookahead:ident) => {
        #[test]
        fn $gate() {
            assert_atomic(
                <$engine>::with_seed,
                &[Gate::h(&[2])],
                capacity_error(GateType::H),
            );
        }

        #[test]
        fn $lookahead() {
            assert_atomic(
                <$engine>::with_seed,
                &[Gate::mz(&[2])],
                capacity_error(GateType::MZ),
            );
        }
    };
}

capacity_tests!(
    SparseStabEngine,
    sparse_stab_capacity_is_atomic,
    sparse_stab_mz_lookahead_is_atomic
);
capacity_tests!(
    StabVecEngine,
    stab_vec_capacity_is_atomic,
    stab_vec_mz_lookahead_is_atomic
);
capacity_tests!(
    StateVecEngine,
    state_vec_capacity_is_atomic,
    state_vec_mz_lookahead_is_atomic
);

#[test]
fn coin_toss_capacity_preserves_rng() {
    assert_atomic(
        CoinTossEngine::with_seed,
        &[Gate::h(&[2])],
        capacity_error(GateType::H),
    );
}

#[test]
fn coin_toss_custom_angles_preserve_rng() {
    let custom = Gate::with_angles(GateType::Custom, vec![Angle64::ZERO], vec![QubitId(0)]);
    assert_atomic(
        CoinTossEngine::with_seed,
        &[custom],
        PecosError::Processing("Gate Custom expected 0 angle parameters, got 1".into()),
    );
}
