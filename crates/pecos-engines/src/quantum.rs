use crate::Engine;
use crate::byte_message::ByteMessage;
use crate::byte_message::GateType;
use dyn_clone::DynClone;
use log::debug;
use pecos_core::ChannelExpr;
use pecos_core::QubitId;
use pecos_core::RngManageable;
use pecos_core::errors::PecosError;
use pecos_core::gates::Gate;
use pecos_random::{PecosRng, SeedableRng};
use pecos_simulators::clifford_rotation::{CliffordRotation, check_clifford_rotation};
use pecos_simulators::{
    ArbitraryRotationGateable, CliffordGateable, CoinToss, DensityMatrix, QuantumSimulator,
    SparseStab, StabVec, Stabilizer, StateVec, StateVecAoS, StateVecSoA,
};
use std::any::Any;
use std::fmt::Debug;

/// Helper function to create quantum engine errors
fn quantum_error<S: Into<String>>(msg: S) -> PecosError {
    PecosError::Processing(msg.into())
}

fn validate_dispatch_gate(gate: &Gate) -> Result<(), PecosError> {
    let expected = gate.gate_type.angle_arity();
    if gate.angles.len() != expected {
        return Err(PecosError::Processing(format!(
            "Gate {:?} expected {} angle parameters, got {}",
            gate.gate_type,
            expected,
            gate.angles.len()
        )));
    }
    Ok(())
}

/// Apply a closure to a flat qubit slice `[c0, t0, c1, t1, ...]` and return its result.
///
/// Most commands contain a single pair, so avoid heap allocation in that case
/// and reuse a scratch buffer for the rarer batched-pair path. The closure's
/// return value is forwarded so fallible gates (e.g. `try_rzz`) can bubble up
/// a `Result` without a separate borrow-and-stash dance at the call site.
fn with_flat_pairs<F, R>(
    qubits: &[QubitId],
    pair_scratch: &mut Vec<(QubitId, QubitId)>,
    mut f: F,
) -> R
where
    F: FnMut(&[(QubitId, QubitId)]) -> R,
{
    debug_assert_eq!(qubits.len() % 2, 0);

    if qubits.len() == 2 {
        let pair = [(qubits[0], qubits[1])];
        return f(&pair);
    }

    pair_scratch.clear();
    pair_scratch.extend(
        qubits
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (pair[0], pair[1])),
    );
    f(pair_scratch)
}

/// Convert a flat qubit slice `[c0, t0, c1, t1, ...]` to a vec of pairs.
fn flat_to_pairs(qubits: &[QubitId]) -> Vec<(QubitId, QubitId)> {
    let mut pairs = Vec::with_capacity(qubits.len() / 2);
    pairs.extend(
        qubits
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (pair[0], pair[1])),
    );
    pairs
}

/// Convert a flat qubit slice `[c0, c1, t0, ...]` to a vec of triples.
fn flat_to_triples(qubits: &[QubitId]) -> Vec<(QubitId, QubitId, QubitId)> {
    qubits
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[a, b, c]| (a, b, c))
        .collect()
}

trait ChannelDispatch {
    fn apply_channel_expr(&mut self, channel: &ChannelExpr) -> Result<(), PecosError>;
}

impl ChannelDispatch for StabVec {
    fn apply_channel_expr(&mut self, _channel: &ChannelExpr) -> Result<(), PecosError> {
        Err(quantum_error(
            "Channel gate requires a channel-aware simulator path",
        ))
    }
}

impl ChannelDispatch for DensityMatrix {
    fn apply_channel_expr(&mut self, channel: &ChannelExpr) -> Result<(), PecosError> {
        DensityMatrix::apply_channel_expr(self, channel)
            .map(|_| ())
            .map_err(|err| quantum_error(format!("invalid channel gate: {err}")))
    }
}

/// Capacity guard: an emitted qubit id past the simulator's size (e.g. a
/// program allocating per loop iteration beyond the configured qubit
/// count) must fail with the op and the capacity named, not deep inside
/// the simulator. Called for every dispatched command, INCLUDING commands
/// consumed by MZ-batching lookahead.
fn check_qubit_capacity(
    gate_type: pecos_core::gate_type::GateType,
    qubits: &[QubitId],
    capacity: usize,
) -> Result<(), PecosError> {
    for q in qubits {
        if q.0 >= capacity {
            return Err(PecosError::Generic(format!(
                "quantum op {gate_type:?} targets qubit {} but the simulator holds \
                 {capacity} qubits (dynamic allocation exceeded the configured \
                 capacity; construct the engine or builder with a qubit count greater than the targeted index)",
                q.0
            )));
        }
    }
    Ok(())
}

fn admit_dispatch_gate(cmd: &Gate, capacity: usize) -> Result<(), PecosError> {
    validate_dispatch_gate(cmd)?;
    check_qubit_capacity(cmd.gate_type, &cmd.qubits, capacity)
}

fn unsupported_clifford_gate(kind: GateType) -> PecosError {
    PecosError::Processing(format!(
        "Gate {kind:?} is not supported by the stabilizer simulator."
    ))
}

// Keep the supported kinds in sync with dispatch_clifford_batch.
fn admit_clifford_gate(cmd: &Gate) -> Result<(), PecosError> {
    match cmd.gate_type {
        gate if gate.is_detection() => Ok(()),
        GateType::X
        | GateType::Y
        | GateType::Z
        | GateType::H
        | GateType::SZ
        | GateType::SZdg
        | GateType::SX
        | GateType::SXdg
        | GateType::SY
        | GateType::SYdg
        | GateType::CX
        | GateType::CY
        | GateType::CZ
        | GateType::SWAP
        | GateType::SZZ
        | GateType::SZZdg
        | GateType::SXX
        | GateType::SXXdg
        | GateType::SYY
        | GateType::SYYdg
        | GateType::MX
        | GateType::MZ
        | GateType::MeasureZLeaked
        | GateType::MeasureZLost
        | GateType::MeasureZLeakedLost
        | GateType::PX
        | GateType::PZ
        | GateType::Idle
        | GateType::I
        | GateType::MPZ => Ok(()),
        GateType::RZ
        | GateType::RX
        | GateType::RY
        | GateType::RZZ
        | GateType::RXX
        | GateType::RYY
        | GateType::RXYXY2Q
        | GateType::RXY1Q
        | GateType::U
        | GateType::RXXRYYRZZ
        | GateType::U2q => {
            check_clifford_rotation(cmd.gate_type, &cmd.angles).map_err(PecosError::Processing)
        }
        kind => Err(unsupported_clifford_gate(kind)),
    }
}

/// Admit each command in dispatch order before changing the simulator or its RNG.
fn process_clifford_message<S: CliffordGateable + CliffordRotation + QuantumSimulator>(
    sim: &mut S,
    message: &ByteMessage,
) -> Result<ByteMessage, PecosError> {
    let batch = message.quantum_ops()?;
    for cmd in &batch {
        admit_dispatch_gate(cmd, sim.num_qubits())?;
        admit_clifford_gate(cmd)?;
    }
    dispatch_clifford_batch(sim, &batch)
}

/// Apply an admitted batch on `SparseStabEngine` or `StabilizerEngine`.
fn dispatch_clifford_batch<S: CliffordGateable + CliffordRotation + QuantumSimulator>(
    sim: &mut S,
    batch: &[Gate],
) -> Result<ByteMessage, PecosError> {
    let mut measurements: Vec<usize> = Vec::new();
    let mut pair_scratch: Vec<(QubitId, QubitId)> = Vec::new();
    let mut mz_qubits: Vec<QubitId> = Vec::new();
    let mut mz_seen: Vec<bool> = Vec::new();

    let mut cmd_idx = 0;
    while cmd_idx < batch.len() {
        let cmd = &batch[cmd_idx];
        match cmd.gate_type {
            gate if gate.is_detection() => {
                measurements.extend(std::iter::repeat_n(0, cmd.qubits.len()));
            }
            // Single-qubit Clifford gates
            GateType::X => {
                sim.x(&cmd.qubits);
            }
            GateType::Y => {
                sim.y(&cmd.qubits);
            }
            GateType::Z => {
                sim.z(&cmd.qubits);
            }
            GateType::H => {
                sim.h(&cmd.qubits);
            }
            GateType::SZ => {
                sim.sz(&cmd.qubits);
            }
            GateType::SZdg => {
                sim.szdg(&cmd.qubits);
            }
            GateType::SX => {
                sim.sx(&cmd.qubits);
            }
            GateType::SXdg => {
                sim.sxdg(&cmd.qubits);
            }
            GateType::SY => {
                sim.sy(&cmd.qubits);
            }
            GateType::SYdg => {
                sim.sydg(&cmd.qubits);
            }

            // Two-qubit Clifford gates
            GateType::CX => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.cx(pairs);
                });
            }
            GateType::CY => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.cy(pairs);
                });
            }
            GateType::CZ => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.cz(pairs);
                });
            }
            GateType::SWAP => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.swap(pairs);
                });
            }
            GateType::SZZ => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.szz(pairs);
                });
            }
            GateType::SZZdg => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.szzdg(pairs);
                });
            }
            GateType::SXX => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.sxx(pairs);
                });
            }
            GateType::SXXdg => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.sxxdg(pairs);
                });
            }
            GateType::SYY => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.syy(pairs);
                });
            }
            GateType::SYYdg => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.syydg(pairs);
                });
            }

            GateType::MX => {
                for meas_id in sim.mx(&cmd.qubits) {
                    measurements.push(usize::from(meas_id.outcome));
                }
            }
            // Batch consecutive MZ commands
            GateType::MZ
            | GateType::MeasureZLeaked
            | GateType::MeasureZLost
            | GateType::MeasureZLeakedLost => {
                // Clear only the previous group, keeping work linear in measured qubits.
                if !mz_seen.is_empty() {
                    for q in &mz_qubits {
                        mz_seen[q.0] = false;
                    }
                    for q in &cmd.qubits {
                        mz_seen[q.0] = true;
                    }
                }
                mz_qubits.clear();
                mz_qubits.extend_from_slice(&cmd.qubits);
                while cmd_idx + 1 < batch.len()
                    && matches!(
                        batch[cmd_idx + 1].gate_type,
                        GateType::MZ
                            | GateType::MeasureZLeaked
                            | GateType::MeasureZLost
                            | GateType::MeasureZLeakedLost
                    )
                {
                    let next = &batch[cmd_idx + 1];
                    // Allocate flags only when there is a following MZ-family command.
                    if mz_seen.is_empty() {
                        mz_seen.resize(sim.num_qubits(), false);
                        for q in &mz_qubits {
                            mz_seen[q.0] = true;
                        }
                    }
                    if next.qubits.iter().any(|q| mz_seen[q.0]) {
                        break;
                    }
                    for q in &next.qubits {
                        mz_seen[q.0] = true;
                    }
                    cmd_idx += 1;
                    mz_qubits.extend_from_slice(&batch[cmd_idx].qubits);
                }
                let meas_ids = sim.mz(&mz_qubits);
                for meas_id in meas_ids {
                    measurements.push(usize::from(meas_id.outcome));
                }
            }

            GateType::PX => {
                sim.pz(&cmd.qubits);
                sim.h(&cmd.qubits);
            }
            GateType::PZ => {
                sim.pz(&cmd.qubits);
            }
            GateType::Idle | GateType::I => {}

            // Rotation gates via CliffordRotation (errors on non-Clifford angles)
            GateType::RZ
            | GateType::RX
            | GateType::RY
            | GateType::RZZ
            | GateType::RXX
            | GateType::RYY => {
                let angle = cmd.angles[0];
                let result: Result<(), String> = match cmd.gate_type {
                    GateType::RZ => sim.try_rz(angle, &cmd.qubits).map(|_| ()),
                    GateType::RX => sim.try_rx(angle, &cmd.qubits).map(|_| ()),
                    GateType::RY => sim.try_ry(angle, &cmd.qubits).map(|_| ()),
                    GateType::RZZ => with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                        sim.try_rzz(angle, pairs).map(|_| ())
                    }),
                    GateType::RXX => with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                        sim.try_rxx(angle, pairs).map(|_| ())
                    }),
                    GateType::RYY => with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                        sim.try_ryy(angle, pairs).map(|_| ())
                    }),
                    _ => unreachable!(),
                };
                result.map_err(PecosError::Processing)?;
            }
            GateType::RXYXY2Q => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.try_rxyxy2q(cmd.angles[0], cmd.angles[1], pairs)
                        .map(|_| ())
                })
                .map_err(PecosError::Processing)?;
            }
            GateType::RXY1Q => {
                sim.try_rxy1q(cmd.angles[0], cmd.angles[1], &cmd.qubits)
                    .map_err(PecosError::Processing)?;
            }
            GateType::U => {
                sim.try_u(cmd.angles[0], cmd.angles[1], cmd.angles[2], &cmd.qubits)
                    .map_err(PecosError::Processing)?;
            }
            GateType::RXXRYYRZZ => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.try_rxxryyrzz(cmd.angles[0], cmd.angles[1], cmd.angles[2], pairs)
                        .map(|_| ())
                })
                .map_err(PecosError::Processing)?;
            }
            GateType::U2q => {
                let before = [
                    [cmd.angles[0], cmd.angles[1], cmd.angles[2]],
                    [cmd.angles[3], cmd.angles[4], cmd.angles[5]],
                ];
                let interaction = [cmd.angles[6], cmd.angles[7], cmd.angles[8]];
                let after = [
                    [cmd.angles[9], cmd.angles[10], cmd.angles[11]],
                    [cmd.angles[12], cmd.angles[13], cmd.angles[14]],
                ];
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.try_u2q(before, interaction, after, pairs).map(|_| ())
                })
                .map_err(PecosError::Processing)?;
            }

            GateType::MPZ => {
                let meas_ids = sim.mpz(&cmd.qubits);
                for meas_id in meas_ids {
                    measurements.push(usize::from(meas_id.outcome));
                }
            }

            kind => return Err(unsupported_clifford_gate(kind)),
        }
        cmd_idx += 1;
    }

    let mut builder = ByteMessage::outcomes_builder();
    builder.add_outcomes(&measurements);
    Ok(builder.build())
}

/// Process a `ByteMessage` against any simulator supporting full gate set.
///
/// Shared gate dispatch for `StabVecEngine`, `DensityMatrixEngine`, etc.
/// Supports all Clifford gates, arbitrary rotations, the composite gates `CH`,
/// `CS`, `CSdg`, `CCX` and `CCZ`, preparations, and measurements with MZ
/// batching.
fn process_general_message<
    S: CliffordGateable + ArbitraryRotationGateable + QuantumSimulator + ChannelDispatch,
>(
    sim: &mut S,
    message: &ByteMessage,
) -> Result<ByteMessage, PecosError> {
    let batch = message.quantum_ops()?;
    for cmd in &batch {
        admit_dispatch_gate(cmd, sim.num_qubits())?;
    }

    let mut measurements: Vec<usize> = Vec::new();
    let mut pair_scratch: Vec<(QubitId, QubitId)> = Vec::new();
    let mut mz_qubits: Vec<QubitId> = Vec::new();
    let mut mz_seen: Vec<bool> = Vec::new();

    let mut cmd_idx = 0;
    while cmd_idx < batch.len() {
        let cmd = &batch[cmd_idx];
        match cmd.gate_type {
            GateType::DetectLeaked | GateType::DetectLost | GateType::DetectLeakedLost => {
                measurements.extend(std::iter::repeat_n(0, cmd.qubits.len()));
            }
            // Single-qubit Clifford gates
            GateType::X => {
                sim.x(&cmd.qubits);
            }
            GateType::Y => {
                sim.y(&cmd.qubits);
            }
            GateType::Z => {
                sim.z(&cmd.qubits);
            }
            GateType::H => {
                sim.h(&cmd.qubits);
            }
            GateType::SZ => {
                sim.sz(&cmd.qubits);
            }
            GateType::SZdg => {
                sim.szdg(&cmd.qubits);
            }
            GateType::SX => {
                sim.sx(&cmd.qubits);
            }
            GateType::SXdg => {
                sim.sxdg(&cmd.qubits);
            }
            GateType::SY => {
                sim.sy(&cmd.qubits);
            }
            GateType::SYdg => {
                sim.sydg(&cmd.qubits);
            }
            GateType::F => {
                sim.f(&cmd.qubits);
            }
            GateType::Fdg => {
                sim.fdg(&cmd.qubits);
            }

            // T gates
            GateType::T => {
                sim.t(&cmd.qubits);
            }
            GateType::Tdg => {
                sim.tdg(&cmd.qubits);
            }

            // Two-qubit Clifford gates
            GateType::CX => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.cx(pairs);
                });
            }
            GateType::CY => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.cy(pairs);
                });
            }
            GateType::CZ => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.cz(pairs);
                });
            }
            GateType::SZZ => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.szz(pairs);
                });
            }
            GateType::SZZdg => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.szzdg(pairs);
                });
            }
            GateType::SXX => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.sxx(pairs);
                });
            }
            GateType::SXXdg => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.sxxdg(pairs);
                });
            }
            GateType::SYY => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.syy(pairs);
                });
            }
            GateType::SYYdg => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.syydg(pairs);
                });
            }
            GateType::SWAP => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.swap(pairs);
                });
            }

            // Composite gates (decomposed into primitives)
            GateType::CH => {
                sim.ch(&flat_to_pairs(&cmd.qubits));
            }
            GateType::CS => {
                sim.cs(&flat_to_pairs(&cmd.qubits));
            }
            GateType::CSdg => {
                sim.csdg(&flat_to_pairs(&cmd.qubits));
            }
            GateType::CCX => {
                sim.ccx(&flat_to_triples(&cmd.qubits));
            }
            GateType::CCZ => {
                sim.ccz(&flat_to_triples(&cmd.qubits));
            }

            // Rotation gates
            GateType::RZ => {
                sim.rz(cmd.angles[0], &cmd.qubits);
            }
            GateType::RX => {
                sim.rx(cmd.angles[0], &cmd.qubits);
            }
            GateType::RY => {
                sim.ry(cmd.angles[0], &cmd.qubits);
            }
            GateType::RZZ => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.rzz(cmd.angles[0], pairs);
                });
            }
            GateType::RXX => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.rxx(cmd.angles[0], pairs);
                });
            }
            GateType::RYY => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.ryy(cmd.angles[0], pairs);
                });
            }
            GateType::RXYXY2Q => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.rxyxy2q(cmd.angles[0], cmd.angles[1], pairs);
                });
            }
            GateType::RXY1Q => {
                sim.rxy1q(cmd.angles[0], cmd.angles[1], &cmd.qubits);
            }
            GateType::U => {
                sim.u(cmd.angles[0], cmd.angles[1], cmd.angles[2], &cmd.qubits);
            }
            GateType::RXXRYYRZZ => {
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.rxxryyrzz(cmd.angles[0], cmd.angles[1], cmd.angles[2], pairs);
                });
            }
            GateType::U2q => {
                let before = [
                    [cmd.angles[0], cmd.angles[1], cmd.angles[2]],
                    [cmd.angles[3], cmd.angles[4], cmd.angles[5]],
                ];
                let interaction = [cmd.angles[6], cmd.angles[7], cmd.angles[8]];
                let after = [
                    [cmd.angles[9], cmd.angles[10], cmd.angles[11]],
                    [cmd.angles[12], cmd.angles[13], cmd.angles[14]],
                ];
                with_flat_pairs(&cmd.qubits, &mut pair_scratch, |pairs| {
                    sim.u2q(before, interaction, after, pairs);
                });
            }

            GateType::MX => {
                for meas_id in sim.mx(&cmd.qubits) {
                    measurements.push(usize::from(meas_id.outcome));
                }
            }
            // Batch consecutive MZ commands into one simulator call
            GateType::MZ
            | GateType::MeasureZLeaked
            | GateType::MeasureZLost
            | GateType::MeasureZLeakedLost => {
                // Clear only the previous group, keeping work linear in measured qubits.
                if !mz_seen.is_empty() {
                    for q in &mz_qubits {
                        mz_seen[q.0] = false;
                    }
                    for q in &cmd.qubits {
                        mz_seen[q.0] = true;
                    }
                }
                mz_qubits.clear();
                mz_qubits.extend_from_slice(&cmd.qubits);
                while cmd_idx + 1 < batch.len()
                    && matches!(
                        batch[cmd_idx + 1].gate_type,
                        GateType::MZ
                            | GateType::MeasureZLeaked
                            | GateType::MeasureZLost
                            | GateType::MeasureZLeakedLost
                    )
                {
                    let next = &batch[cmd_idx + 1];
                    // Allocate flags only when there is a following MZ-family command.
                    if mz_seen.is_empty() {
                        mz_seen.resize(sim.num_qubits(), false);
                        for q in &mz_qubits {
                            mz_seen[q.0] = true;
                        }
                    }
                    if next.qubits.iter().any(|q| mz_seen[q.0]) {
                        break;
                    }
                    for q in &next.qubits {
                        mz_seen[q.0] = true;
                    }
                    cmd_idx += 1;
                    mz_qubits.extend_from_slice(&batch[cmd_idx].qubits);
                }
                let meas_ids = sim.mz(&mz_qubits);
                for meas_id in meas_ids {
                    measurements.push(usize::from(meas_id.outcome));
                }
            }
            GateType::MPZ => {
                let meas_ids = sim.mpz(&cmd.qubits);
                for meas_id in meas_ids {
                    measurements.push(usize::from(meas_id.outcome));
                }
            }
            GateType::MeasureFree => {
                let meas_ids = sim.mz(&cmd.qubits);
                for meas_id in meas_ids {
                    measurements.push(usize::from(meas_id.outcome));
                }
            }

            // State preparation
            GateType::PX => {
                sim.pz(&cmd.qubits);
                sim.h(&cmd.qubits);
            }
            GateType::PZ | GateType::QAlloc => {
                sim.pz(&cmd.qubits);
            }
            // Unreachable here because ByteMessage::quantum_ops rejects Channel.
            GateType::Channel => {
                let channel = cmd
                    .channel_expr()
                    .ok_or_else(|| quantum_error("Channel gate is missing its channel payload"))?;
                sim.apply_channel_expr(channel)?;
            }

            // No-ops
            GateType::I
            | GateType::Idle
            | GateType::MeasCrosstalkLocalPayload
            | GateType::MeasCrosstalkGlobalPayload
            | GateType::QFree
            | GateType::Custom
            | GateType::TrackedPauliMeta => {}
        }
        cmd_idx += 1;
    }

    let mut builder = ByteMessage::outcomes_builder();
    builder.add_outcomes(&measurements);
    Ok(builder.build())
}

/// Trait for quantum engines that can process quantum operations
pub trait QuantumEngine:
    Engine<Input = ByteMessage, Output = ByteMessage> + DynClone + Debug
{
    /// Sets a specific seed for the quantum engine
    ///
    /// # Arguments
    /// * `seed` - Seed value for the random number generator
    fn set_seed(&mut self, seed: u64);

    /// Returns a reference to this object as Any, for downcasting
    fn as_any(&self) -> &dyn Any;

    /// Returns a mutable reference to this object as Any, for downcasting
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

// Closed admission of reviewed built-in backends. This is not an opt-in promise
// from arbitrary QuantumEngine implementations: new consumers need validation.
#[derive(Clone, Copy)]
pub(crate) struct ScheduledBackend {
    pub(crate) capacity: usize,
    pub(crate) clifford: bool,
}
impl ScheduledBackend {
    pub(crate) fn inspect(engine: &dyn QuantumEngine) -> Result<Self, PecosError> {
        if let Some(sim) = engine.as_any().downcast_ref::<StateVecEngine>() {
            Ok(Self {
                capacity: sim.simulator().num_qubits(),
                clifford: false,
            })
        } else if let Some(sim) = engine.as_any().downcast_ref::<StabilizerEngine>() {
            Ok(Self {
                capacity: sim.simulator.num_qubits(),
                clifford: true,
            })
        } else {
            Err(PecosError::Input(
                "scheduled execution requires StateVecEngine or StabilizerEngine".into(),
            ))
        }
    }
    pub(crate) fn validate(&self, gates: &[Gate], metadata: bool) -> Result<(), PecosError> {
        for gate in gates {
            gate.validate().map_err(PecosError::Input)?;
            check_qubit_capacity(gate.gate_type, &gate.qubits, self.capacity)?;
            if matches!(
                gate.gate_type,
                GateType::MeasureZLost | GateType::MeasureZLeakedLost
            ) || gate.gate_type.is_detection()
            {
                return Err(crate::scheduled_frame::unsupported_scheduled_gate(
                    gate.gate_type,
                ));
            }
            if !self.clifford {
                continue;
            }
            let admitted = match gate.gate_type {
                GateType::PZ
                | GateType::MZ
                | GateType::MeasureZLeaked
                | GateType::X
                | GateType::Y
                | GateType::Z
                | GateType::I => true,
                GateType::Idle
                | GateType::MeasCrosstalkLocalPayload
                | GateType::MeasCrosstalkGlobalPayload => metadata,
                kind => pecos_simulators::clifford_rotation::supports_clifford_rotation(
                    kind,
                    &gate.angles,
                ),
            };
            if !admitted {
                return Err(PecosError::Input(format!(
                    "unsupported scheduled stabilizer gate {:?}: requires supported Clifford rotations",
                    gate.gate_type
                )));
            }
        }
        Ok(())
    }
}

dyn_clone::clone_trait_object!(QuantumEngine);

// Implement Engine for Box<dyn QuantumEngine> to allow using it directly
// as a controlled engine in EngineSystem
impl Engine for Box<dyn QuantumEngine> {
    type Input = ByteMessage;
    type Output = ByteMessage;

    fn process(&mut self, input: Self::Input) -> Result<Self::Output, PecosError> {
        (**self).process(input)
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        (**self).reset()
    }
}

/// Trait for simulators that can be used with `StateVectorEngine`.
///
/// This trait combines all the requirements for a state vector simulator.
pub trait StateVectorSimulator:
    QuantumSimulator
    + CliffordGateable
    + ArbitraryRotationGateable
    + RngManageable
    + Clone
    + Debug
    + Send
    + Sync
where
    <Self as RngManageable>::Rng: Clone,
{
    /// Create a new simulator with the specified number of qubits.
    fn create(num_qubits: usize) -> Self;

    /// Create a new simulator with a specific seed.
    fn create_with_seed(num_qubits: usize, seed: u64) -> Self;
}

impl StateVectorSimulator for StateVec {
    fn create(num_qubits: usize) -> Self {
        StateVec::new(num_qubits)
    }

    fn create_with_seed(num_qubits: usize, seed: u64) -> Self {
        StateVec::with_seed(num_qubits, seed)
    }
}

impl StateVectorSimulator for StateVecAoS {
    fn create(num_qubits: usize) -> Self {
        StateVecAoS::new(num_qubits)
    }

    fn create_with_seed(num_qubits: usize, seed: u64) -> Self {
        StateVecAoS::with_seed(num_qubits, seed)
    }
}

impl StateVectorSimulator for StateVecSoA {
    fn create(num_qubits: usize) -> Self {
        StateVecSoA::new(num_qubits)
    }

    fn create_with_seed(num_qubits: usize, seed: u64) -> Self {
        StateVecSoA::with_seed(num_qubits, seed)
    }
}

/// A generic quantum engine that uses any state vector simulator.
///
/// This engine works with any simulator implementing `StateVectorSimulator`.
#[derive(Debug, Clone)]
pub struct StateVectorEngine<S: StateVectorSimulator>
where
    <S as RngManageable>::Rng: Clone,
{
    simulator: S,
}

impl<S: StateVectorSimulator> StateVectorEngine<S>
where
    <S as RngManageable>::Rng: Clone,
{
    /// Create a new state vector engine with the specified number of qubits
    #[must_use]
    pub fn new(num_qubits: usize) -> Self {
        Self {
            simulator: S::create(num_qubits),
        }
    }

    /// Create a new state vector engine with a specific seed
    #[must_use]
    pub fn with_seed(num_qubits: usize, seed: u64) -> Self {
        Self {
            simulator: S::create_with_seed(num_qubits, seed),
        }
    }

    /// Return the state-vector simulator owned by this engine.
    #[must_use]
    pub fn simulator(&self) -> &S {
        &self.simulator
    }

    /// Return the mutable state-vector simulator owned by this engine.
    pub fn simulator_mut(&mut self) -> &mut S {
        &mut self.simulator
    }
}

/// Type alias for state vector engine using the default `StateVec` simulator
/// (sparse `SoA`, optimized for QEC workloads).
pub type StateVecEngine = StateVectorEngine<StateVec>;

/// Type alias for state vector engine using the dense `StateVecSoA` simulator.
///
/// `DenseStateVecEngine` uses:
/// - `SoA` (Structure of Arrays) layout for better SIMD performance
/// - Strided iteration for cache-efficient access patterns
/// - Fused gate primitives for reduced memory bandwidth
/// - Optional parallel execution for large state vectors
pub type DenseStateVecEngine = StateVectorEngine<StateVecSoA>;

impl DenseStateVecEngine {
    /// Create a new dense state vector engine with parallel execution enabled/disabled
    ///
    /// # Arguments
    /// * `num_qubits` - Number of qubits in the system
    /// * `parallel` - Whether to enable parallel execution for large states
    /// * `num_threads` - Number of threads for parallel execution (None = use Rayon's default)
    #[must_use]
    pub fn with_parallel(num_qubits: usize, parallel: bool, num_threads: Option<usize>) -> Self {
        let mut simulator = StateVecSoA::new(num_qubits);
        simulator.set_parallel(parallel);
        simulator.set_num_threads(num_threads);
        Self { simulator }
    }
}

impl<S: StateVectorSimulator + 'static> Engine for StateVectorEngine<S>
where
    <S as RngManageable>::Rng: Clone,
{
    type Input = ByteMessage;
    type Output = ByteMessage;

    #[allow(clippy::too_many_lines)]
    fn process(&mut self, message: Self::Input) -> Result<Self::Output, PecosError> {
        let batch = message.quantum_ops()?;
        for cmd in &batch {
            admit_dispatch_gate(cmd, self.simulator.num_qubits())?;
        }

        let mut measurements: Vec<usize> = Vec::new();

        let mut mz_qubits: Vec<QubitId> = Vec::new();
        let mut mz_seen: Vec<bool> = Vec::new();

        // Use indexed iteration so we can batch consecutive MZ commands into
        // one simulator call, enabling joint-sampling optimizations.
        let mut cmd_idx = 0;
        while cmd_idx < batch.len() {
            let cmd = &batch[cmd_idx];
            // Gate::validate during decoding makes all qubit-count errors below unreachable.
            match cmd.gate_type {
                GateType::DetectLeaked | GateType::DetectLost | GateType::DetectLeakedLost => {
                    measurements.extend(std::iter::repeat_n(0, cmd.qubits.len()));
                }
                GateType::X => {
                    debug!("Processing X gate on qubits {:?}", cmd.qubits);
                    self.simulator.x(&cmd.qubits);
                }
                GateType::Y => {
                    debug!("Processing Y gate on qubits {:?}", cmd.qubits);
                    self.simulator.y(&cmd.qubits);
                }
                GateType::Z => {
                    debug!("Processing Z gate on qubits {:?}", cmd.qubits);
                    self.simulator.z(&cmd.qubits);
                }
                GateType::H => {
                    debug!("Processing H gate on qubits {:?}", cmd.qubits);
                    self.simulator.h(&cmd.qubits);
                }
                GateType::SZ => {
                    debug!("Processing SZ gate on qubits {:?}", cmd.qubits);
                    self.simulator.sz(&cmd.qubits);
                }
                GateType::SZdg => {
                    debug!("Processing SZdg gate on qubits {:?}", cmd.qubits);
                    self.simulator.szdg(&cmd.qubits);
                }
                GateType::SX => {
                    debug!("Processing SX gate on qubits {:?}", cmd.qubits);
                    self.simulator.sx(&cmd.qubits);
                }
                GateType::SXdg => {
                    debug!("Processing SXdg gate on qubits {:?}", cmd.qubits);
                    self.simulator.sxdg(&cmd.qubits);
                }
                GateType::T => {
                    debug!("Processing T gate on qubits {:?}", cmd.qubits);
                    self.simulator.t(&cmd.qubits);
                }
                GateType::Tdg => {
                    debug!("Processing Tdg gate on qubits {:?}", cmd.qubits);
                    self.simulator.tdg(&cmd.qubits);
                }
                GateType::CX => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "CX gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    debug!("Processing CX gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.cx(&pairs);
                }
                GateType::CY => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "CY gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    debug!("Processing CY gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.cy(&pairs);
                }
                GateType::CZ => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "CZ gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    debug!("Processing CZ gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.cz(&pairs);
                }
                GateType::CH => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "CH gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    for qubits in cmd.qubits.as_chunks::<2>().0 {
                        debug!(
                            "Processing CH gate with control {:?} and target {:?}",
                            qubits[0], qubits[1]
                        );
                    }
                    self.simulator.ch(&flat_to_pairs(&cmd.qubits));
                }
                GateType::RZZ => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "RZZ gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    let angle = cmd.angles[0];
                    debug!("Processing RZZ gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.rzz(angle, &pairs);
                }
                GateType::SZZ => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "SZZ gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    debug!("Processing SZZ gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.szz(&pairs);
                }
                GateType::SZZdg => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "SZZdg gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    debug!("Processing SZZdg gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.szzdg(&pairs);
                }
                GateType::F => {
                    debug!("Processing F gate on qubits {:?}", cmd.qubits);
                    self.simulator.f(&cmd.qubits);
                }
                GateType::Fdg => {
                    debug!("Processing Fdg gate on qubits {:?}", cmd.qubits);
                    self.simulator.fdg(&cmd.qubits);
                }
                GateType::SY => {
                    debug!("Processing SY gate on qubits {:?}", cmd.qubits);
                    self.simulator.sy(&cmd.qubits);
                }
                GateType::SYdg => {
                    debug!("Processing SYdg gate on qubits {:?}", cmd.qubits);
                    self.simulator.sydg(&cmd.qubits);
                }
                GateType::SXX => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "SXX gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    debug!("Processing SXX gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.sxx(&pairs);
                }
                GateType::SXXdg => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "SXXdg gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    debug!("Processing SXXdg gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.sxxdg(&pairs);
                }
                GateType::SYY => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "SYY gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    debug!("Processing SYY gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.syy(&pairs);
                }
                GateType::SYYdg => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "SYYdg gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    debug!("Processing SYYdg gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.syydg(&pairs);
                }
                GateType::SWAP => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "SWAP gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    debug!("Processing SWAP gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.swap(&pairs);
                }
                GateType::CS => {
                    self.simulator.cs(&flat_to_pairs(&cmd.qubits));
                }
                GateType::CSdg => {
                    self.simulator.csdg(&flat_to_pairs(&cmd.qubits));
                }
                GateType::CCX | GateType::CCZ => {
                    if cmd.qubits.len() % 3 != 0 {
                        return Err(quantum_error(format!(
                            "CCX gate requires a multiple of 3 qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    for qubits in cmd.qubits.as_chunks::<3>().0 {
                        debug!(
                            "Processing CCX gate with controls {:?}, {:?} and target {:?}",
                            qubits[0], qubits[1], qubits[2]
                        );
                    }
                    let triples = flat_to_triples(&cmd.qubits);
                    if cmd.gate_type == GateType::CCX {
                        self.simulator.ccx(&triples);
                    } else {
                        self.simulator.ccz(&triples);
                    }
                }
                GateType::RX => {
                    let angle = cmd.angles[0];
                    debug!(
                        "Processing RX gate with angle {angle:?} on qubits {:?}",
                        cmd.qubits
                    );
                    self.simulator.rx(angle, &cmd.qubits);
                }
                GateType::RY => {
                    let angle = cmd.angles[0];
                    debug!(
                        "Processing RY gate with angle {angle:?} on qubits {:?}",
                        cmd.qubits
                    );
                    self.simulator.ry(angle, &cmd.qubits);
                }
                GateType::RZ => {
                    let angle = cmd.angles[0];
                    debug!(
                        "Processing RZ gate with angle {angle:?} on qubits {:?}",
                        cmd.qubits
                    );
                    self.simulator.rz(angle, &cmd.qubits);
                }
                GateType::RXYXY2Q => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "RXYXY2Q gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.rxyxy2q(cmd.angles[0], cmd.angles[1], &pairs);
                }
                GateType::RXY1Q => {
                    let theta = cmd.angles[0];
                    let phi = cmd.angles[1];
                    debug!(
                        "Processing RXY1Q gate with angles theta={theta:?}, phi={phi:?} on qubits {:?}",
                        cmd.qubits
                    );
                    self.simulator.rxy1q(theta, phi, &cmd.qubits);
                }

                GateType::MX => {
                    let meas_ids = self.simulator.mx(&cmd.qubits);
                    for meas_id in meas_ids {
                        measurements.push(usize::from(meas_id.outcome));
                    }
                }
                // Batch consecutive MZ commands into one simulator call.
                // This enables joint-sampling optimizations (fewer state vector passes).
                GateType::MZ
                | GateType::MeasureZLeaked
                | GateType::MeasureZLost
                | GateType::MeasureZLeakedLost => {
                    // Clear only the previous group, keeping work linear in measured qubits.
                    if !mz_seen.is_empty() {
                        for q in &mz_qubits {
                            mz_seen[q.0] = false;
                        }
                        for q in &cmd.qubits {
                            mz_seen[q.0] = true;
                        }
                    }
                    mz_qubits.clear();
                    mz_qubits.extend_from_slice(&cmd.qubits);
                    // Collect qubits from consecutive MZ or Z-herald commands.
                    while cmd_idx + 1 < batch.len()
                        && matches!(
                            batch[cmd_idx + 1].gate_type,
                            GateType::MZ
                                | GateType::MeasureZLeaked
                                | GateType::MeasureZLost
                                | GateType::MeasureZLeakedLost
                        )
                    {
                        let next = &batch[cmd_idx + 1];
                        // Allocate flags only when there is a following MZ-family command.
                        if mz_seen.is_empty() {
                            mz_seen.resize(self.simulator.num_qubits(), false);
                            for q in &mz_qubits {
                                mz_seen[q.0] = true;
                            }
                        }
                        if next.qubits.iter().any(|q| mz_seen[q.0]) {
                            break;
                        }
                        for q in &next.qubits {
                            mz_seen[q.0] = true;
                        }
                        cmd_idx += 1;
                        mz_qubits.extend_from_slice(&batch[cmd_idx].qubits);
                    }

                    debug!(
                        "Processing batched measurement on {} qubits",
                        mz_qubits.len()
                    );
                    let meas_ids = self.simulator.mz(&mz_qubits);
                    for meas_id in meas_ids {
                        measurements.push(usize::from(meas_id.outcome));
                    }
                }
                GateType::PX => {
                    self.simulator.pz(&cmd.qubits);
                    self.simulator.h(&cmd.qubits);
                }
                GateType::PZ => {
                    debug!("Processing Prep gate on qubits {:?}", cmd.qubits);
                    self.simulator.pz(&cmd.qubits);
                }
                // Unreachable here because ByteMessage::quantum_ops rejects Channel.
                GateType::Channel => {
                    return Err(quantum_error(
                        "Channel gate requires a channel-aware simulator path",
                    ));
                }
                GateType::I
                | GateType::Idle
                | GateType::MeasCrosstalkLocalPayload
                | GateType::MeasCrosstalkGlobalPayload
                | GateType::QFree
                | GateType::Custom
                | GateType::TrackedPauliMeta => {
                    // Just let the system naturally evolve for the specified duration
                    // No active operation needed in the simulator
                    // QFree is a no-op for state vector simulation (qubit tracking is handled elsewhere)
                    // Custom is a no-op placeholder (actual gate name is in metadata)
                }
                GateType::RXX => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "RXX gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    let angle = cmd.angles[0];
                    debug!("Processing RXX gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.rxx(angle, &pairs);
                }
                GateType::RYY => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "RYY gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    let angle = cmd.angles[0];
                    debug!("Processing RYY gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.ryy(angle, &pairs);
                }
                GateType::QAlloc => {
                    // Allocate qubits in |0⟩ state - for state vector sim, same as Prep
                    debug!("Processing QAlloc gate on qubits {:?}", cmd.qubits);
                    self.simulator.pz(&cmd.qubits);
                }
                GateType::MPZ => {
                    debug!("Processing MPZ gate on qubits {:?}", cmd.qubits);
                    let meas_ids = self.simulator.mpz(&cmd.qubits);
                    for meas_id in meas_ids {
                        measurements.push(usize::from(meas_id.outcome));
                    }
                }
                GateType::MeasureFree => {
                    // Measure and deallocate - measure first, then the qubit is implicitly freed
                    debug!("Processing MeasureFree gate on qubits {:?}", cmd.qubits);
                    let meas_ids = self.simulator.mz(&cmd.qubits);
                    for meas_id in meas_ids {
                        measurements.push(usize::from(meas_id.outcome));
                    }
                }
                GateType::U => {
                    let theta = cmd.angles[0];
                    let phi = cmd.angles[1];
                    let lambda = cmd.angles[2];
                    debug!(
                        "Processing U gate with angles theta={theta:?}, phi={phi:?}, lambda={lambda:?} on qubits {:?}",
                        cmd.qubits
                    );
                    self.simulator.u(theta, phi, lambda, &cmd.qubits);
                }
                GateType::RXXRYYRZZ => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "RXXRYYRZZ gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    let alpha = cmd.angles[0];
                    let beta = cmd.angles[1];
                    let gamma = cmd.angles[2];
                    debug!("Processing RXXRYYRZZ gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.rxxryyrzz(alpha, beta, gamma, &pairs);
                }
                GateType::U2q => {
                    if cmd.qubits.len() % 2 != 0 {
                        return Err(quantum_error(format!(
                            "U2q gate requires even number of qubits, got {}",
                            cmd.qubits.len()
                        )));
                    }
                    let before = [
                        [cmd.angles[0], cmd.angles[1], cmd.angles[2]],
                        [cmd.angles[3], cmd.angles[4], cmd.angles[5]],
                    ];
                    let interaction = [cmd.angles[6], cmd.angles[7], cmd.angles[8]];
                    let after = [
                        [cmd.angles[9], cmd.angles[10], cmd.angles[11]],
                        [cmd.angles[12], cmd.angles[13], cmd.angles[14]],
                    ];
                    debug!("Processing U2q gate on qubits {:?}", cmd.qubits);
                    let pairs = flat_to_pairs(&cmd.qubits);
                    self.simulator.u2q(before, interaction, after, &pairs);
                }
            }
            cmd_idx += 1;
        }

        // Create a message with the measurement results
        let mut builder = ByteMessage::outcomes_builder();
        builder.add_outcomes(&measurements);

        Ok(builder.build())
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        debug!("StateVecEngine: reset() called");
        self.simulator.reset();
        Ok(())
    }
}

impl<S: StateVectorSimulator> RngManageable for StateVectorEngine<S>
where
    <S as RngManageable>::Rng: Clone,
{
    type Rng = <S as RngManageable>::Rng;

    fn set_rng(&mut self, rng: Self::Rng) {
        self.simulator.set_rng(rng);
    }

    fn rng(&self) -> &Self::Rng {
        self.simulator.rng()
    }

    fn rng_mut(&mut self) -> &mut Self::Rng {
        self.simulator.rng_mut()
    }
}

impl<S: StateVectorSimulator + 'static> QuantumEngine for StateVectorEngine<S>
where
    <S as RngManageable>::Rng: Clone,
{
    fn set_seed(&mut self, seed: u64) {
        let rng = <S as RngManageable>::Rng::seed_from_u64(seed);
        self.simulator.set_rng(rng);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A quantum engine that uses a stabilizer simulator
#[derive(Debug, Clone)]
pub struct SparseStabEngine {
    simulator: SparseStab,
}

impl SparseStabEngine {
    /// Create a new stabilizer engine with the specified number of qubits
    #[must_use]
    pub fn new(num_qubits: usize) -> Self {
        Self {
            simulator: SparseStab::new(num_qubits),
        }
    }

    /// Create a new stabilizer engine with a specific seed
    ///
    /// # Arguments
    /// * `num_qubits` - Number of qubits in the system
    /// * `seed` - Seed value for the random number generator
    #[must_use]
    pub fn with_seed(num_qubits: usize, seed: u64) -> Self {
        Self {
            simulator: SparseStab::with_seed(num_qubits, seed),
        }
    }
}

impl Engine for SparseStabEngine {
    type Input = ByteMessage;
    type Output = ByteMessage;

    fn process(&mut self, message: Self::Input) -> Result<Self::Output, PecosError> {
        process_clifford_message(&mut self.simulator, &message)
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        self.simulator.reset();
        Ok(())
    }
}

impl RngManageable for SparseStabEngine {
    type Rng = <SparseStab as RngManageable>::Rng;

    fn set_rng(&mut self, rng: Self::Rng) {
        self.simulator.set_rng(rng);
    }

    /// Get a read-only reference to the internal random number generator
    ///
    /// This method delegates to the underlying simulator's RNG
    ///
    /// # Returns
    /// A reference to the internal RNG
    fn rng(&self) -> &Self::Rng {
        self.simulator.rng()
    }

    /// Get a mutable reference to the internal random number generator
    ///
    /// This method delegates to the underlying simulator's RNG
    ///
    /// # Returns
    /// A mutable reference to the internal RNG
    fn rng_mut(&mut self) -> &mut Self::Rng {
        self.simulator.rng_mut()
    }
}

impl QuantumEngine for SparseStabEngine {
    fn set_seed(&mut self, seed: u64) {
        // Create a new RNG with the given seed
        let rng = <SparseStab as RngManageable>::Rng::seed_from_u64(seed);

        // Set the simulator's RNG
        self.simulator.set_rng(rng);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// Stabilizer Engine (wraps the recommended Stabilizer type)
// ============================================================================

/// A quantum engine that uses the recommended [`Stabilizer`] simulator.
///
/// This tracks whatever implementation `Stabilizer` selects internally.
/// Prefer this over `SparseStabEngine` for new code.
#[derive(Debug, Clone)]
pub struct StabilizerEngine {
    simulator: Stabilizer,
}

impl StabilizerEngine {
    #[must_use]
    pub fn new(num_qubits: usize) -> Self {
        Self {
            simulator: Stabilizer::new(num_qubits),
        }
    }

    #[must_use]
    pub fn with_seed(num_qubits: usize, seed: u64) -> Self {
        Self {
            simulator: Stabilizer::with_seed(num_qubits, seed),
        }
    }
}

impl Engine for StabilizerEngine {
    type Input = ByteMessage;
    type Output = ByteMessage;

    fn process(&mut self, message: Self::Input) -> Result<Self::Output, PecosError> {
        process_clifford_message(&mut self.simulator, &message)
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        self.simulator.reset();
        Ok(())
    }
}

impl RngManageable for StabilizerEngine {
    type Rng = <Stabilizer as RngManageable>::Rng;

    fn set_rng(&mut self, rng: Self::Rng) {
        self.simulator.set_rng(rng);
    }

    fn rng(&self) -> &Self::Rng {
        self.simulator.rng()
    }

    fn rng_mut(&mut self) -> &mut Self::Rng {
        self.simulator.rng_mut()
    }
}

impl QuantumEngine for StabilizerEngine {
    fn set_seed(&mut self, seed: u64) {
        let rng = <Stabilizer as RngManageable>::Rng::seed_from_u64(seed);
        self.simulator.set_rng(rng);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// StabVec Engine
// ============================================================================

/// A quantum engine that uses the `StabVec` simulator.
///
/// Supports all Clifford gates plus arbitrary rotation gates (RZ, RX, RY, RZZ, etc.)
/// via sum-over-Cliffords decomposition. More efficient than state vector for
/// circuits with many qubits and few non-Clifford gates.
#[derive(Debug, Clone)]
pub struct StabVecEngine {
    simulator: StabVec,
}

impl StabVecEngine {
    /// Create a new `StabVec` engine with the specified number of qubits.
    #[must_use]
    pub fn new(num_qubits: usize) -> Self {
        Self {
            simulator: StabVec::new(num_qubits),
        }
    }

    /// Create with a specific seed.
    #[must_use]
    pub fn with_seed(num_qubits: usize, seed: u64) -> Self {
        Self {
            simulator: StabVec::new_with_seed(num_qubits, seed),
        }
    }
}

impl Engine for StabVecEngine {
    type Input = ByteMessage;
    type Output = ByteMessage;

    fn process(&mut self, message: Self::Input) -> Result<Self::Output, PecosError> {
        process_general_message(&mut self.simulator, &message)
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        self.simulator.reset();
        Ok(())
    }
}

impl RngManageable for StabVecEngine {
    type Rng = PecosRng;

    fn set_rng(&mut self, rng: Self::Rng) {
        self.simulator.set_rng(rng);
    }

    fn rng(&self) -> &Self::Rng {
        self.simulator.rng()
    }

    fn rng_mut(&mut self) -> &mut Self::Rng {
        self.simulator.rng_mut()
    }
}

impl QuantumEngine for StabVecEngine {
    fn set_seed(&mut self, seed: u64) {
        let rng = PecosRng::seed_from_u64(seed);
        self.simulator.set_rng(rng);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ============================================================================
// Density Matrix Engine
// ============================================================================

/// A quantum engine that uses the density matrix simulator.
///
/// Supports all Clifford gates plus arbitrary rotation gates. Uses the
/// Choi-Jamiolkowski isomorphism to represent an N-qubit density matrix
/// as a 2N-qubit state vector, enabling simulation of mixed states and noise.
#[derive(Debug, Clone)]
pub struct DensityMatrixEngine {
    simulator: DensityMatrix,
}

impl DensityMatrixEngine {
    /// Create a new density matrix engine with the specified number of qubits.
    #[must_use]
    pub fn new(num_qubits: usize) -> Self {
        Self {
            simulator: DensityMatrix::new(num_qubits),
        }
    }

    /// Create with a specific seed.
    #[must_use]
    pub fn with_seed(num_qubits: usize, seed: u64) -> Self {
        Self {
            simulator: DensityMatrix::with_seed(num_qubits, seed),
        }
    }
}

impl Engine for DensityMatrixEngine {
    type Input = ByteMessage;
    type Output = ByteMessage;

    fn process(&mut self, message: Self::Input) -> Result<Self::Output, PecosError> {
        process_general_message(&mut self.simulator, &message)
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        self.simulator.reset();
        Ok(())
    }
}

impl RngManageable for DensityMatrixEngine {
    type Rng = PecosRng;

    fn set_rng(&mut self, rng: Self::Rng) {
        self.simulator.set_rng(rng);
    }

    fn rng(&self) -> &Self::Rng {
        self.simulator.rng()
    }

    fn rng_mut(&mut self) -> &mut Self::Rng {
        self.simulator.rng_mut()
    }
}

impl QuantumEngine for DensityMatrixEngine {
    fn set_seed(&mut self, seed: u64) {
        let rng = PecosRng::seed_from_u64(seed);
        self.simulator.set_rng(rng);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A quantum engine that uses a coin toss simulator
///
/// This engine ignores all quantum gates and returns random measurement results.
/// Useful for testing classical control logic without quantum overhead.
#[derive(Debug, Clone)]
pub struct CoinTossEngine {
    simulator: CoinToss,
}

impl CoinTossEngine {
    /// Create a new coin toss engine with the specified number of qubits
    #[must_use]
    pub fn new(num_qubits: usize) -> Self {
        Self {
            simulator: CoinToss::new(num_qubits),
        }
    }

    /// Create a new coin toss engine with a specific seed
    #[must_use]
    pub fn with_seed(num_qubits: usize, seed: u64) -> Self {
        Self {
            simulator: CoinToss::with_seed(num_qubits, Some(seed)),
        }
    }

    /// Create a new coin toss engine with custom probability
    #[must_use]
    pub fn with_prob(num_qubits: usize, prob: f64) -> Self {
        Self {
            simulator: CoinToss::with_prob(num_qubits, prob),
        }
    }

    /// Create a new coin toss engine with custom probability and seed
    #[must_use]
    pub fn with_prob_and_seed(num_qubits: usize, prob: f64, seed: u64) -> Self {
        Self {
            simulator: CoinToss::with_prob_and_seed(num_qubits, prob, Some(seed)),
        }
    }
}

impl Engine for CoinTossEngine {
    type Input = ByteMessage;
    type Output = ByteMessage;

    fn process(&mut self, message: Self::Input) -> Result<Self::Output, PecosError> {
        let batch = message.quantum_ops()?;
        for cmd in &batch {
            check_qubit_capacity(cmd.gate_type, &cmd.qubits, self.simulator.num_qubits())?;
        }

        let mut measurements = Vec::new();
        for cmd in &batch {
            match cmd.gate_type {
                gate if gate.is_detection() => {
                    measurements.extend(std::iter::repeat_n(0, cmd.qubits.len()));
                }
                // All gates are no-ops for CoinToss - only measurements matter
                GateType::MZ
                | GateType::MeasureZLeaked
                | GateType::MeasureZLost
                | GateType::MeasureZLeakedLost
                | GateType::MeasureFree
                | GateType::MPZ => {
                    for q in &cmd.qubits {
                        debug!("CoinToss: Processing measurement on qubit {q:?}");
                        let meas_ids = self.simulator.mz(&[*q]);
                        for meas_id in &meas_ids {
                            let outcome = u32::from(meas_id.outcome);
                            measurements.push(outcome);
                        }
                    }
                }
                // All other gates are ignored
                _ => {}
            }
        }

        // Create a message with the measurement results
        let mut builder = ByteMessage::outcomes_builder();
        let outcomes: Vec<usize> = measurements.iter().map(|&m| m as usize).collect();
        builder.add_outcomes(&outcomes);

        Ok(builder.build())
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        self.simulator.reset();
        Ok(())
    }
}

impl RngManageable for CoinTossEngine {
    type Rng = <CoinToss as RngManageable>::Rng;

    fn set_rng(&mut self, rng: Self::Rng) {
        self.simulator.set_rng(rng);
    }

    fn rng(&self) -> &Self::Rng {
        self.simulator.rng()
    }

    fn rng_mut(&mut self) -> &mut Self::Rng {
        self.simulator.rng_mut()
    }
}

impl QuantumEngine for CoinTossEngine {
    fn set_seed(&mut self, seed: u64) {
        self.simulator.set_seed(seed);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Creates a new quantum engine that supports both Clifford gates and arbitrary rotation gates
///
/// This factory function creates a new `StateVecEngine` and returns it as a boxed `QuantumEngine`
/// trait object, allowing for polymorphic usage.
///
/// # Parameters
/// * `simulator` - A state vector simulator
///
/// # Returns
/// A boxed `QuantumEngine` trait object
#[must_use]
pub fn new_quantum_engine_arbitrary_qgate(simulator: StateVec) -> Box<dyn QuantumEngine> {
    Box::new(StateVecEngine { simulator })
}

/// Creates a new quantum engine with a specific seed
///
/// This factory function creates a new `StateVecEngine` with a specific seed
/// and returns it as a boxed `QuantumEngine` trait object.
///
/// # Parameters
/// * `num_qubits` - Number of qubits in the system
/// * `seed` - Seed value for the random number generator
///
/// # Returns
/// A boxed `QuantumEngine` trait object
#[must_use]
pub fn new_quantum_engine_with_seed(num_qubits: usize, seed: u64) -> Box<dyn QuantumEngine> {
    Box::new(StateVecEngine::with_seed(num_qubits, seed))
}

/// Creates a new stabilizer quantum engine
///
/// This factory function creates a new `SparseStabEngine` and returns it as a boxed `QuantumEngine`
/// trait object, allowing for polymorphic usage.
///
/// # Parameters
/// * `num_qubits` - Number of qubits in the system
///
/// # Returns
/// A boxed `QuantumEngine` trait object
#[must_use]
pub fn new_stabilizer_engine(num_qubits: usize) -> Box<dyn QuantumEngine> {
    Box::new(SparseStabEngine::new(num_qubits))
}

/// Creates a new stabilizer quantum engine with a specific seed
///
/// This factory function creates a new `SparseStabEngine` with a specific seed
/// and returns it as a boxed `QuantumEngine` trait object.
///
/// # Parameters
/// * `num_qubits` - Number of qubits in the system
/// * `seed` - Seed value for the random number generator
///
/// # Returns
/// A boxed `QuantumEngine` trait object
#[must_use]
pub fn new_stabilizer_engine_with_seed(num_qubits: usize, seed: u64) -> Box<dyn QuantumEngine> {
    Box::new(SparseStabEngine::with_seed(num_qubits, seed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::byte_message::ByteMessageBuilder;
    use pecos_core::Angle64;
    use std::f64::consts::FRAC_1_SQRT_2;

    #[derive(Clone, Debug)]
    struct MeasurementRecorder {
        batches: Vec<Vec<QubitId>>,
        rng: PecosRng,
    }

    impl QuantumSimulator for MeasurementRecorder {
        fn reset(&mut self) -> &mut Self {
            self.batches.clear();
            self
        }
        fn num_qubits(&self) -> usize {
            4
        }
    }

    impl CliffordGateable for MeasurementRecorder {
        fn h(&mut self, _: &[QubitId]) -> &mut Self {
            panic!("unexpected H")
        }
        fn sz(&mut self, _: &[QubitId]) -> &mut Self {
            panic!("unexpected SZ")
        }
        fn cx(&mut self, _: &[(QubitId, QubitId)]) -> &mut Self {
            panic!("unexpected CX")
        }
        fn mz(&mut self, qubits: &[QubitId]) -> Vec<pecos_simulators::MeasurementResult> {
            assert_eq!(
                pecos_core::duplicate_qubits(qubits.iter().map(|q| q.0)),
                [] as [usize; 0]
            );
            self.batches.push(qubits.to_vec());
            qubits
                .iter()
                .map(|q| pecos_simulators::MeasurementResult {
                    outcome: q.0 % 2 == 1,
                    is_deterministic: true,
                })
                .collect()
        }
    }

    impl ArbitraryRotationGateable for MeasurementRecorder {
        fn rx(&mut self, _: Angle64, _: &[QubitId]) -> &mut Self {
            panic!("unexpected RX")
        }
        fn rz(&mut self, _: Angle64, _: &[QubitId]) -> &mut Self {
            panic!("unexpected RZ")
        }
        fn rzz(&mut self, _: Angle64, _: &[(QubitId, QubitId)]) -> &mut Self {
            panic!("unexpected RZZ")
        }
    }

    impl ChannelDispatch for MeasurementRecorder {
        fn apply_channel_expr(&mut self, _: &ChannelExpr) -> Result<(), PecosError> {
            panic!("unexpected channel")
        }
    }

    impl RngManageable for MeasurementRecorder {
        type Rng = PecosRng;
        fn rng(&self) -> &Self::Rng {
            &self.rng
        }
        fn rng_mut(&mut self) -> &mut Self::Rng {
            &mut self.rng
        }
        fn set_rng(&mut self, rng: Self::Rng) {
            self.rng = rng;
        }
    }

    impl StateVectorSimulator for MeasurementRecorder {
        fn create(_: usize) -> Self {
            Self::create_with_seed(4, 0)
        }
        fn create_with_seed(_: usize, seed: u64) -> Self {
            Self {
                batches: Vec::new(),
                rng: PecosRng::seed_from_u64(seed),
            }
        }
    }

    #[test]
    fn measurement_coalescing_preserves_disjoint_batches_and_order() {
        for path in 0..3 {
            for kinds in [
                [GateType::MZ; 4],
                [
                    GateType::MZ,
                    GateType::MeasureZLeaked,
                    GateType::MeasureZLost,
                    GateType::MeasureZLeakedLost,
                ],
            ] {
                // The three- and four-command cases need each later group to look
                // ahead, so they check that a group's flags are set at its start
                // and cleared when it ends.
                for (commands, expected) in [
                    (vec![vec![0], vec![0]], vec![vec![0], vec![0]]),
                    (
                        vec![vec![0, 1], vec![2], vec![1], vec![3]],
                        vec![vec![0, 1, 2], vec![1, 3]],
                    ),
                    (
                        vec![vec![0], vec![0], vec![0]],
                        vec![vec![0], vec![0], vec![0]],
                    ),
                    (
                        vec![vec![0], vec![1], vec![0], vec![1]],
                        vec![vec![0, 1], vec![0, 1]],
                    ),
                ] {
                    let mut builder = ByteMessage::quantum_operations_builder();
                    for (qubits, kind) in commands.iter().zip(kinds) {
                        builder.add_gate_command(&Gate::simple(
                            kind,
                            qubits.iter().copied().map(QubitId).collect::<Vec<_>>(),
                        ));
                    }
                    let message = builder.build();
                    let mut recorder = MeasurementRecorder::create(4);
                    let result = match path {
                        0 => process_clifford_message(&mut recorder, &message).unwrap(),
                        1 => process_general_message(&mut recorder, &message).unwrap(),
                        _ => {
                            let mut engine = StateVectorEngine {
                                simulator: recorder,
                            };
                            let result = engine.process(message).unwrap();
                            recorder = engine.simulator;
                            result
                        }
                    };
                    assert_eq!(
                        recorder.batches,
                        expected
                            .into_iter()
                            .map(|qs| qs.into_iter().map(QubitId).collect::<Vec<_>>())
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(
                        result.outcomes().unwrap(),
                        commands
                            .iter()
                            .flatten()
                            .map(|q| u32::from(q % 2 == 1))
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    fn scheduled_backend_rejects_detection_after_validation() {
        for clifford in [false, true] {
            for kind in [
                GateType::DetectLeaked,
                GateType::DetectLost,
                GateType::DetectLeakedLost,
            ] {
                let backend = ScheduledBackend {
                    capacity: 1,
                    clifford,
                };
                let error = backend
                    .validate(&[Gate::simple(kind, vec![0.into()])], false)
                    .unwrap_err()
                    .to_string();
                assert!(error.contains(&format!("{kind} is a non-collapsing detect gate")));
                let error = backend
                    .validate(&[Gate::simple(kind, vec![1.into()])], false)
                    .unwrap_err()
                    .to_string();
                assert!(!error.contains("is a non-collapsing detect gate"));
            }
        }
    }

    #[test]
    fn scheduled_backend_rejects_unencoded_heralds() {
        for clifford in [false, true] {
            let backend = ScheduledBackend {
                capacity: 1,
                clifford,
            };
            backend
                .validate(&[Gate::measure_z_leaked(&[0])], false)
                .unwrap();
            for flavor in [GateType::MeasureZLost, GateType::MeasureZLeakedLost] {
                let error = backend
                    .validate(&[Gate::simple(flavor, vec![0.into()])], false)
                    .expect_err("scheduled wire has no opcode for this herald")
                    .to_string();
                assert!(error.contains(&flavor.to_string()), "{error}");
                assert!(
                    error.contains(
                        "use MeasureZLeaked (which cannot herald loss) or a non-scheduled engine"
                    ),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn composite_gates_are_exact_in_both_engine_dispatchers() {
        for gt in [
            GateType::CH,
            GateType::CS,
            GateType::CSdg,
            GateType::CCX,
            GateType::CCZ,
        ] {
            let n = gt.quantum_arity();
            let qubits: Vec<_> = (0..n).map(QubitId).collect();
            for input in 0..=(1 << n) {
                let mut prep = ByteMessage::quantum_operations_builder();
                if input == 1 << n {
                    prep.h(&(0..n).collect::<Vec<_>>());
                } else {
                    for &q in &qubits {
                        if input & (1 << q.index()) != 0 {
                            prep.x(&[q.index()]);
                        }
                    }
                }
                let prep = prep.build();
                let mut engine = DenseStateVecEngine::new(n);
                engine.process(prep.clone()).unwrap();
                let mut expected = engine.simulator.state().clone();
                let before = expected.clone();
                for (i, amplitude) in expected.iter_mut().enumerate() {
                    match gt {
                        GateType::CH if i & 1 != 0 => {
                            let low = i & !2;
                            *amplitude = (before[low]
                                + before[low | 2] * if i == low { 1.0 } else { -1.0 })
                                * FRAC_1_SQRT_2;
                        }
                        GateType::CCX if i & 3 == 3 => *amplitude = before[i ^ 4],
                        GateType::CS if i == 3 => {
                            amplitude.re = -before[i].im;
                            amplitude.im = before[i].re;
                        }
                        GateType::CSdg if i == 3 => {
                            amplitude.re = before[i].im;
                            amplitude.im = -before[i].re;
                        }
                        GateType::CCZ if i == 7 => *amplitude = -before[i],
                        _ => {}
                    }
                }
                let mut message = ByteMessage::quantum_operations_builder();
                message.add_gate_command(&Gate::simple(gt, qubits.clone()));
                let message = message.build();
                engine.process(message.clone()).unwrap();
                let mut general = StabVec::new(n);
                process_general_message(&mut general, &prep).unwrap();
                process_general_message(&mut general, &message).unwrap();
                for state in [engine.simulator.state().clone(), general.state_vector()] {
                    for (a, b) in state.iter().zip(&expected) {
                        assert!((*a - *b).norm() < 1e-13, "{gt}, input {input}: {a} != {b}");
                    }
                }
                assert!(SparseStabEngine::new(n).process(message).is_err());
            }
        }
    }

    #[test]
    fn clifford_admission_matches_dispatch_for_every_gate_type() {
        for kind in (0..=u8::MAX).filter_map(|b| GateType::try_from(b).ok()) {
            let gate = if kind == GateType::Channel {
                Gate::channel(pecos_core::channel::Depolarizing(0.25, 0))
            } else {
                Gate::new(
                    kind,
                    vec![Angle64::QUARTER_TURN; kind.angle_arity()],
                    vec![0.0; kind.classical_arity() - kind.angle_arity()],
                    (0..kind.quantum_arity()).map(QubitId).collect::<Vec<_>>(),
                )
            };
            gate.validate().unwrap();
            let admitted = admit_clifford_gate(&gate);
            // Bypass admission so a missing kind cannot hide a working dispatch arm.
            let dispatched = dispatch_clifford_batch(&mut SparseStab::new(3), &[gate]);
            match dispatched {
                Ok(_) => assert!(admitted.is_ok(), "{kind:?}: {admitted:?}"),
                Err(error) => {
                    let expected = unsupported_clifford_gate(kind).to_string();
                    assert_eq!(error.to_string(), expected, "{kind:?}");
                    assert_eq!(admitted.unwrap_err().to_string(), expected, "{kind:?}");
                }
            }
        }
    }

    #[test]
    fn dispatch_validation_uses_exact_core_angle_arity() {
        let mut missing = Gate::rz(Angle64::ZERO, &[QubitId(0)]);
        missing.angles.clear();
        let err = validate_dispatch_gate(&missing).expect_err("missing angle must fail");
        assert!(
            err.to_string()
                .contains("Gate RZ expected 1 angle parameters, got 0")
        );

        let mut surplus = Gate::rz(Angle64::ZERO, &[QubitId(0)]);
        surplus.angles.push(Angle64::ZERO);
        let err = validate_dispatch_gate(&surplus).expect_err("surplus angle must fail");
        assert!(
            err.to_string()
                .contains("Gate RZ expected 1 angle parameters, got 2")
        );
    }

    #[test]
    fn byte_message_engine_executes_conventional_t_amplitudes() {
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.h(&[0]).t(&[0]);

        let mut engine = DenseStateVecEngine::new(1);
        engine.process(builder.build()).unwrap();
        let state = engine.simulator.state();
        let expected = [(FRAC_1_SQRT_2, 0.0), (0.5, 0.5)];

        for (actual, (expected_re, expected_im)) in state.iter().zip(expected) {
            assert!(
                (actual.re - expected_re).abs() < 1e-14 && (actual.im - expected_im).abs() < 1e-14,
                "actual {actual:?}, expected ({expected_re}, {expected_im})"
            );
        }
    }

    fn state_after_phase_gates(gates: impl FnOnce(&mut ByteMessageBuilder)) -> Vec<(f64, f64)> {
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.h(&[0]);
        gates(&mut builder);

        let mut engine = DenseStateVecEngine::new(1);
        engine.process(builder.build()).unwrap();
        engine
            .simulator
            .state()
            .iter()
            .map(|amplitude| (amplitude.re, amplitude.im))
            .collect()
    }

    fn assert_amplitudes_equal(actual: &[(f64, f64)], expected: &[(f64, f64)], context: &str) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual.0 - expected.0).abs() < 1e-14 && (actual.1 - expected.1).abs() < 1e-14,
                "{context}, basis {index}: actual={actual:?}, expected={expected:?}"
            );
        }
    }

    #[test]
    fn byte_message_engine_executes_t_squared_as_exact_s() {
        let t_squared = state_after_phase_gates(|builder| {
            builder.t(&[0]).t(&[0]);
        });
        let s = state_after_phase_gates(|builder| {
            builder.sz(&[0]);
        });
        let expected = [(FRAC_1_SQRT_2, 0.0), (0.0, FRAC_1_SQRT_2)];

        assert_amplitudes_equal(&t_squared, &expected, "T^2 literal amplitudes");
        assert_amplitudes_equal(&s, &expected, "S literal amplitudes");
        assert_amplitudes_equal(&t_squared, &s, "T^2 == S");
    }

    #[test]
    fn byte_message_engine_executes_tdg_squared_as_exact_sdg() {
        let tdg_squared = state_after_phase_gates(|builder| {
            builder.tdg(&[0]).tdg(&[0]);
        });
        let sdg = state_after_phase_gates(|builder| {
            builder.szdg(&[0]);
        });
        let expected = [(FRAC_1_SQRT_2, 0.0), (0.0, -FRAC_1_SQRT_2)];

        assert_amplitudes_equal(&tdg_squared, &expected, "Tdg^2 literal amplitudes");
        assert_amplitudes_equal(&sdg, &expected, "Sdg literal amplitudes");
        assert_amplitudes_equal(&tdg_squared, &sdg, "Tdg^2 == Sdg");
    }
}
