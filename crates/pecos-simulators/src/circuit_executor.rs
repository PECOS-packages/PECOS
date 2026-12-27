// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under
// the License.

//! Batched circuit execution for Clifford simulators and checked arbitrary-gate dispatch.
//!
//! This module provides efficient circuit execution using the full-fidelity
//! batched gate commands stored by `TickCircuit`. Instead of dispatching each
//! individual gate application, stored batched commands are applied as one
//! simulator call.
//!
//! # Performance Benefits
//!
//! - **Reduced dispatch overhead**: One match per gate type per tick, not per gate
//! - **Better cache utilization**: Qubits for same-type gates are contiguous
//! - **Simulator optimization**: Simulators can vectorize batch operations
//!
//! # Example
//!
//! ```
//! use pecos_simulators::{SparseStab, CircuitExecutor};
//! use pecos_quantum::TickCircuit;
//!
//! let mut circuit = TickCircuit::new();
//! circuit.tick().pz(&[0, 1, 2, 3]);
//! circuit.tick().h(&[0, 1, 2, 3]);
//! circuit.tick().cx(&[(0, 1), (2, 3)]);
//! circuit.tick().mz(&[0, 1, 2, 3]);
//!
//! let mut sim = SparseStab::new(4);
//! let executor = CircuitExecutor::new(&circuit);
//! executor.run(&mut sim).expect("Clifford circuit should execute");
//! ```

use crate::clifford_rotation::CliffordRotation;
use crate::{ArbitraryRotationGateable, CliffordGateable, MeasurementResult};
use pecos_core::gate_type::GateType;
use pecos_core::{Gate, QubitId};
use pecos_quantum::TickCircuit;
use smallvec::SmallVec;

mod adaptive;
pub use adaptive::{AdaptiveResult, run_adaptive, run_adaptive_deferred};

/// Convert a flat qubit slice `[c0, t0, c1, t1, ...]` to a vec of pairs.
fn flat_to_pairs(qubits: &[QubitId]) -> SmallVec<[(QubitId, QubitId); 4]> {
    qubits
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (pair[0], pair[1]))
        .collect()
}

fn flat_to_triples(qubits: &[QubitId]) -> SmallVec<[(QubitId, QubitId, QubitId); 4]> {
    qubits
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[a, b, c]| (a, b, c))
        .collect()
}

/// Executes a `TickCircuit` on a Clifford simulator using batched operations.
///
/// This executor leverages the full-fidelity batched gate commands in
/// `TickCircuit` for efficient execution with minimal dispatch overhead.
pub struct CircuitExecutor<'a> {
    /// The circuit to execute.
    circuit: &'a TickCircuit,
}

impl<'a> CircuitExecutor<'a> {
    /// Creates a new executor for the given circuit.
    #[inline]
    #[must_use]
    pub fn new(circuit: &'a TickCircuit) -> Self {
        Self { circuit }
    }

    /// Runs the circuit on a Clifford simulator.
    ///
    /// Returns measurement results collected during execution.
    ///
    /// # Errors
    ///
    /// Returns an error when a gate has the wrong angle arity, a rotation is
    /// non-Clifford, an operand exceeds simulator capacity, or the simulator does not support
    /// the gate. Capacity is checked for the whole circuit before any gate is applied.
    pub fn run<S: CliffordGateable>(&self, sim: &mut S) -> Result<Vec<MeasurementResult>, String> {
        if let Some(capacity) = sim.qubit_capacity() {
            for (_, tick) in self.circuit.iter_ticks() {
                for batch in tick.iter_gate_batches() {
                    check_gate_capacity(batch.as_gate(), capacity)?;
                }
            }
        }
        let mut measurements = Vec::new();

        for (_tick_idx, tick) in self.circuit.iter_ticks() {
            for batch in tick.iter_gate_batches() {
                Self::execute_gate_batch(sim, batch.as_gate(), &mut measurements)?;
            }
        }

        Ok(measurements)
    }

    /// Executes a single full-fidelity batched gate command.
    ///
    /// This is the core dispatch function - one match per batch, not per gate.
    #[inline]
    fn execute_gate_batch<S: CliffordGateable>(
        sim: &mut S,
        batch: &Gate,
        measurements: &mut Vec<MeasurementResult>,
    ) -> Result<(), String> {
        execute_gate_command(sim, batch, measurements)
    }
}

/// Applies one gate command to a Clifford simulator after checking it.
///
/// This is the checked entry point for code that drives a simulator directly.
/// The [`CliffordGateable`] and [`CliffordRotation`] methods do not check that
/// a batch is free of repeated qubits; their callers must ensure it. This
/// function checks every operand against [`QuantumSimulator::qubit_capacity`]
/// and runs [`Gate::validate`], which rejects repeated qubits, before it
/// dispatches the gate. It covers the gate types that [`GateType`] names and
/// Clifford dispatch supports. For non-Clifford angles on a simulator that
/// implements [`ArbitraryRotationGateable`], use [`try_apply_any_gate`].
/// Measurement outcomes are appended to `measurements` in operand order.
///
/// [`QuantumSimulator::qubit_capacity`]: crate::QuantumSimulator::qubit_capacity
///
/// # Errors
///
/// Returns an error before applying anything when:
/// - an operand exceeds simulator capacity;
/// - [`Gate::validate`] rejects the gate, for example for a repeated qubit, the
///   wrong angle count, or a qubit count that is not a multiple of its arity;
/// - the gate type is not supported by Clifford dispatch: `T`, `Tdg` and the
///   composites `CH`, `CS`, `CSdg`, `CCX` and `CCZ` (use
///   [`try_apply_any_gate`]), `Channel`, and engine bookkeeping types such as
///   `QFree`;
/// - a rotation is not recognized as Clifford. Each angle must lie on the
///   Clifford grid (a multiple of pi/2, within the snapping tolerance) on its
///   own, so some parameterizations that are Clifford as a whole, such as
///   `U(pi, 0.3, 0.3)`, are rejected.
///
/// # Examples
///
/// ```rust
/// use pecos_core::{Gate, QubitId};
/// use pecos_simulators::{SparseStab, try_apply_gate};
///
/// let mut sim = SparseStab::new(3);
/// let mut measurements = Vec::new();
/// try_apply_gate(&mut sim, &Gate::h(&[QubitId(0)]), &mut measurements).unwrap();
///
/// // Overlapping pairs in one batch are rejected before anything runs.
/// let overlapping = Gate::cx(&[(QubitId(1), QubitId(2)), (QubitId(0), QubitId(1))]);
/// assert!(try_apply_gate(&mut sim, &overlapping, &mut measurements).is_err());
/// ```
pub fn try_apply_gate<S: CliffordGateable>(
    sim: &mut S,
    gate: &Gate,
    measurements: &mut Vec<MeasurementResult>,
) -> Result<(), String> {
    if let Some(capacity) = sim.qubit_capacity() {
        check_gate_capacity(gate, capacity)?;
    }
    // `execute_gate_command` runs `Gate::validate` before touching the simulator.
    execute_gate_command(sim, gate, measurements)
}

/// Applies one gate command to a simulator supporting arbitrary rotations after checking it.
///
/// Checks every operand against [`QuantumSimulator::qubit_capacity`] and runs
/// [`Gate::validate`] exactly once before dispatch, rejecting repeated qubits.
/// Angles need not be Clifford. `CH`, `CS`, `CSdg`, `CCX` and `CCZ` go to the
/// matching [`ArbitraryRotationGateable`] methods. Measurements are appended in
/// operand order.
///
/// [`QuantumSimulator::qubit_capacity`]: crate::QuantumSimulator::qubit_capacity
///
/// # Errors
///
/// Returns an error before applying anything when:
/// - an operand exceeds simulator capacity;
/// - [`Gate::validate`] rejects repeated qubits, incorrect angle counts, invalid
///   qubit counts, or other malformed payloads;
/// - the gate type is not supported by this dispatch: `Channel`, and engine
///   bookkeeping types such as `QFree`.
///
/// # Examples
///
/// ```rust
/// use pecos_core::{Gate, QubitId, radians};
/// use pecos_simulators::{StateVec, try_apply_any_gate};
/// let mut sim = StateVec::new(3);
/// let mut measurements = Vec::new();
/// try_apply_any_gate(&mut sim, &Gate::rz(radians!(0.3), &[QubitId(0)]),
///     &mut measurements).unwrap();
/// let overlapping = Gate::rzz(radians!(0.3),
///     &[(QubitId(1), QubitId(2)), (QubitId(0), QubitId(1))]);
/// assert!(try_apply_any_gate(&mut sim, &overlapping, &mut measurements).is_err());
/// ```
pub fn try_apply_any_gate<S: ArbitraryRotationGateable>(
    sim: &mut S,
    gate: &Gate,
    measurements: &mut Vec<MeasurementResult>,
) -> Result<(), String> {
    if let Some(capacity) = sim.qubit_capacity() {
        check_gate_capacity(gate, capacity)?;
    }
    gate.validate()?;
    let qubits = gate.qubits.as_slice();
    match gate.gate_type {
        GateType::CH => {
            sim.ch(&flat_to_pairs(qubits));
        }
        GateType::CS => {
            sim.cs(&flat_to_pairs(qubits));
        }
        GateType::CSdg => {
            sim.csdg(&flat_to_pairs(qubits));
        }
        GateType::CCX => {
            sim.ccx(&flat_to_triples(qubits));
        }
        GateType::CCZ => {
            sim.ccz(&flat_to_triples(qubits));
        }
        GateType::RZ => {
            sim.rz(gate.angles[0], qubits);
        }
        GateType::RX => {
            sim.rx(gate.angles[0], qubits);
        }
        GateType::RY => {
            sim.ry(gate.angles[0], qubits);
        }
        GateType::RZZ => {
            sim.rzz(gate.angles[0], &flat_to_pairs(qubits));
        }
        GateType::RXX => {
            sim.rxx(gate.angles[0], &flat_to_pairs(qubits));
        }
        GateType::RYY => {
            sim.ryy(gate.angles[0], &flat_to_pairs(qubits));
        }
        GateType::RXYXY2Q => {
            sim.rxyxy2q(gate.angles[0], gate.angles[1], &flat_to_pairs(qubits));
        }
        GateType::RXY1Q => {
            sim.rxy1q(gate.angles[0], gate.angles[1], qubits);
        }
        GateType::U => {
            sim.u(gate.angles[0], gate.angles[1], gate.angles[2], qubits);
        }
        GateType::RXXRYYRZZ => {
            sim.rxxryyrzz(
                gate.angles[0],
                gate.angles[1],
                gate.angles[2],
                &flat_to_pairs(qubits),
            );
        }
        GateType::U2q => {
            let before = [
                [gate.angles[0], gate.angles[1], gate.angles[2]],
                [gate.angles[3], gate.angles[4], gate.angles[5]],
            ];
            let interaction = [gate.angles[6], gate.angles[7], gate.angles[8]];
            let after = [
                [gate.angles[9], gate.angles[10], gate.angles[11]],
                [gate.angles[12], gate.angles[13], gate.angles[14]],
            ];
            sim.u2q(before, interaction, after, &flat_to_pairs(qubits));
        }
        GateType::T => {
            sim.t(qubits);
        }
        GateType::Tdg => {
            sim.tdg(qubits);
        }
        _ => return dispatch_gate_command(sim, gate, measurements),
    }
    Ok(())
}

/// Rejects a gate whose operands do not fit a simulator holding `capacity` qubits.
fn check_gate_capacity(gate: &Gate, capacity: usize) -> Result<(), String> {
    for qubit in &gate.qubits {
        if qubit.index() >= capacity {
            return Err(format!(
                "Gate {:?} targets qubit {} but the simulator holds {capacity} qubits; {}",
                gate.gate_type,
                qubit.index(),
                crate::qubit_validation::qubit_index_remedy(qubit.index(), capacity)
            ));
        }
    }
    Ok(())
}

/// Executes one full-fidelity `TickCircuit` gate command on a simulator.
#[inline]
fn execute_gate_command<S: CliffordGateable>(
    sim: &mut S,
    gate: &Gate,
    measurements: &mut Vec<MeasurementResult>,
) -> Result<(), String> {
    gate.validate()?;
    dispatch_gate_command(sim, gate, measurements)
}

/// Dispatches an already validated command.
fn dispatch_gate_command<S: CliffordGateable>(
    sim: &mut S,
    gate: &Gate,
    measurements: &mut Vec<MeasurementResult>,
) -> Result<(), String> {
    let qubits = gate.qubits.as_slice();

    match gate.gate_type {
        GateType::I => {
            sim.identity(qubits);
        }
        GateType::X => {
            sim.x(qubits);
        }
        GateType::Y => {
            sim.y(qubits);
        }
        GateType::Z => {
            sim.z(qubits);
        }
        GateType::H => {
            sim.h(qubits);
        }
        GateType::F => {
            sim.f(qubits);
        }
        GateType::Fdg => {
            sim.fdg(qubits);
        }
        GateType::SX => {
            sim.sx(qubits);
        }
        GateType::SXdg => {
            sim.sxdg(qubits);
        }
        GateType::SY => {
            sim.sy(qubits);
        }
        GateType::SYdg => {
            sim.sydg(qubits);
        }
        GateType::SZ => {
            sim.sz(qubits);
        }
        GateType::SZdg => {
            sim.szdg(qubits);
        }
        GateType::CX => {
            let pairs = flat_to_pairs(qubits);
            sim.cx(&pairs);
        }
        GateType::CY => {
            let pairs = flat_to_pairs(qubits);
            sim.cy(&pairs);
        }
        GateType::CZ => {
            let pairs = flat_to_pairs(qubits);
            sim.cz(&pairs);
        }
        GateType::SXX => {
            let pairs = flat_to_pairs(qubits);
            sim.sxx(&pairs);
        }
        GateType::SXXdg => {
            let pairs = flat_to_pairs(qubits);
            sim.sxxdg(&pairs);
        }
        GateType::SYY => {
            let pairs = flat_to_pairs(qubits);
            sim.syy(&pairs);
        }
        GateType::SYYdg => {
            let pairs = flat_to_pairs(qubits);
            sim.syydg(&pairs);
        }
        GateType::SZZ => {
            let pairs = flat_to_pairs(qubits);
            sim.szz(&pairs);
        }
        GateType::SZZdg => {
            let pairs = flat_to_pairs(qubits);
            sim.szzdg(&pairs);
        }
        GateType::SWAP => {
            let pairs = flat_to_pairs(qubits);
            sim.swap(&pairs);
        }
        GateType::PX => {
            sim.pz(qubits);
            sim.h(qubits);
        }
        GateType::PZ | GateType::QAlloc => {
            sim.pz(qubits);
        }
        GateType::MX => {
            measurements.extend(sim.mx(qubits));
        }
        GateType::MZ | GateType::MeasureFree => {
            measurements.extend(sim.mz(qubits));
        }
        GateType::MPZ => {
            measurements.extend(sim.mpz(qubits));
        }
        GateType::Idle => {}
        GateType::RZ => {
            sim.try_rz(gate.angles[0], qubits)?;
        }
        GateType::RX => {
            sim.try_rx(gate.angles[0], qubits)?;
        }
        GateType::RY => {
            sim.try_ry(gate.angles[0], qubits)?;
        }
        GateType::RZZ => {
            sim.try_rzz(gate.angles[0], &flat_to_pairs(qubits))?;
        }
        GateType::RXX => {
            sim.try_rxx(gate.angles[0], &flat_to_pairs(qubits))?;
        }
        GateType::RYY => {
            sim.try_ryy(gate.angles[0], &flat_to_pairs(qubits))?;
        }
        GateType::RXYXY2Q => {
            sim.try_rxyxy2q(gate.angles[0], gate.angles[1], &flat_to_pairs(qubits))?;
        }
        GateType::RXY1Q => {
            sim.try_rxy1q(gate.angles[0], gate.angles[1], qubits)?;
        }
        GateType::U => {
            sim.try_u(gate.angles[0], gate.angles[1], gate.angles[2], qubits)?;
        }
        GateType::RXXRYYRZZ => {
            sim.try_rxxryyrzz(
                gate.angles[0],
                gate.angles[1],
                gate.angles[2],
                &flat_to_pairs(qubits),
            )?;
        }
        GateType::U2q => {
            let before = [
                [gate.angles[0], gate.angles[1], gate.angles[2]],
                [gate.angles[3], gate.angles[4], gate.angles[5]],
            ];
            let interaction = [gate.angles[6], gate.angles[7], gate.angles[8]];
            let after = [
                [gate.angles[9], gate.angles[10], gate.angles[11]],
                [gate.angles[12], gate.angles[13], gate.angles[14]],
            ];
            sim.try_u2q(before, interaction, after, &flat_to_pairs(qubits))?;
        }
        // `try_apply_any_gate` applies these itself, so only Clifford dispatch
        // reaches this arm with them.
        other @ (GateType::T
        | GateType::Tdg
        | GateType::CH
        | GateType::CS
        | GateType::CSdg
        | GateType::CCX
        | GateType::CCZ) => {
            return Err(format!(
                "Gate type {other:?} is not Clifford; use try_apply_any_gate with a simulator that implements ArbitraryRotationGateable"
            ));
        }
        other => {
            return Err(format!(
                "Gate type {other:?} is not supported by gate dispatch; use an engine whose simulator supports it"
            ));
        }
    }
    Ok(())
}

// ============================================================================
// DOD/ECS-Style Execution Pipeline
// ============================================================================

/// A DOD/ECS-style execution system that processes gate batches.
///
/// A "system" in ECS terminology - a function that
/// operates on components (gate batches) to produce effects (simulator state changes).
pub trait GateSystem<S: CliffordGateable> {
    /// The gate type this system handles.
    fn gate_type(&self) -> GateType;

    /// Execute the system on a batch of qubits.
    ///
    /// The batch is not checked. The [`CliffordGateable`] batched-target
    /// precondition applies: it must not repeat a qubit.
    fn execute(&self, sim: &mut S, qubits: &[QubitId]);
}

/// Registry of gate systems for dynamic dispatch.
///
/// This enables extensible gate handling without modifying the executor.
pub struct GateSystemRegistry<S: CliffordGateable> {
    systems: Vec<Box<dyn GateSystem<S>>>,
}

impl<S: CliffordGateable> Default for GateSystemRegistry<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: CliffordGateable> GateSystemRegistry<S> {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            systems: Vec::new(),
        }
    }

    /// Registers a gate system.
    pub fn register(&mut self, system: Box<dyn GateSystem<S>>) {
        self.systems.push(system);
    }

    /// Finds a system for the given gate type.
    #[must_use]
    pub fn find(&self, gate_type: GateType) -> Option<&dyn GateSystem<S>> {
        self.systems
            .iter()
            .find(|s| s.gate_type() == gate_type)
            .map(AsRef::as_ref)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SparseStab, StabilizerTableauSimulator};
    use pecos_core::Angle64;
    use pecos_quantum::TickCircuit;
    use std::f64::consts::FRAC_1_SQRT_2;

    /// An entangled state with non-Clifford phases, so a swapped angle slot or
    /// pair order gives a different state.
    fn prepared_state() -> crate::StateVec {
        let mut sim = crate::StateVec::new(3);
        sim.h(&[QubitId(0), QubitId(1), QubitId(2)]);
        sim.rz(pecos_core::radians!(0.27), &[QubitId(0)]);
        sim.ry(pecos_core::radians!(0.41), &[QubitId(1)]);
        sim.cx(&[(QubitId(0), QubitId(1))]);
        sim
    }

    #[test]
    fn arbitrary_rotation_composites_are_phase_exact() {
        check_composites(|| crate::StateVecSoA::new(6), 1e-12);
        check_composites(|| crate::StateVecAoS::new(6), 1e-12);
        check_composites(|| crate::SparseStateVecSoA::new(6), 1e-12);
        check_composites(|| crate::SparseStateVecAoS::new(6), 1e-12);
        // Allow accumulated f32 rounding across preparation and decomposition.
        check_composites(|| crate::StateVecSoA32::new(6), 1e-6);
    }

    #[test]
    fn arbitrary_rotation_composites_reject_before_mutation() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        // Each invalid element repeats a different pair of operand slots.
        // Pair gates use only the first one's (control, target) slots.
        let invalid = [(3, 3, 4), (3, 4, 3), (4, 3, 3)];
        for name in ["ch", "cs", "csdg", "ccx", "ccz"] {
            let is_triple = name.starts_with("cc");
            let invalid = if is_triple {
                &invalid[..]
            } else {
                &invalid[..1]
            };
            for &(x, y, z) in invalid {
                let label = format!("{name} with invalid element ({x}, {y}, {z})");
                let mut sim = crate::StateVec::new(5);
                // No qubit is in an eigenstate of the first element's gate, so
                // applying that element before validating the second one shows.
                sim.h(&[QubitId(0)]);
                sim.ry(pecos_core::radians!(0.31), &[QubitId(1)]);
                sim.ry(pecos_core::radians!(0.4), &[QubitId(2)]);
                let before = sim.clone().state();
                let pairs = [(QubitId(0), QubitId(1)), (QubitId(x), QubitId(y))];
                let triples = [
                    (QubitId(0), QubitId(1), QubitId(2)),
                    (QubitId(x), QubitId(y), QubitId(z)),
                ];
                let error = catch_unwind(AssertUnwindSafe(|| match name {
                    "ch" => {
                        sim.ch(&pairs);
                    }
                    "cs" => {
                        sim.cs(&pairs);
                    }
                    "csdg" => {
                        sim.csdg(&pairs);
                    }
                    "ccx" => {
                        sim.ccx(&triples);
                    }
                    _ => {
                        sim.ccz(&triples);
                    }
                }))
                .expect_err("invalid second element must panic before applying the first");
                crate::state_vector_test_utils::assert_phase_exact_state_matches(
                    &sim.state(),
                    &before,
                    0.0,
                    &label,
                );
                let message = error.downcast_ref::<String>().unwrap();
                assert!(
                    message.contains(if is_triple { "triple" } else { "pair" }),
                    "{label}: {message}"
                );
            }
        }
    }

    fn check_composites<S: ArbitraryRotationGateable + crate::StateVectorAccess>(
        make: impl Fn() -> S,
        tolerance: f64,
    ) {
        use crate::state_vector_test_utils::assert_phase_exact_state_matches;
        let prepare = || {
            let mut sim = make();
            for q in 0..6 {
                sim.h(&[QubitId(q)]);
                sim.rz(
                    pecos_core::Angle64::try_from_radians(
                        0.17 * f64::from(u32::try_from(q + 1).unwrap()),
                    )
                    .unwrap(),
                    &[QubitId(q)],
                );
                sim.ry(pecos_core::radians!(0.23), &[QubitId(q)]);
            }
            sim.cx(&[(QubitId(0), QubitId(4)), (QubitId(2), QubitId(5))]);
            // Paulis make the sparse simulators' Pauli frame live, so their
            // frame-aware rotation paths are exercised.
            sim.x(&[QubitId(1)]);
            sim.z(&[QubitId(3)]);
            sim
        };
        let all_roles = [(2, 0, 1), (5, 3, 4)];
        for name in ["ch", "cs", "csdg", "ccx", "ccz"] {
            // A single element catches a per-element global sign that the
            // two-element batch would cancel.
            for count in 1..=all_roles.len() {
                let roles = &all_roles[..count];
                let label = format!("{name} on {count} element(s)");
                // Read the input state from an identically prepared twin:
                // reading flushes the sparse Pauli frame, which must still be
                // live in `sim` when the composite runs.
                // Basis index bit q is qubit q; see verify_single_qubit_locality.
                let mut expected = prepare().state_vector().unwrap();
                for &(a, b, c) in roles {
                    let before = expected.clone();
                    for i in 0..before.len() {
                        if i & (1 << a) == 0 {
                            continue;
                        }
                        match name {
                            "ch" => {
                                let low = i & !(1 << b);
                                expected[i] = (before[low]
                                    + before[low | (1 << b)] * if i == low { 1.0 } else { -1.0 })
                                    * FRAC_1_SQRT_2;
                            }
                            "cs" | "csdg" if i & (1 << b) != 0 => {
                                let z = before[i];
                                let sign = if name == "cs" { 1.0 } else { -1.0 };
                                expected[i].re = -sign * z.im;
                                expected[i].im = sign * z.re;
                            }
                            "ccx" if i & (1 << b) != 0 => expected[i] = before[i ^ (1 << c)],
                            "ccz" if i & (1 << b) != 0 && i & (1 << c) != 0 => {
                                expected[i] = -before[i];
                            }
                            _ => {}
                        }
                    }
                }
                let pairs: Vec<_> = roles
                    .iter()
                    .map(|&(a, b, _)| (QubitId(a), QubitId(b)))
                    .collect();
                let triples: Vec<_> = roles
                    .iter()
                    .map(|&(a, b, c)| (QubitId(a), QubitId(b), QubitId(c)))
                    .collect();
                let mut sim = prepare();
                match name {
                    "ch" => {
                        sim.ch(&pairs);
                    }
                    "cs" => {
                        sim.cs(&pairs);
                    }
                    "csdg" => {
                        sim.csdg(&pairs);
                    }
                    "ccx" => {
                        sim.ccx(&triples);
                    }
                    _ => {
                        sim.ccz(&triples);
                    }
                }
                assert_phase_exact_state_matches(
                    &sim.state_vector().unwrap(),
                    &expected,
                    tolerance,
                    &label,
                );
            }
        }
    }

    #[test]
    fn try_apply_any_gate_rotations_match_direct_calls() {
        let a = pecos_core::radians!(0.3);
        let b = pecos_core::radians!(0.7);
        let c = pecos_core::radians!(-0.2);
        let qubits = &[QubitId(0), QubitId(2)];
        let pairs = &[(QubitId(1), QubitId(0))];
        let before = [[a, b, c], [c, a, b]];
        let interaction = [b, c, a];
        let after = [[c, b, a], [a, c, b]];
        macro_rules! check {
            ($gate:expr, $method:ident($($arg:expr),*)) => {{
                let mut actual = prepared_state();
                let mut expected = prepared_state();
                expected.$method($($arg),*);
                try_apply_any_gate(&mut actual, &$gate, &mut Vec::new()).unwrap();
                crate::state_vector_test_utils::assert_phase_exact_state_matches(
                    &actual.state(), &expected.state(), 1e-10, stringify!($method));
            }};
        }
        check!(Gate::rx(a, qubits), rx(a, qubits));
        check!(Gate::ry(a, qubits), ry(a, qubits));
        check!(Gate::rz(a, qubits), rz(a, qubits));
        check!(Gate::rxx(a, pairs), rxx(a, pairs));
        check!(Gate::ryy(a, pairs), ryy(a, pairs));
        check!(Gate::rzz(a, pairs), rzz(a, pairs));
        check!(Gate::rxyxy2q(a, b, pairs), rxyxy2q(a, b, pairs));
        check!(Gate::rxy1q(a, b, qubits), rxy1q(a, b, qubits));
        check!(Gate::u(a, b, c, qubits), u(a, b, c, qubits));
        check!(Gate::rxxryyrzz(a, b, c, pairs), rxxryyrzz(a, b, c, pairs));
        check!(
            Gate::u2q(before, interaction, after, pairs),
            u2q(before, interaction, after, pairs)
        );
        check!(Gate::ch(pairs), ch(pairs));
        check!(Gate::cs(pairs), cs(pairs));
        check!(Gate::csdg(pairs), csdg(pairs));
        check!(
            Gate::ccx(&[(QubitId(2), QubitId(0), QubitId(1))]),
            ccx(&[(QubitId(2), QubitId(0), QubitId(1))])
        );
        check!(
            Gate::ccz(&[(QubitId(2), QubitId(0), QubitId(1))]),
            ccz(&[(QubitId(2), QubitId(0), QubitId(1))])
        );
        check!(Gate::t(qubits), t(qubits));
        check!(Gate::tdg(qubits), tdg(qubits));
    }

    #[test]
    fn try_apply_any_gate_rejects_before_applying() {
        let a = pecos_core::radians!(0.3);
        let pairs = &[(QubitId(1), QubitId(2)), (QubitId(0), QubitId(1))];
        let mut malformed = Gate::rz(a, &[QubitId(0)]);
        malformed.angles.clear();
        for (gate, message) in [
            (Gate::rzz(a, pairs), "duplicated qubits"),
            (
                Gate::u2q([[a; 3]; 2], [a; 3], [[a; 3]; 2], pairs),
                "duplicated qubits",
            ),
            (Gate::rx(a, &[QubitId(0), QubitId(3)]), "targets qubit 3"),
            (malformed, "expected 1 angle"),
            (
                Gate::qfree(&[QubitId(0)]),
                "Gate type QFree is not supported by gate dispatch",
            ),
        ] {
            let mut sim = prepared_state();
            let before = sim.state();
            let mut measurements = Vec::new();
            let error = try_apply_any_gate(&mut sim, &gate, &mut measurements).unwrap_err();
            assert!(error.contains(message), "{error}");
            assert!(!error.contains("try_apply_any_gate"));
            crate::state_vector_test_utils::assert_phase_exact_state_matches(
                &sim.state(),
                &before,
                0.0,
                "rejected gate",
            );
            assert!(measurements.is_empty());
        }
    }

    #[test]
    fn try_apply_any_gate_records_measurements_in_operand_order() {
        let mut sim = crate::StateVec::new(2);
        let mut measurements = Vec::new();
        try_apply_any_gate(&mut sim, &Gate::x(&[QubitId(1)]), &mut measurements).unwrap();
        for qubits in [[QubitId(1), QubitId(0)], [QubitId(0), QubitId(1)]] {
            try_apply_any_gate(&mut sim, &Gate::mz(&qubits), &mut measurements).unwrap();
        }
        assert_eq!(
            measurements.iter().map(|m| m.outcome).collect::<Vec<_>>(),
            [true, false, false, true]
        );
    }

    #[test]
    fn test_circuit_executor_basic() {
        let mut circuit = TickCircuit::new();
        circuit.tick().pz(&[0, 1]);
        circuit.tick().h(&[0]);
        circuit.tick().cx(&[(0, 1)]);
        circuit.tick().mz(&[0, 1]);

        let mut sim = SparseStab::new(2);
        let executor = CircuitExecutor::new(&circuit);
        let measurements = executor.run(&mut sim).unwrap();

        // Should have 2 measurements
        assert_eq!(measurements.len(), 2);
    }

    #[test]
    fn test_circuit_executor_batched_gates() {
        // Create a circuit with multiple gates of same type per tick
        let mut circuit = TickCircuit::new();
        circuit.tick().pz(&[0, 1, 2, 3]); // 4 preps in one batch
        circuit.tick().h(&[0, 1, 2, 3]); // 4 H gates in one batch
        circuit.tick().cx(&[(0, 1), (2, 3)]); // 2 CX gates in one batch
        circuit.tick().mz(&[0, 1, 2, 3]); // 4 measurements in one batch

        let mut sim = SparseStab::new(4);
        let executor = CircuitExecutor::new(&circuit);
        let measurements = executor.run(&mut sim).unwrap();

        // Should have 4 measurements
        assert_eq!(measurements.len(), 4);
    }

    #[test]
    fn circuit_executor_rz_quarter_turn_matches_sz() {
        let mut rotation_circuit = TickCircuit::new();
        rotation_circuit.tick().h(&[0]);
        rotation_circuit.tick().rz(Angle64::QUARTER_TURN, &[0]);

        let mut named_circuit = TickCircuit::new();
        named_circuit.tick().h(&[0]);
        named_circuit.tick().sz(&[0]);

        let mut rotation_sim = SparseStab::new(1);
        CircuitExecutor::new(&rotation_circuit)
            .run(&mut rotation_sim)
            .unwrap();
        let mut named_sim = SparseStab::new(1);
        CircuitExecutor::new(&named_circuit)
            .run(&mut named_sim)
            .unwrap();

        assert_eq!(rotation_sim.full_tableau(), named_sim.full_tableau());
    }

    #[test]
    fn circuit_executor_non_clifford_rotation_returns_error() {
        let mut circuit = TickCircuit::new();
        circuit.tick().rz(pecos_core::radians!(0.5), &[0]);

        let Err(err) = CircuitExecutor::new(&circuit).run(&mut SparseStab::new(1)) else {
            panic!("non-Clifford rotations must fail");
        };
        assert!(err.contains("is not a Clifford rotation"));
    }

    #[test]
    fn circuit_executor_rotation_with_wrong_arity_returns_error() {
        let mut gate = Gate::rz(Angle64::ZERO, &[QubitId(0)]);
        gate.angles.clear();
        let err = execute_gate_command(&mut SparseStab::new(1), &gate, &mut Vec::new())
            .expect_err("wrong rotation arity must fail");

        assert_eq!(err, "Gate RZ expected 1 angle parameters, got 0");
    }

    #[test]
    fn try_apply_gate_dispatches_and_records_measurements() {
        let mut sim = SparseStab::new(2);
        let mut measurements = Vec::new();

        try_apply_gate(&mut sim, &Gate::x(&[QubitId(1)]), &mut measurements).unwrap();
        try_apply_gate(
            &mut sim,
            &Gate::mz(&[QubitId(0), QubitId(1)]),
            &mut measurements,
        )
        .unwrap();

        let outcomes: Vec<bool> = measurements.iter().map(|m| m.outcome).collect();
        assert_eq!(outcomes, [false, true]);
        assert!(measurements.iter().all(|m| m.is_deterministic));
    }

    #[test]
    fn try_apply_gate_rejects_repeated_qubits_before_applying() {
        let rejected = [
            (
                Gate::cx(&[(QubitId(1), QubitId(2)), (QubitId(0), QubitId(1))]),
                "Gate CX requires distinct qubits within one gate command; duplicated qubits: [1]",
            ),
            (
                Gate::h(&[QubitId(0), QubitId(0)]),
                "Gate H requires distinct qubits within one gate command; duplicated qubits: [0]",
            ),
            (
                Gate::mz(&[QubitId(2), QubitId(0), QubitId(2)]),
                "Gate MZ requires distinct qubits within one gate command; duplicated qubits: [2]",
            ),
        ];
        for (gate, expected) in rejected {
            let mut sim = SparseStab::new(3);
            sim.h(&[QubitId(0)]);
            let before = sim.full_tableau();
            let mut measurements = Vec::new();

            let err = try_apply_gate(&mut sim, &gate, &mut measurements).unwrap_err();

            assert_eq!(err, expected);
            assert_eq!(sim.full_tableau(), before, "{gate:?} changed the state");
            assert!(measurements.is_empty());
        }
    }

    #[test]
    fn try_apply_gate_rejects_qubits_beyond_capacity_before_applying() {
        let mut sim = SparseStab::new(2);
        let before = sim.full_tableau();

        let err = try_apply_gate(
            &mut sim,
            &Gate::h(&[QubitId(0), QubitId(2)]),
            &mut Vec::new(),
        )
        .unwrap_err();

        assert_eq!(
            err,
            "Gate H targets qubit 2 but the simulator holds 2 qubits; use a qubit index below 2, or construct the simulator with more qubits"
        );
        assert_eq!(sim.full_tableau(), before);
    }

    #[test]
    fn try_apply_gate_rejects_unsupported_and_non_clifford_gates_before_applying() {
        let zero = [Angle64::ZERO; 3];
        // U2q applies `after`, then `interaction`, then `before`. Both earlier
        // parts are non-identity Cliffords and only `before[0]` is not, so a
        // partial application would change the state before the error.
        let late_non_clifford = Gate::u2q(
            [
                [pecos_core::radians!(0.3), Angle64::ZERO, Angle64::ZERO],
                zero,
            ],
            [Angle64::QUARTER_TURN, Angle64::ZERO, Angle64::ZERO],
            [[Angle64::ZERO, Angle64::ZERO, Angle64::QUARTER_TURN], zero],
            &[(QubitId(0), QubitId(1))],
        );
        let rejected = [
            (
                Gate::t(&[QubitId(0)]),
                "Gate type T is not Clifford; use try_apply_any_gate with a simulator that implements ArbitraryRotationGateable",
            ),
            (
                Gate::tdg(&[QubitId(0)]),
                "Gate type Tdg is not Clifford; use try_apply_any_gate with a simulator that implements ArbitraryRotationGateable",
            ),
            (late_non_clifford, "U2q is not a Clifford rotation"),
        ];
        for (gate, expected) in rejected {
            let mut sim = SparseStab::new(2);
            sim.h(&[QubitId(0)]).cx(&[(QubitId(0), QubitId(1))]);
            let before = sim.full_tableau();
            let mut measurements = Vec::new();

            let err = try_apply_gate(&mut sim, &gate, &mut measurements).unwrap_err();

            assert_eq!(err, expected);
            assert_eq!(sim.full_tableau(), before, "{gate:?} changed the state");
            assert!(measurements.is_empty());
        }
    }

    #[test]
    fn clifford_dispatch_rejects_composites() {
        for gate in [
            Gate::ch(&[(QubitId(2), QubitId(0))]),
            Gate::cs(&[(QubitId(2), QubitId(0))]),
            Gate::csdg(&[(QubitId(2), QubitId(0))]),
            Gate::ccx(&[(QubitId(2), QubitId(0), QubitId(1))]),
            Gate::ccz(&[(QubitId(2), QubitId(0), QubitId(1))]),
        ] {
            let mut sim = SparseStab::new(3);
            let before = sim.full_tableau();
            let error = try_apply_gate(&mut sim, &gate, &mut Vec::new()).unwrap_err();
            assert!(error.contains("not Clifford; use try_apply_any_gate"));
            assert_eq!(sim.full_tableau(), before);
        }
    }

    #[test]
    fn try_apply_gate_skips_capacity_for_growable_simulators() {
        let mut sim = crate::PauliProp::new();
        assert_eq!(crate::QuantumSimulator::qubit_capacity(&sim), None);

        try_apply_gate(&mut sim, &Gate::h(&[QubitId(1000)]), &mut Vec::new()).unwrap();
    }

    #[test]
    fn circuit_executor_unsupported_gate_returns_error() {
        let mut circuit = TickCircuit::new();
        circuit.tick().t(&[0]);

        let Err(err) = CircuitExecutor::new(&circuit).run(&mut SparseStab::new(1)) else {
            panic!("unsupported gates must fail without panicking");
        };
        assert!(err.contains('T'));
    }
}

#[cfg(test)]
mod capacity_tests {
    use super::*;
    use crate::{QuantumSimulator, SparseStab, StabilizerTableauSimulator};

    #[test]
    fn empty_register_reports_constructible_remedy() {
        let mut circuit = TickCircuit::new();
        circuit.tick().x(&[3]);
        let mut sim = crate::CoinToss::new(0);
        let Err(error) = CircuitExecutor::new(&circuit).run(&mut sim) else {
            panic!("empty fixed registers must reject operands");
        };
        assert_eq!(
            error,
            "Gate X targets qubit 3 but the simulator holds 0 qubits; construct it with at least 4 qubits"
        );
    }

    #[test]
    fn growing_pauli_tracker_accepts_circuits() {
        let mut circuit = TickCircuit::new();
        circuit.tick().x(&[0]);
        circuit.tick().cx(&[(0, 1)]);
        let mut sim = crate::PauliProp::new();
        assert_eq!(sim.qubit_capacity(), None);
        assert!(CircuitExecutor::new(&circuit).run(&mut sim).is_ok());
        assert_eq!(sim.qubit_capacity(), None);
    }

    #[test]
    fn growing_bitmask_tracker_accepts_circuits() {
        let mut circuit = TickCircuit::new();
        circuit.tick().x(&[0]);
        circuit.tick().cx(&[(0, 1)]);
        let mut sim = crate::BitmaskPauliProp::new();
        assert_eq!(sim.qubit_capacity(), None);
        assert!(CircuitExecutor::new(&circuit).run(&mut sim).is_ok());
        assert_eq!(sim.num_qubits(), 2);
        assert_eq!(sim.qubit_capacity(), None);
    }

    #[test]
    fn capacity_preflight_applies_nothing() {
        for bad in [2, 16383, 16384, usize::MAX] {
            for pair in [(0, bad), (bad, 0)] {
                let mut sim = SparseStab::new(2);
                let before = sim.full_tableau();
                let mut circuit = TickCircuit::new();
                circuit.tick().x(&[0]);
                circuit.tick().cx(&[pair]);
                let Err(error) = CircuitExecutor::new(&circuit).run(&mut sim) else {
                    panic!("invalid circuit must fail");
                };
                assert!(error.contains("CX"), "{error}");
                assert!(error.contains(&format!("qubit {bad}")), "{error}");
                assert!(error.contains("holds 2 qubits"), "{error}");
                assert!(error.contains("construct the simulator"), "{error}");
                assert_eq!(sim.full_tableau(), before);
            }
        }
    }

    #[test]
    fn capacity_checks_every_operand_in_a_batch() {
        let mut sim = SparseStab::new(2);
        let before = sim.full_tableau();
        let mut circuit = TickCircuit::new();
        circuit.tick().x(&[0, 2]);
        assert!(CircuitExecutor::new(&circuit).run(&mut sim).is_err());
        assert_eq!(sim.full_tableau(), before);
    }
}
