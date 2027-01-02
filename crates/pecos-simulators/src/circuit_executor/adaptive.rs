// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Single-bit classical control for Clifford DAGs.
use super::{
    CliffordGateable, Gate, GateType, MeasurementResult, check_gate_capacity, dispatch_gate_command,
};
use crate::{DenseStab, QuantumSimulator};
use core::fmt::Debug;
use pecos_quantum::{Circuit, DagCircuit};
use pecos_random::{Rng, SeedableRng};

/// Public readouts and the final classical register of one adaptive run.
#[derive(Debug)]
pub struct AdaptiveResult {
    /// Results in execution and operand order, including writes to reused bits.
    pub measurements: Vec<MeasurementResult>,
    /// Indexed by `ClassicalBitId::index`. Unwritten bits are false.
    pub classical_bits: Vec<bool>,
}

struct Step<'a> {
    gate: &'a Gate,
    condition: Option<(usize, bool)>,
    target: Option<usize>,
}

/// Execute a finite Clifford DAG on the current simulator state.
///
/// Gates run in [insertion-stable topological order](DagCircuit::insertion_stable_topological_order).
/// The classical register starts at zero on each call. A condition tests
/// the latest value **before** its gate, even when that gate overwrites
/// the same bit. Skipped gates produce no results and consume no randomness.
/// A measurement without a classical destination still returns its results.
/// Preparations keep their internal reads private.
///
/// # Example
///
/// Copy the first measurement onto a different wire with a conditional X.
///
/// ```
/// use pecos_core::{ClassicalBitId, Gate};
/// use pecos_quantum::DagCircuit;
/// use pecos_simulators::{DenseStab, run_adaptive};
///
/// let mut dag = DagCircuit::new();
/// dag.h(&[0]);
/// let bit = ClassicalBitId::new(0);
/// let read = dag.add_gate_auto_wire(Gate::mz(&[0]));
/// dag.set_measurement_target(read, bit);
/// let flip = dag.add_gate_auto_wire(Gate::x(&[1]));
/// dag.set_condition(flip, bit, true);
/// dag.mz(&[1]);
///
/// let result = run_adaptive(&mut DenseStab::new(2), &dag).unwrap();
/// assert_eq!(result.measurements[1].outcome, result.classical_bits[0]);
/// ```
///
/// # Errors
///
/// Requires a backend that reports absolute measurement outcomes.
/// Pauli propagators and placeholder measurements cannot drive feedback.
/// Preflight rejects invalid gates, gates outside the fixed Clifford
/// command set (including angle-based rotations), out-of-range operands
/// on capacity-reporting simulators, invalid classical indices and a
/// single destination attached to multiple outcomes. This checks skipped
/// gates too. Failure to reserve the classical register also returns an
/// error before any mutation. A backend that fails to return the
/// requested outcome can also report an error during execution.
pub fn run_adaptive<S: CliffordGateable>(
    sim: &mut S,
    circuit: &DagCircuit,
) -> Result<AdaptiveResult, String> {
    if !sim.supports_measurement_feedback() {
        return Err("Adaptive execution requires absolute measurement outcomes".into());
    }
    run_plan(sim, &ordered_steps(circuit)?, circuit.num_cbits())
}

/// Execute the same DAG as [`run_adaptive`] with a deferred Pauli frame.
///
/// Enabled X, Y and Z commands accumulate in two packed sign masks.
/// Measurements relabel outcomes and update the masks through collapse.
/// Preparations queue their corrections from the logical outcomes.
/// The executor applies the remaining frame once, just before returning.
/// For the same starting tableau and RNG, outcomes and random draw order
/// agree with eager execution, including conditional resets.
///
/// ```
/// use pecos_quantum::DagCircuit;
/// use pecos_simulators::{DenseStab, run_adaptive_deferred};
///
/// let mut dag = DagCircuit::new();
/// // X on the control propagates to both wires through CX.
/// dag.x(&[0]).cx(&[(0, 1)]).mz(&[0, 1]);
/// let result = run_adaptive_deferred(&mut DenseStab::new(2), &dag).unwrap();
/// assert_eq!(result.measurements.len(), 2);
/// assert!(result.measurements.iter().all(|m| m.is_deterministic && m.outcome));
/// ```
///
/// # Errors
///
/// Uses the same preflight checks as [`run_adaptive`].
pub fn run_adaptive_deferred<R: SeedableRng + Rng + Debug + Clone>(
    sim: &mut DenseStab<R>,
    circuit: &DagCircuit,
) -> Result<AdaptiveResult, String> {
    run_deferred_plan(sim, &ordered_steps(circuit)?, circuit.num_cbits())
}

fn ordered_steps(circuit: &DagCircuit) -> Result<Vec<Step<'_>>, String> {
    let mut steps = Vec::with_capacity(circuit.gate_node_count());
    for node in circuit.insertion_stable_topological_order() {
        let gate = circuit
            .gate(node)
            .ok_or_else(|| format!("Missing gate {node}"))?;
        steps.push(Step {
            gate,
            condition: circuit
                .condition(node)
                .map(|(bit, value)| (bit.index(), value)),
            target: circuit
                .measurement_target(node)
                .map(pecos_core::ClassicalBitId::index),
        });
    }
    Ok(steps)
}

fn fixed_gate(kind: GateType) -> bool {
    matches!(
        kind,
        GateType::I
            | GateType::Idle
            | GateType::X
            | GateType::Y
            | GateType::Z
            | GateType::H
            | GateType::SX
            | GateType::SXdg
            | GateType::SY
            | GateType::SYdg
            | GateType::SZ
            | GateType::SZdg
            | GateType::F
            | GateType::Fdg
            | GateType::CX
            | GateType::CY
            | GateType::CZ
            | GateType::SWAP
            | GateType::SXX
            | GateType::SXXdg
            | GateType::SYY
            | GateType::SYYdg
            | GateType::SZZ
            | GateType::SZZdg
            | GateType::PX
            | GateType::PZ
            | GateType::QAlloc
            | GateType::MX
            | GateType::MZ
            | GateType::MPZ
            | GateType::MeasureFree
    )
}

fn validate_step(step: &Step<'_>, width: usize, capacity: Option<usize>) -> Result<(), String> {
    let gate = step.gate;
    gate.validate()?;
    if let Some(n) = capacity {
        check_gate_capacity(gate, n)?;
    }
    if !fixed_gate(gate.gate_type) {
        return Err(format!(
            "Unsupported adaptive Clifford gate {:?}",
            gate.gate_type
        ));
    }
    match step.condition {
        Some((bit, _)) if bit >= width => {
            return Err(format!(
                "Condition bit {bit} exceeds classical width {width}"
            ));
        }
        _ => {}
    }
    if let Some(bit) = step.target {
        if bit >= width {
            return Err(format!("Target bit {bit} exceeds classical width {width}"));
        }
        if !gate.gate_type.consumes_measurement_record() || gate.qubits.len() != 1 {
            return Err(format!("Target bit {bit} requires exactly one measurement"));
        }
    }
    Ok(())
}

fn apply_step<S: CliffordGateable>(
    sim: &mut S,
    step: &Step<'_>,
    measurements: &mut Vec<MeasurementResult>,
    bits: &mut [bool],
) -> Result<(), String> {
    match step.condition {
        Some((bit, expected)) if bits[bit] != expected => return Ok(()),
        _ => {}
    }
    let pos = measurements.len();
    dispatch_gate_command(sim, step.gate, measurements)?;
    if let Some(bit) = step.target {
        if measurements.len() <= pos {
            return Err(format!("Missing measurement for target bit {bit}"));
        }
        bits[bit] = measurements[pos].outcome;
    }
    Ok(())
}

fn classical_register(width: usize) -> Result<Vec<bool>, String> {
    let mut bits = Vec::new();
    bits.try_reserve_exact(width)
        .map_err(|_| format!("Cannot allocate a classical register of width {width}"))?;
    bits.resize(width, false);
    Ok(bits)
}

fn run_plan<S: CliffordGateable>(
    sim: &mut S,
    steps: &[Step<'_>],
    width: usize,
) -> Result<AdaptiveResult, String> {
    for step in steps {
        validate_step(step, width, sim.qubit_capacity())?;
    }
    let mut measurements = Vec::new();
    let mut classical_bits = classical_register(width)?;
    for step in steps {
        apply_step(sim, step, &mut measurements, &mut classical_bits)?;
    }
    Ok(AdaptiveResult {
        measurements,
        classical_bits,
    })
}

fn run_deferred_plan<R: SeedableRng + Rng + Debug + Clone>(
    sim: &mut DenseStab<R>,
    steps: &[Step<'_>],
    width: usize,
) -> Result<AdaptiveResult, String> {
    for step in steps {
        validate_step(step, width, sim.qubit_capacity())?;
    }
    let mut measurements = Vec::new();
    let mut classical_bits = classical_register(width)?;
    let mut frame = sim.empty_frame();
    for step in steps {
        match step.condition {
            Some((bit, expected)) if classical_bits[bit] != expected => continue,
            _ => {}
        }
        let kind = step.gate.gate_type;
        if matches!(kind, GateType::X | GateType::Y | GateType::Z) {
            sim.defer(&mut frame, kind, &step.gate.qubits);
        } else if matches!(
            kind,
            GateType::MX
                | GateType::MZ
                | GateType::MPZ
                | GateType::MeasureFree
                | GateType::PX
                | GateType::PZ
                | GateType::QAlloc
        ) {
            let results = sim.read_framed(&mut frame, kind, &step.gate.qubits);
            if let Some(bit) = step.target {
                classical_bits[bit] = results[0].outcome;
            }
            measurements.extend(results);
        } else {
            apply_step(sim, step, &mut measurements, &mut classical_bits)?;
        }
    }
    sim.flush_frame(&mut frame);
    Ok(AdaptiveResult {
        measurements,
        classical_bits,
    })
}
