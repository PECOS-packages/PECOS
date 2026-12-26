// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Exercise the benchmark's schedule checks under the ordinary test harness.

#[path = "../benches/modules/rotated_schedule.rs"]
mod schedule;

use pecos_qec::{MemoryBasis, coloration_memory_circuit};
use pecos_quantum::{GateType, Tick, TickCircuit};

fn check(rounds: usize, edit: impl FnOnce(&mut TickCircuit)) {
    let (hx, hz) = schedule::checks(3);
    let mut circuit = coloration_memory_circuit(&hx, &hz, rounds, MemoryBasis::X).unwrap();
    edit(&mut circuit);
    schedule::validate_schedule(&circuit, &hx.rows(), &hz.rows(), rounds);
}

fn last_batch(circuit: &mut TickCircuit, kind: GateType) -> (&mut Tick, usize) {
    for tick in circuit.ticks_mut().iter_mut().rev() {
        if let Some(index) = tick
            .gate_batches()
            .iter()
            .rposition(|g| g.gate_type == kind)
        {
            return (tick, index);
        }
    }
    panic!("test circuit has no {kind:?} batch");
}

#[test]
fn accepts_single_and_repeated_rounds() {
    for rounds in [1, 2] {
        check(rounds, |_| {});
    }
}

#[test]
fn accepts_independent_preparations_in_separate_ticks() {
    check(1, |circuit| {
        let (init, z) = last_batch(circuit, GateType::PZ);
        let prep = init.remove_gate(z).unwrap();
        circuit.insert_tick(0).try_add_gate(prep).unwrap();
    });
}

#[test]
#[should_panic(expected = "round 0 missing preparation")]
fn rejects_missing_initial_z_preparation() {
    check(1, |circuit| {
        let (init, z) = last_batch(circuit, GateType::PZ);
        init.remove_gate(z).unwrap();
    });
}

#[test]
#[should_panic(expected = "round 1 missing preparation")]
fn rejects_one_missing_x_reset() {
    check(2, |circuit| {
        let (init, x) = last_batch(circuit, GateType::PX);
        init.update_gate_batch(x, |g| {
            g.qubits.pop().unwrap();
        })
        .unwrap();
    });
}

#[test]
#[should_panic(expected = "round 1 unexpected preparation")]
fn rejects_wrong_reset_basis() {
    check(2, |circuit| {
        let (init, z) = last_batch(circuit, GateType::PZ);
        init.update_gate_batch(z, |g| g.gate_type = GateType::PX)
            .unwrap();
    });
}

#[test]
#[should_panic(expected = "round 0 unexpected preparation")]
fn rejects_duplicate_data_preparation() {
    check(1, |circuit| {
        let (hx, _) = schedule::checks(3);
        circuit.insert_tick(0).px(&[hx.num_checks()]);
    });
}

#[test]
#[should_panic(expected = "round 0 directed CX pairs")]
fn rejects_reversed_cx_in_single_round() {
    check(1, |circuit| {
        let (tick, cx) = last_batch(circuit, GateType::CX);
        tick.update_gate_batch(cx, |g| g.qubits.swap(0, 1)).unwrap();
    });
}

#[test]
#[should_panic(expected = "final data readout")]
fn rejects_wrong_final_basis() {
    check(1, |circuit| {
        let (last, x) = last_batch(circuit, GateType::MX);
        last.update_gate_batch(x, |g| g.gate_type = GateType::MZ)
            .unwrap();
    });
}
