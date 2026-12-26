// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Geometry and schedule checks for rotated surface-code X memory.

use pecos_qec::{ParityCheckMatrix, SurfaceCode};
use pecos_quantum::{GateType, TickCircuit};

pub(super) fn checks(d: usize) -> (ParityCheckMatrix, ParityCheckMatrix) {
    let code = SurfaceCode::rotated(d).expect("valid surface-code distance");
    let matrix = |checks: &[pecos_qec::StabilizerCheck]| {
        ParityCheckMatrix::from_dense(
            checks
                .iter()
                .map(|check| {
                    let mut row = vec![0; code.num_data_qubits()];
                    for q in check.qubits() {
                        row[q] = 1;
                    }
                    row
                })
                .collect(),
        )
        .expect("valid surface-code parity check matrix")
    };
    (matrix(code.x_stabilizers()), matrix(code.z_stabilizers()))
}

// First-round Z outcomes are random, so even a clean shot cannot tell us
// whether every Z ancilla interacted with the right data qubits.
pub(super) fn validate_schedule(
    circuit: &TickCircuit,
    hx: &[Vec<u8>],
    hz: &[Vec<u8>],
    rounds: usize,
) {
    let data_start = hx.len();
    let z_start = data_start + hx[0].len();
    let mut expected = Vec::new();
    for (check, row) in hx.iter().enumerate() {
        for (q, &bit) in row.iter().enumerate() {
            if bit != 0 {
                expected.push((check, data_start + q));
            }
        }
    }
    for (check, row) in hz.iter().enumerate() {
        for (q, &bit) in row.iter().enumerate() {
            if bit != 0 {
                expected.push((data_start + q, z_start + check));
            }
        }
    }
    // Compare multisets so coloring and batching can change freely.
    expected.sort_unstable();
    let mut gates = circuit.iter_gate_instances().peekable();
    let mut actual = Vec::with_capacity(expected.len());
    // Consume each required preparation once, in any order. A clean shot
    // can hide missing resets when the previous outcome was already +1.
    let mut preparations = vec![None; z_start + hz.len()];
    preparations[data_start..z_start].fill(Some(GateType::PX));
    for r in 0..rounds {
        preparations[..data_start].fill(Some(GateType::PX));
        preparations[z_start..].fill(Some(GateType::PZ));
        while let Some(gate) =
            gates.next_if(|g| matches!(g.gate_type(), GateType::PX | GateType::PZ))
        {
            let q = gate.qubits()[0].index();
            assert_eq!(
                preparations[q].take(),
                Some(gate.gate_type()),
                "round {r} unexpected preparation on qubit {q}"
            );
        }
        if let Some(q) = preparations.iter().position(Option::is_some) {
            panic!("round {r} missing preparation on qubit {q}");
        }

        actual.clear();
        while let Some(gate) = gates.next_if(|g| g.gate_type() == GateType::CX) {
            let pair = gate.qubits();
            actual.push((pair[0].index(), pair[1].index()));
        }
        actual.sort_unstable();
        assert_eq!(actual.len(), expected.len(), "round {r} directed CX pairs");
        for (got, want) in actual.iter().zip(&expected) {
            assert_eq!(got, want, "round {r} directed CX pairs");
        }
        for (kind, range) in [
            (GateType::MZ, z_start..z_start + hz.len()),
            (GateType::MX, 0..data_start),
        ] {
            for q in range {
                let gate = gates.next().expect("missing ancilla readout");
                assert_eq!(
                    (gate.gate_type(), gate.qubits()[0].index()),
                    (kind, q),
                    "round {r} ancilla readout"
                );
            }
        }
    }
    for q in data_start..z_start {
        let gate = gates.next().expect("missing final data readout");
        assert_eq!(
            (gate.gate_type(), gate.qubits()[0].index()),
            (GateType::MX, q),
            "final data readout"
        );
    }
    assert!(gates.next().is_none(), "extra gate after data readout");
}
