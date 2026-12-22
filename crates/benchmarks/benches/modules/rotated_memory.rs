// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Rotated surface-code X memory shared by the CPU simulator comparisons.

use criterion::{BatchSize, BenchmarkGroup, BenchmarkId, Throughput, measurement::Measurement};
use pecos_qec::{MemoryBasis, ParityCheckMatrix, SurfaceCode, coloration_memory_circuit};
use pecos_quantum::{GateType, TickCircuit};
use pecos_simulators::{CircuitExecutor, CliffordGateable};
use std::cell::LazyCell;
use std::hint::black_box;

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

pub(super) struct RotatedMemory {
    circuit: TickCircuit,
    label: String,
    rounds: usize,
    num_qubits: usize,
    // Check supports on the first data qubit, for the two fault injections.
    flipped_z: Vec<bool>,
    flipped_x: Vec<bool>,
}

impl RotatedMemory {
    pub(super) fn new(distance: usize, rounds: usize) -> Self {
        let (hx, hz) = checks(distance);
        let circuit = coloration_memory_circuit(&hx, &hz, rounds, MemoryBasis::X)
            .expect("valid rotated surface-code memory circuit");
        let first_column = |matrix: &ParityCheckMatrix| {
            let column: Vec<_> = matrix.rows().iter().map(|row| row[0] != 0).collect();
            assert!(column.contains(&true));
            column
        };
        let num_checks = hx.num_checks() + hz.num_checks();
        assert_eq!(
            circuit.num_measurements(),
            rounds * num_checks + hx.num_qubits()
        );
        Self {
            circuit,
            label: format!("rotated_x_d{distance}_r{rounds}"),
            rounds,
            num_qubits: num_checks + hx.num_qubits(),
            flipped_z: first_column(&hz),
            flipped_x: first_column(&hx),
        }
    }

    // The generator allocates X ancillas, data, then Z ancillas. It reads Z
    // then X each round, followed by a final X readout of the data.
    fn validate<S: CliffordGateable>(&self, name: &str, setup: impl Fn() -> S) {
        let data_start = self.flipped_x.len();
        let nz = self.flipped_z.len();
        let width = nz + self.flipped_x.len();
        let check = |circuit: &TickCircuit, error: Option<GateType>| {
            let results = CircuitExecutor::new(circuit).run(&mut setup()).unwrap();
            assert_eq!(results.len(), circuit.num_measurements());
            for (r, round) in results[..self.rounds * width]
                .chunks_exact(width)
                .enumerate()
            {
                // First-round Z outcomes can differ across backends. Compare
                // later rounds with the first round of this same shot.
                for (i, value) in round[..nz].iter().enumerate() {
                    let flip = r > 0 && error == Some(GateType::X) && self.flipped_z[i];
                    assert_eq!(
                        value.outcome,
                        results[i].outcome ^ flip,
                        "{name} {} round {r} Z check {i}, error={error:?}",
                        self.label
                    );
                }
                for (i, value) in round[nz..].iter().enumerate() {
                    assert_eq!(
                        value.outcome,
                        error == Some(GateType::Z) && self.flipped_x[i],
                        "{name} {} round {r} X check {i}, error={error:?}",
                        self.label
                    );
                }
            }
        };
        let first_tick = |kind| {
            self.circuit
                .ticks()
                .iter()
                .position(|tick| tick.gate_batches().iter().any(|g| g.gate_type == kind))
                .expect("missing memory circuit layer")
        };
        check(&self.circuit, None);
        let mut phase_error = self.circuit.clone();
        phase_error
            .insert_tick(first_tick(GateType::CX))
            .z(&[data_start]);
        check(&phase_error, Some(GateType::Z));
        if self.rounds > 1 {
            let mut bit_error = self.circuit.clone();
            bit_error
                .insert_tick(first_tick(GateType::MX) + 1)
                .x(&[data_start]);
            check(&bit_error, Some(GateType::X));
        }
    }

    pub(super) fn bench<S: CliffordGateable, M: Measurement>(
        &self,
        group: &mut BenchmarkGroup<'_, M>,
        name: &str,
        with_seed: fn(usize, u64) -> S,
    ) {
        let setup = || with_seed(self.num_qubits, 42);
        let checked = LazyCell::new(|| self.validate(name, setup));
        let executor = CircuitExecutor::new(&self.circuit);
        group.throughput(Throughput::Elements(self.circuit.gate_count() as u64));
        group.bench_function(BenchmarkId::new(name, &self.label), |b| {
            LazyCell::force(&checked);
            b.iter_batched_ref(
                setup,
                |sim| black_box(executor.run(sim).unwrap()),
                BatchSize::SmallInput,
            );
        });
    }
}
