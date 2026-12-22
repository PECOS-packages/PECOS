// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Rotated surface-code X memory shared by the CPU simulator comparisons.

use criterion::{BatchSize, BenchmarkGroup, BenchmarkId, Throughput, measurement::Measurement};
use pecos_qec::{MemoryBasis, ParityCheckMatrix, SurfaceCode, coloration_memory_circuit};
use pecos_quantum::{AnnotationKind, GateType, TickCircuit};
use pecos_simulators::{CircuitExecutor, CliffordGateable, MeasurementResult};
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

// First-round Z outcomes are random, so even a clean shot cannot tell us
// whether every Z ancilla interacted with the right data qubits.
fn validate_schedule(circuit: &TickCircuit, hx: &[Vec<u8>], hz: &[Vec<u8>], rounds: usize) {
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
    let mut gates = circuit
        .iter_gate_instances()
        .filter(|g| matches!(g.gate_type(), GateType::CX | GateType::MX | GateType::MZ))
        .peekable();
    let mut actual = Vec::with_capacity(expected.len());
    for r in 0..rounds {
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
    assert!(
        gates.next().is_none(),
        "extra CX or measurement after data readout"
    );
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
        let x_rows = hx.rows();
        let z_rows = hz.rows();
        validate_schedule(&circuit, &x_rows, &z_rows, rounds);
        let first_column = |rows: &[Vec<u8>]| {
            let column: Vec<_> = rows.iter().map(|row| row[0] != 0).collect();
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
            flipped_z: first_column(&z_rows),
            flipped_x: first_column(&x_rows),
        }
    }

    // Closing detectors compare the final data parities to the last X
    // syndrome. The logical X observable must still have eigenvalue +1.
    fn validate_clean(&self, name: &str, results: &[MeasurementResult]) {
        let mut detectors = 0;
        let mut observables = 0;
        for annotation in self.circuit.annotations() {
            let ids = match &annotation.kind {
                AnnotationKind::Detector {
                    measurement_ids, ..
                } => {
                    detectors += 1;
                    measurement_ids
                }
                AnnotationKind::Observable { measurement_ids } => {
                    observables += 1;
                    measurement_ids
                }
                AnnotationKind::TrackedPauli { .. } => continue,
            };
            assert!(!ids.is_empty(), "empty memory annotation");
            let parity = ids
                .iter()
                .fold(false, |p, id| p ^ results[id.index()].outcome);
            assert!(
                !parity,
                "{name} {} odd clean parity for {:?}",
                self.label, annotation.label
            );
        }
        let nx = self.flipped_x.len();
        let nz = self.flipped_z.len();
        assert_eq!(detectors, 2 * nx + (self.rounds - 1) * (nx + nz));
        assert_eq!(observables, 1);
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
            if error.is_none() {
                self.validate_clean(name, &results);
            }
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
