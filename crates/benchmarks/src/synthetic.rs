// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Historical synthetic workload shared by benchmarks and regression tests.

use pecos_simulators::SymbolicSparseStab;

/// An operation in the historical synthetic workload.
pub enum Op {
    H(usize),
    Cx(usize, usize),
    Mz(usize),
}

/// Register layout for a synthetic CX and measurement workload.
pub struct SyntheticParams {
    distance: usize,
    num_data: usize,
    num_ancillas: usize,
    /// Total size of the data and ancilla registers.
    pub num_qubits: usize,
}

impl SyntheticParams {
    /// Build a workload with `distance²` data qubits and one fewer ancilla.
    ///
    /// # Panics
    /// Panics if the size parameter is zero.
    #[must_use]
    pub fn new(distance: usize) -> Self {
        assert!(distance > 0);
        let num_data = distance * distance;
        let num_ancillas = num_data - 1;
        Self {
            distance,
            num_data,
            num_ancillas,
            num_qubits: num_data + num_ancillas,
        }
    }

    // Preserve the historical connectivity, including the asymmetric boundary.
    fn ancilla_neighbors(&self, a: usize) -> Vec<usize> {
        let d = self.distance;
        let mut neighbors = Vec::with_capacity(4);
        neighbors.push(a);
        neighbors.push(a + 1);
        if a + d < self.num_data {
            neighbors.push(a + d);
        }
        if a < self.num_ancillas / 2 {
            if a > d {
                neighbors.push(a - d);
            }
        } else if a + d + 1 < self.num_data {
            neighbors.push(a + d + 1);
        }
        neighbors
    }

    /// Emit the same H, CX and MZ stream for every backend.
    pub fn visit(&self, rounds: usize, mut emit: impl FnMut(Op)) {
        for q in 0..self.num_data {
            emit(Op::H(q));
        }
        for _ in 0..rounds {
            for a in 0..self.num_ancillas {
                let ancilla = self.num_data + a;
                for data in self.ancilla_neighbors(a) {
                    if a < self.num_ancillas / 2 {
                        emit(Op::Cx(ancilla, data));
                    } else {
                        emit(Op::Cx(data, ancilla));
                    }
                }
            }
            for ancilla in self.num_data..self.num_qubits {
                emit(Op::Mz(ancilla));
            }
        }
    }

    /// Count all operations, including initial Hadamards.
    #[must_use]
    pub fn gate_count(&self, rounds: usize) -> usize {
        let mut count = 0;
        self.visit(rounds, |_| count += 1);
        count
    }
}

/// Run the workload on a fresh symbolic simulator.
#[must_use]
pub fn simulate_synthetic(params: &SyntheticParams, rounds: usize) -> SymbolicSparseStab {
    let mut sim = SymbolicSparseStab::new(params.num_qubits);
    sim.reset();
    run_circuit_only(&mut sim, params, rounds);
    sim
}

/// Run the workload on a simulator already prepared in the zero state.
pub fn run_circuit_only(sim: &mut SymbolicSparseStab, params: &SyntheticParams, rounds: usize) {
    params.visit(rounds, |op| match op {
        Op::H(q) => {
            sim.h(&[q]);
        }
        Op::Cx(a, b) => {
            sim.cx(&[(a, b)]);
        }
        Op::Mz(q) => {
            sim.mz(&[q]);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use pecos_simulators::measurement_sampler::{MeasurementKind, MeasurementSampler};

    #[test]
    fn register_sizes() {
        let p5 = SyntheticParams::new(5);
        assert_eq!(p5.num_data, 25);
        assert_eq!(p5.num_ancillas, 24);
        assert_eq!(p5.num_qubits, 49);

        let p11 = SyntheticParams::new(11);
        assert_eq!(p11.num_data, 121);
        assert_eq!(p11.num_ancillas, 120);
        assert_eq!(p11.num_qubits, 241);

        let p17 = SyntheticParams::new(17);
        assert_eq!(p17.num_data, 289);
        assert_eq!(p17.num_ancillas, 288);
        assert_eq!(p17.num_qubits, 577);
    }

    #[test]
    fn simulation_measures_all_ancillas_each_round() {
        let params = SyntheticParams::new(5);
        let sim = simulate_synthetic(&params, 3);

        // Should have 3 rounds * 24 ancillas = 72 measurements
        assert_eq!(sim.measurement_count(), 72);
    }

    #[test]
    fn sampling_preserves_shot_and_measurement_counts() {
        let params = SyntheticParams::new(5);
        let sim = simulate_synthetic(&params, 2);
        let history = sim.measurement_history();

        let sampler = MeasurementSampler::new(history);
        let result = sampler.sample_with_seed(1000, 42);

        assert_eq!(result.shots(), 1000);
        assert_eq!(result.num_measurements(), 48); // 2 rounds * 24 ancillas
    }

    #[test]
    fn ancilla_neighbors_are_data_qubits() {
        let params = SyntheticParams::new(5);

        // Each ancilla should have 2-4 neighbors
        for a in 0..params.num_ancillas {
            let neighbors = params.ancilla_neighbors(a);
            assert!(
                (2..=4).contains(&neighbors.len()),
                "Ancilla {a} has {} neighbors",
                neighbors.len()
            );

            // All neighbors should be valid data qubit indices
            for &n in &neighbors {
                assert!(n < params.num_data, "Invalid neighbor index {n}");
            }
        }
    }

    #[test]
    fn historical_gate_counts() {
        for (d, expected) in [(5, 1075), (11, 5791), (17, 14_179)] {
            assert_eq!(SyntheticParams::new(d).gate_count(10), expected);
        }
    }

    #[test]
    fn measurement_history_tracks_ancilla_carry_over() {
        let params = SyntheticParams::new(11);
        let sim = simulate_synthetic(&params, 5);
        let kinds = MeasurementKind::from_history(sim.measurement_history());
        assert_eq!(kinds.len(), 600);
        // The controls stay in |0>. The targets accumulate the same parity
        // each round, alternating between their first outcome and zero.
        for (round, measurements) in kinds.chunks_exact(params.num_ancillas).enumerate() {
            for (i, kind) in measurements.iter().enumerate() {
                let expected = if i < params.num_ancillas / 2 || round % 2 == 1 {
                    matches!(kind, MeasurementKind::Fixed(false))
                } else if round == 0 {
                    matches!(kind, MeasurementKind::Random)
                } else {
                    matches!(kind, MeasurementKind::Copy(source) if *source == i)
                };
                assert!(expected, "round {round}, ancilla {i}: {kind:?}");
            }
        }
    }
}
