// Copyright 2025 The PECOS Developers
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

//! Historical synthetic CX and measurement workload for simulation and sampling.
//! The size parameter d sets the register size. Ancilla controls start in
//! |0⟩ and ancillas carry over between rounds. For rotated surface-code memory
//! with X and Z checks, see the `rotated_memory` module.

use criterion::{BenchmarkId, Criterion, Throughput, measurement::Measurement};
use pecos::prelude::*;
use pecos::simulators::measurement_sampler::{MeasurementSampler, SequentialMeasurementSampler};
use pecos::simulators::{
    SparseStab, SparseStabBitSet, SparseStabVecSet, SymbolicSparseStab, SymbolicSparseStabVecSet,
};
use pecos_engines::quantum::SparseStabEngine;
use pecos_engines::{Engine, EngineSystem, QuantumSystem};
use rand::RngExt;
use std::hint::black_box;

pub fn benchmarks<M: Measurement>(c: &mut Criterion<M>) {
    bench_synthetic_simulation(c);
    bench_sparse_stab_simulation(c);
    bench_bitset_vs_vecset_simulation(c);
    bench_sparse_stab_bitset_vs_vecset(c);
    bench_synthetic_noisy(c);
    bench_synthetic_sampling(c);
    bench_synthetic_shot_scaling(c);
    bench_simd_vs_scalar(c);
}

enum Op {
    H(usize),
    Cx(usize, usize),
    Mz(usize),
}

struct SyntheticParams {
    distance: usize,
    num_data: usize,
    num_ancillas: usize,
    num_qubits: usize,
}

impl SyntheticParams {
    fn new(distance: usize) -> Self {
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

    // Count and execute the same H, CX and MZ stream on every backend.
    fn visit(&self, rounds: usize, mut emit: impl FnMut(Op)) {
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

    fn gate_count(&self, rounds: usize) -> usize {
        let mut count = 0;
        self.visit(rounds, |_| count += 1);
        count
    }
}

fn simulate_synthetic(params: &SyntheticParams, rounds: usize) -> SymbolicSparseStab {
    let mut sim = SymbolicSparseStab::new(params.num_qubits);
    sim.reset();
    run_circuit_only(&mut sim, params, rounds);
    sim
}

fn run_circuit_vecset(sim: &mut SymbolicSparseStabVecSet, params: &SyntheticParams, rounds: usize) {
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

/// Benchmark the simulation phase (running circuits through `SymbolicSparseStab`).
///
/// Provides three benchmark variants:
/// - `circuit_only`: Pure circuit simulation (reset happens in setup, not timed)
/// - `full_shot`: Reset + circuit on populated simulator (Monte Carlo pattern)
/// - `with_alloc`: Fresh allocation + reset + circuit (one-shot pattern)
fn bench_synthetic_simulation<M: Measurement>(c: &mut Criterion<M>) {
    use criterion::BatchSize;

    let mut group = c.benchmark_group("Synthetic - Simulation");

    // Test different distances and round counts
    for distance in [5, 11, 17] {
        let params = SyntheticParams::new(distance);

        for rounds in [1, 3, 5, 10, 20] {
            let label = format!("d{distance}_r{rounds}");

            // Throughput: number of gates + measurements
            let ops_per_run = params.gate_count(rounds);
            group.throughput(Throughput::Elements(ops_per_run as u64));

            // 1. Circuit-only: Pure simulation without reset overhead
            // Uses iter_batched so reset happens in setup (not timed)
            group.bench_with_input(BenchmarkId::new("circuit_only", &label), &(), |b, ()| {
                b.iter_batched(
                    || {
                        // Setup: create and reset simulator (not timed)
                        let mut sim = SymbolicSparseStab::new(params.num_qubits);
                        sim.reset();
                        sim
                    },
                    |mut sim| {
                        // Routine: only circuit execution (timed)
                        run_circuit_only(&mut sim, &params, rounds);
                        black_box(sim)
                    },
                    BatchSize::SmallInput,
                );
            });

            // 2. Full shot: Reset + circuit on populated simulator (Monte Carlo pattern)
            // This is what happens per shot in Monte Carlo: reset populated state, run circuit
            group.bench_with_input(BenchmarkId::new("full_shot", &label), &(), |b, ()| {
                b.iter_batched(
                    || {
                        // Setup: create simulator and populate it (not timed)
                        let mut sim = SymbolicSparseStab::new(params.num_qubits);
                        sim.reset();
                        run_circuit_only(&mut sim, &params, rounds);
                        sim
                    },
                    |mut sim| {
                        // Routine: reset + circuit (timed) - this is the Monte Carlo shot
                        sim.reset();
                        run_circuit_only(&mut sim, &params, rounds);
                        black_box(sim)
                    },
                    BatchSize::SmallInput,
                );
            });

            // 3. With allocation: Fresh alloc + reset + circuit (one-shot pattern)
            group.bench_with_input(BenchmarkId::new("with_alloc", &label), &(), |b, ()| {
                b.iter(|| black_box(simulate_synthetic(&params, rounds)));
            });
        }
    }

    group.finish();
}

fn run_circuit_sparse_stab(
    sim: &mut impl CliffordGateable,
    params: &SyntheticParams,
    rounds: usize,
) {
    params.visit(rounds, |op| match op {
        Op::H(q) => {
            sim.h(&[QubitId(q)]);
        }
        Op::Cx(a, b) => {
            sim.cx(&[(QubitId(a), QubitId(b))]);
        }
        Op::Mz(q) => {
            sim.mz(&[QubitId(q)]);
        }
    });
}

fn run_circuit_only(sim: &mut SymbolicSparseStab, params: &SyntheticParams, rounds: usize) {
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

/// Benchmark `SparseStab` directly (what Monte Carlo uses internally).
///
/// This isolates `SparseStab` performance without engine overhead:
/// - `circuit_only`: Pure circuit simulation (reset in setup)
/// - `full_shot`: Reset + circuit on populated simulator (Monte Carlo pattern)
fn bench_sparse_stab_simulation<M: Measurement>(c: &mut Criterion<M>) {
    use criterion::BatchSize;

    let mut group = c.benchmark_group("Synthetic SparseStab - Simulation");

    for distance in [5, 11, 17] {
        let params = SyntheticParams::new(distance);

        for rounds in [1, 5, 10] {
            let label = format!("d{distance}_r{rounds}");

            let ops_per_run = params.gate_count(rounds);
            group.throughput(Throughput::Elements(ops_per_run as u64));

            // Circuit-only: reset in setup (not timed)
            group.bench_with_input(BenchmarkId::new("circuit_only", &label), &(), |b, ()| {
                b.iter_batched(
                    || {
                        let mut sim = SparseStab::new(params.num_qubits);
                        sim.reset();
                        sim
                    },
                    |mut sim| {
                        run_circuit_sparse_stab(&mut sim, &params, rounds);
                        black_box(sim)
                    },
                    BatchSize::SmallInput,
                );
            });

            // Full shot: reset + circuit on populated sim (Monte Carlo pattern)
            group.bench_with_input(BenchmarkId::new("full_shot", &label), &(), |b, ()| {
                b.iter_batched(
                    || {
                        let mut sim = SparseStab::new(params.num_qubits);
                        sim.reset();
                        run_circuit_sparse_stab(&mut sim, &params, rounds);
                        sim
                    },
                    |mut sim| {
                        sim.reset();
                        run_circuit_sparse_stab(&mut sim, &params, rounds);
                        black_box(sim)
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }

    group.finish();
}

/// Benchmark comparing BitSet-based vs VecSet-based `SymbolicSparseStab` simulators.
///
/// Both simulators implement the same symbolic stabilizer algorithm but with different
/// underlying set implementations:
/// - `VecSet`: O(n) linear search for toggle operations
/// - `BitSet`: O(1) bit operations for toggle
fn bench_bitset_vs_vecset_simulation<M: Measurement>(c: &mut Criterion<M>) {
    use criterion::BatchSize;

    let mut group = c.benchmark_group("Synthetic BitSet vs VecSet - Symbolic");

    for distance in [5, 11, 17] {
        let params = SyntheticParams::new(distance);

        for rounds in [1, 5, 10] {
            let label = format!("d{distance}_r{rounds}");

            let ops_per_run = params.gate_count(rounds);
            group.throughput(Throughput::Elements(ops_per_run as u64));

            // VecSet version (baseline)
            group.bench_with_input(
                BenchmarkId::new("VecSet/circuit_only", &label),
                &(),
                |b, ()| {
                    b.iter_batched(
                        || {
                            let mut sim = SymbolicSparseStabVecSet::new(params.num_qubits);
                            sim.reset();
                            sim
                        },
                        |mut sim| {
                            run_circuit_vecset(&mut sim, &params, rounds);
                            black_box(sim)
                        },
                        BatchSize::SmallInput,
                    );
                },
            );

            // BitSet version
            group.bench_with_input(
                BenchmarkId::new("BitSet/circuit_only", &label),
                &(),
                |b, ()| {
                    b.iter_batched(
                        || {
                            let mut sim = SymbolicSparseStab::new(params.num_qubits);
                            sim.reset();
                            sim
                        },
                        |mut sim| {
                            run_circuit_only(&mut sim, &params, rounds);
                            black_box(sim)
                        },
                        BatchSize::SmallInput,
                    );
                },
            );
        }
    }

    group.finish();
}

/// Benchmark comparing BitSet-based vs VecSet-based `SparseStab` simulators.
///
/// Both simulators implement the same stabilizer algorithm but with different
/// underlying set implementations:
/// - `SparseStabBitSet`: O(1) bit operations for toggle
/// - `SparseStabVecSet`: O(n) linear search for toggle operations
fn bench_sparse_stab_bitset_vs_vecset<M: Measurement>(c: &mut Criterion<M>) {
    use criterion::BatchSize;

    let mut group = c.benchmark_group("Synthetic BitSet vs VecSet - SparseStab");

    for distance in [5, 11, 17] {
        let params = SyntheticParams::new(distance);

        for rounds in [1, 5, 10] {
            let label = format!("d{distance}_r{rounds}");

            let ops_per_run = params.gate_count(rounds);
            group.throughput(Throughput::Elements(ops_per_run as u64));

            // VecSet version (baseline)
            group.bench_with_input(
                BenchmarkId::new("VecSet/circuit_only", &label),
                &(),
                |b, ()| {
                    b.iter_batched(
                        || {
                            use pecos_random::PecosRng;

                            let rng: PecosRng = rand::make_rng();
                            let mut sim = SparseStabVecSet::with_rng(params.num_qubits, rng);
                            sim.reset();
                            sim
                        },
                        |mut sim| {
                            run_circuit_sparse_stab(&mut sim, &params, rounds);
                            black_box(sim)
                        },
                        BatchSize::SmallInput,
                    );
                },
            );

            // Explicit BitSet version
            group.bench_with_input(
                BenchmarkId::new("BitSet/circuit_only", &label),
                &(),
                |b, ()| {
                    b.iter_batched(
                        || {
                            let mut sim = SparseStabBitSet::new(params.num_qubits);
                            sim.reset();
                            sim
                        },
                        |mut sim| {
                            run_circuit_sparse_stab(&mut sim, &params, rounds);
                            black_box(sim)
                        },
                        BatchSize::SmallInput,
                    );
                },
            );
        }
    }

    group.finish();
}

fn build_synthetic_circuit(params: &SyntheticParams, rounds: usize) -> ByteMessage {
    let mut builder = ByteMessageBuilder::new();
    let _ = builder.for_quantum_operations();
    params.visit(rounds, |op| match op {
        Op::H(q) => {
            builder.h(&[q]);
        }
        Op::Cx(a, b) => {
            builder.cx(&[(a, b)]);
        }
        Op::Mz(q) => {
            builder.mz(&[q]);
        }
    });
    builder.build()
}

/// Benchmark noisy synthetic simulation using `SparseStabEngine` with `DepolarizingNoiseModel`.
///
/// This benchmarks the full noisy simulation pipeline:
/// - Circuit transformation through noise model
/// - Stabilizer state evolution through `SparseStab`
/// - Multiple shots with different noise realizations
fn bench_synthetic_noisy<M: Measurement>(c: &mut Criterion<M>) {
    let mut group = c.benchmark_group("Synthetic - Noisy");

    // Test different distances and error rates
    for distance in [5, 11] {
        let params = SyntheticParams::new(distance);
        let rounds = 3; // Fixed rounds for noise benchmarks

        // Build the circuit once
        let circuit = build_synthetic_circuit(&params, rounds);

        // Throughput: number of gates + measurements per shot
        let ops_per_run = params.gate_count(rounds);

        for &error_rate in &[0.0, 0.001, 0.01] {
            let label = format!("d{distance}_r{rounds}_p{error_rate}");

            // Single shot benchmark (measures per-shot overhead)
            group.throughput(Throughput::Elements(ops_per_run as u64));
            group.bench_with_input(BenchmarkId::new("single_shot", &label), &(), |b, ()| {
                // Create system outside the benchmark loop for setup
                let noise = Box::new(
                    DepolarizingNoiseModel::builder()
                        .with_uniform_probability(error_rate)
                        .with_seed(42)
                        .build(),
                );
                let engine = Box::new(SparseStabEngine::new(params.num_qubits));
                let mut system = QuantumSystem::new(noise, engine);
                system.set_seed(42);

                b.iter(|| {
                    system.reset().expect("reset failed");
                    let result = system
                        .process_as_system(circuit.clone())
                        .expect("process failed");
                    black_box(result)
                });
            });

            // Multi-shot benchmark (100 shots)
            let shots = 100;
            group.throughput(Throughput::Elements((ops_per_run * shots) as u64));
            group.bench_with_input(BenchmarkId::new("100_shots", &label), &(), |b, ()| {
                let noise = Box::new(
                    DepolarizingNoiseModel::builder()
                        .with_uniform_probability(error_rate)
                        .with_seed(42)
                        .build(),
                );
                let engine = Box::new(SparseStabEngine::new(params.num_qubits));
                let mut system = QuantumSystem::new(noise, engine);
                system.set_seed(42);

                b.iter(|| {
                    for _ in 0..shots {
                        system.reset().expect("reset failed");
                        let result = system
                            .process_as_system(circuit.clone())
                            .expect("process failed");
                        black_box(&result);
                    }
                });
            });
        }
    }

    group.finish();
}

/// Benchmark the sampling phase with pre-computed measurement histories.
fn bench_synthetic_sampling<M: Measurement>(c: &mut Criterion<M>) {
    let mut group = c.benchmark_group("Synthetic - Sampling");

    let shots = 100_000;

    for distance in [5, 11, 17] {
        let params = SyntheticParams::new(distance);

        for rounds in [1, 5, 10, 20] {
            let label = format!("d{distance}_r{rounds}");

            // Pre-compute the measurement history
            let sim = simulate_synthetic(&params, rounds);
            let history = sim.measurement_history().clone();
            let num_measurements = history.len();

            // Create samplers
            let sequential_sampler = SequentialMeasurementSampler::new(&history);
            let sampler = MeasurementSampler::new(&history);

            group.throughput(Throughput::Elements(num_measurements as u64 * shots as u64));

            group.bench_with_input(BenchmarkId::new("sequential", &label), &(), |b, ()| {
                b.iter(|| black_box(sequential_sampler.sample(shots)));
            });

            group.bench_with_input(BenchmarkId::new("columnar", &label), &(), |b, ()| {
                b.iter(|| black_box(sampler.sample(shots)));
            });
        }
    }

    group.finish();
}

/// Benchmark how sampling scales with shot count.
///
/// Tests a fixed circuit (d=11, 5 rounds = 600 measurements) with varying shot counts
/// from 1K to 1B to understand shot scaling behavior.
fn bench_synthetic_shot_scaling<M: Measurement>(c: &mut Criterion<M>) {
    let mut group = c.benchmark_group("Synthetic - Shot Scaling");

    // Use d=11, 5 rounds as a representative workload (600 measurements)
    let params = SyntheticParams::new(11);
    let rounds = 5;
    let sim = simulate_synthetic(&params, rounds);
    let history = sim.measurement_history().clone();
    let num_measurements = history.len();

    let sequential_sampler = SequentialMeasurementSampler::new(&history);
    let sampler = MeasurementSampler::new(&history);

    // Test shot counts from 1K to 1B (powers of 10)
    // Note: 1B shots may take a while, so we include it but it can be skipped
    for shots in [1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000] {
        let label = format!("{shots}shots");

        group.throughput(Throughput::Elements(num_measurements as u64 * shots as u64));

        // Only run sequential for smaller shot counts (it's too slow otherwise)
        if shots <= 1_000_000 {
            group.bench_with_input(
                BenchmarkId::new("sequential", &label),
                &shots,
                |b, &shots| b.iter(|| black_box(sequential_sampler.sample(shots))),
            );
        }

        group.bench_with_input(BenchmarkId::new("columnar", &label), &shots, |b, &shots| {
            b.iter(|| black_box(sampler.sample(shots)));
        });
    }

    group.finish();
}

/// Benchmark comparing SIMD-native vs scalar APIs.
///
/// This isolates the SIMD processing time from the conversion overhead.
fn bench_simd_vs_scalar<M: Measurement>(c: &mut Criterion<M>) {
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    let mut group = c.benchmark_group("Synthetic SIMD vs Scalar");

    // Use d=11, 5 rounds as a representative workload
    let params = SyntheticParams::new(11);
    let rounds = 5;
    let sim = simulate_synthetic(&params, rounds);
    let history = sim.measurement_history().clone();
    let num_measurements = history.len();

    let sampler = MeasurementSampler::new(&history);
    let shots = 100_000;

    group.throughput(Throughput::Elements(num_measurements as u64 * shots as u64));

    // Regular API: sample() returns SampleResult (uses SmallRng internally)
    group.bench_with_input(BenchmarkId::new("sample", "d11_r5"), &(), |b, ()| {
        b.iter(|| black_box(sampler.sample(shots)));
    });

    // sample_with_rng: should be identical to sample() but with explicit RNG
    group.bench_with_input(
        BenchmarkId::new("sample_with_rng", "d11_r5"),
        &(),
        |b, ()| {
            b.iter(|| {
                let mut rng = SmallRng::from_rng(&mut rand::rng());
                black_box(sampler.sample_with_rng(shots, &mut rng))
            });
        },
    );

    // Raw API with SmallRng seeded from ThreadRng (exactly like sample())
    group.bench_with_input(
        BenchmarkId::new("sample_raw_from_threadrng", "d11_r5"),
        &(),
        |b, ()| {
            b.iter(|| {
                let mut rng = SmallRng::from_rng(&mut rand::rng());
                black_box(sampler.sample_raw(shots, &mut rng))
            });
        },
    );

    // Raw API with SmallRng seeded from u64
    group.bench_with_input(
        BenchmarkId::new("sample_raw_seed_u64", "d11_r5"),
        &(),
        |b, ()| {
            b.iter(|| {
                let mut rng = SmallRng::seed_from_u64(42);
                black_box(sampler.sample_raw(shots, &mut rng))
            });
        },
    );

    // Also test with ThreadRng for comparison
    group.bench_with_input(
        BenchmarkId::new("sample_raw_threadrng", "d11_r5"),
        &(),
        |b, ()| {
            b.iter(|| black_box(sampler.sample_raw(shots, &mut rand::rng())));
        },
    );

    group.finish();

    // Micro-benchmark to isolate XOR operation costs
    bench_xor_operations(c);
}

/// Micro-benchmark: Pure XOR operation cost.
///
/// This isolates the cost of XOR operations without RNG overhead.
fn bench_xor_operations<M: Measurement>(c: &mut Criterion<M>) {
    use rand::SeedableRng;
    use rand::rngs::SmallRng;
    use wide::u64x4;

    let mut group = c.benchmark_group("XOR Operations");

    let shots: usize = 100_000;
    let num_words = shots.div_ceil(64);
    let num_simd_words = num_words.div_ceil(4);

    // Pre-generate some random columns
    let mut rng = SmallRng::seed_from_u64(42);
    let col_a: Vec<u64x4> = (0..num_simd_words)
        .map(|_| u64x4::new([rng.random(), rng.random(), rng.random(), rng.random()]))
        .collect();
    let col_b: Vec<u64x4> = (0..num_simd_words)
        .map(|_| u64x4::new([rng.random(), rng.random(), rng.random(), rng.random()]))
        .collect();
    let col_c: Vec<u64x4> = (0..num_simd_words)
        .map(|_| u64x4::new([rng.random(), rng.random(), rng.random(), rng.random()]))
        .collect();

    group.throughput(Throughput::Elements(shots as u64));

    // XOR 2 columns
    group.bench_function("xor_2_columns", |b| {
        b.iter(|| {
            let mut result = col_a.clone();
            for (r, b) in result.iter_mut().zip(col_b.iter()) {
                *r ^= *b;
            }
            black_box(result)
        });
    });

    // XOR 3 columns
    group.bench_function("xor_3_columns", |b| {
        b.iter(|| {
            let mut result = col_a.clone();
            for (r, b) in result.iter_mut().zip(col_b.iter()) {
                *r ^= *b;
            }
            for (r, c) in result.iter_mut().zip(col_c.iter()) {
                *r ^= *c;
            }
            black_box(result)
        });
    });

    // Clone column (simulating Copy operation)
    group.bench_function("clone_column", |b| {
        b.iter(|| black_box(col_a.clone()));
    });

    // Flip column (simulating CopyFlipped)
    group.bench_function("flip_column", |b| {
        b.iter(|| {
            let result: Vec<u64x4> = col_a.iter().map(|v| !*v).collect();
            black_box(result)
        });
    });

    group.finish();
}

#[cfg(test)]
mod tests {

    #[test]
    fn test_synthetic_params() {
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
    fn test_synthetic_simulation_runs() {
        // Just verify simulation completes without panic
        let params = SyntheticParams::new(5);
        let sim = simulate_synthetic(&params, 3);

        // Should have 3 rounds * 24 ancillas = 72 measurements
        assert_eq!(sim.measurement_count(), 72);
    }

    #[test]
    fn test_synthetic_sampling() {
        let params = SyntheticParams::new(5);
        let sim = simulate_synthetic(&params, 2);
        let history = sim.measurement_history();

        let sampler = MeasurementSampler::new(history);
        let result = sampler.sample(1000);

        assert_eq!(result.shots(), 1000);
        assert_eq!(result.num_measurements(), 48); // 2 rounds * 24 ancillas
    }

    #[test]
    fn test_ancilla_neighbors() {
        let params = SyntheticParams::new(5);

        // Each ancilla should have 2-4 neighbors
        for a in 0..params.num_ancillas {
            let neighbors = params.ancilla_neighbors(a);
            assert!(
                neighbors.len() >= 1 && neighbors.len() <= 4,
                "Ancilla {} has {} neighbors",
                a,
                neighbors.len()
            );

            // All neighbors should be valid data qubit indices
            for &n in &neighbors {
                assert!(n < params.num_data, "Invalid neighbor index {}", n);
            }
        }
    }

    #[test]
    fn test_measurement_type_distribution() {
        // Analyze what types of measurements we're generating
        let params = SyntheticParams::new(11);
        let sim = simulate_synthetic(&params, 5);
        let history = sim.measurement_history();
        let kinds = MeasurementKind::from_history(history);

        let mut fixed = 0;
        let mut random = 0;
        let mut copy = 0;
        let mut copy_flipped = 0;
        let mut computed = 0;
        let mut computed_deps_sum = 0;

        for kind in &kinds {
            match kind {
                MeasurementKind::Fixed(_) => fixed += 1,
                MeasurementKind::Random => random += 1,
                MeasurementKind::Copy(_) => copy += 1,
                MeasurementKind::CopyFlipped(_) => copy_flipped += 1,
                MeasurementKind::Computed { deps, .. } => {
                    computed += 1;
                    computed_deps_sum += deps.len();
                }
            }
        }

        let total = kinds.len();
        let avg_deps = if computed > 0 {
            computed_deps_sum as f64 / computed as f64
        } else {
            0.0
        };

        println!("\n=== Measurement Type Distribution (d=11, 5 rounds) ===");
        println!("Total measurements: {total}");
        println!(
            "  Fixed:       {fixed:4} ({:.1}%)",
            100.0 * fixed as f64 / total as f64
        );
        println!(
            "  Random:      {random:4} ({:.1}%)",
            100.0 * random as f64 / total as f64
        );
        println!(
            "  Copy:        {copy:4} ({:.1}%)",
            100.0 * copy as f64 / total as f64
        );
        println!(
            "  CopyFlipped: {copy_flipped:4} ({:.1}%)",
            100.0 * copy_flipped as f64 / total as f64
        );
        println!(
            "  Computed:    {computed:4} ({:.1}%) - avg {avg_deps:.1} deps",
            100.0 * computed as f64 / total as f64
        );
    }
}
