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

//! Comprehensive CPU stabilizer simulator comparison benchmark.
//!
//! Compares all CPU-based stabilizer simulator implementations on surface code
//! syndrome extraction to determine relative performance. This helps inform
//! which implementation `Stabilizer` should wrap as its default backend.
//!
//! Simulators compared:
//! - `DenseStab` (row+column dual representation)
//! - `DenseStabColOnly` (column-only dense)
//! - `DenseStabRowOnly` (row-only dense)
//! - `SparseColOnly` (column-only sparse `SmallVec`)
//! - `SparseRowOnly` (row-only sparse `SmallVec`)
//! - `SparseStab` (adaptive sparse, row+column)
//! - `GpuStab` (column-only dense, u32 words)
//! - `GpuStabOpt` (optimized `GpuStab` variant)
//! - `GpuStabParallel` (parallel `GpuStab` variant)

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, measurement::Measurement};
use pecos::prelude::*;
use pecos::simulators::{
    DenseStab, DenseStabColOnly, DenseStabRowOnly, GpuStab, GpuStabOpt, GpuStabParallel,
    SparseColOnly, SparseRowOnly, SparseStab,
};
use pecos_simulators::{StabilizerSimulator, StabilizerTableauSimulator};
use std::cell::LazyCell;
use std::hint::black_box;

pub fn benchmarks<M: Measurement>(c: &mut Criterion<M>) {
    bench_cpu_stabilizer_surface_code(c);
    bench_col_only_fixed_mz(c);
    bench_col_only_random_mz(c);
    bench_col_only_mixed_mz(c);
    bench_dense_cx::<DenseStabColOnly, _>(c, "DenseStabColOnly");
    bench_dense_cx::<DenseStab, _>(c, "DenseStab");
}

/// Compare the single selected generator with sparse and dense products.
/// A deterministic measurement leaves the state unchanged between iterations.
fn bench_col_only_fixed_mz<M: Measurement>(c: &mut Criterion<M>) {
    let mut group = c.benchmark_group("DenseStabColOnly fixed MZ");
    for n in [64, 129, 320, 1024] {
        for (case, controls) in [("one", 0), ("two", 1), ("all", n - 1)] {
            let mut sim = DenseStabColOnly::with_seed(n, 42);
            let target = QubitId(n - 1);
            sim.x(&[target]);
            for i in 0..controls {
                // CX adds one factor without flipping the target. Rotate
                // the control afterwards to exercise the product phases.
                let q = QubitId(i);
                sim.cx(&[(q, target)]).h(&[q]).sz(&[q]).z(&[q]);
            }
            let check = sim.mz_forced(target.index(), false);
            assert!(check.is_deterministic && check.outcome);
            group.bench_function(BenchmarkId::new(case, n), |b| {
                b.iter(|| sim.mz_forced(black_box(target.index()), false));
            });
        }
    }
    group.finish();
}

/// Collect (row, X-plus-Z score) for each target from the public tableau.
fn mz_candidates(sim: &DenseStabColOnly, targets: &[usize]) -> Vec<Vec<(usize, usize)>> {
    let n = sim.num_qubits();
    let mut candidates = vec![Vec::new(); targets.len()];
    for (row, line) in sim.stab_tableau().lines().enumerate() {
        let ops = line.trim_start_matches(['+', '-', 'i']).as_bytes();
        assert_eq!(ops.len(), n);
        let score: usize = ops
            .iter()
            .map(|op| match op {
                b'I' => 0,
                b'X' | b'Z' => 1,
                b'Y' => 2,
                _ => panic!("unexpected Pauli in stabilizer row {row}"),
            })
            .sum();
        for (&q, rows) in targets.iter().zip(&mut candidates) {
            if matches!(ops[q], b'X' | b'Y') {
                rows.push((row, score));
            }
        }
    }
    candidates
}

/// Both setups give random outcomes even if the CX is missing. Check the
/// candidate rows and their X-plus-Z scores once, before timing any calls.
fn check_random_mz_candidates(sim: &DenseStabColOnly, targets: &[usize], paired: bool) {
    let n = sim.num_qubits();
    let candidates = mz_candidates(sim, targets);
    for (&q, rows) in targets.iter().zip(candidates) {
        if paired {
            assert_eq!(rows, [(q - 1, 2), (q, 1)], "two candidates at {q} of {n}");
        } else {
            assert_eq!(rows, [(q, 1)], "one candidate at {q} of {n}");
        }
    }
}

/// After the whole batch, each target must retain its measured value even
/// when the caller requests the opposite outcome.
fn check_mz_repeats(
    sim: &mut DenseStabColOnly,
    seed: u64,
    measurements: impl IntoIterator<Item = (usize, bool)>,
) {
    for (q, outcome) in measurements {
        let repeat = sim.mz_forced(q, !outcome);
        assert!(
            repeat.is_deterministic && repeat.outcome == outcome,
            "MZ did not retain {outcome} at {q} of {}, seed {seed}",
            sim.num_qubits()
        );
    }
}

/// Independent targets stay random as earlier pairs collapse. The optional
/// CX adds a second candidate with a higher score and a lower row index.
fn bench_col_only_random_mz<M: Measurement>(c: &mut Criterion<M>) {
    let mut group = c.benchmark_group("DenseStabColOnly random MZ");
    for n in [64, 129, 320, 1024] {
        // Include the final qubit even when the last word has one valid bit.
        let targets: Vec<_> = (1 + n % 2..n).step_by(2).collect();
        group.throughput(Throughput::Elements(targets.len() as u64));
        let seed = 42;
        for (case, paired) in [("one", false), ("two", true)] {
            let setup = || {
                let mut sim = DenseStabColOnly::with_seed(n, seed);
                for &q in &targets {
                    let target = QubitId(q);
                    sim.h(&[target]);
                    if paired {
                        let control = QubitId(q - 1);
                        sim.h(&[control]).cx(&[(control, target)]);
                    }
                }
                sim
            };
            let mut check = setup();
            check_random_mz_candidates(&check, &targets, paired);
            for &q in &targets {
                let result = check.mz_forced(q, true);
                assert!(!result.is_deterministic && result.outcome);
            }
            check_mz_repeats(&mut check, seed, targets.iter().map(|&q| (q, true)));
            group.bench_function(BenchmarkId::new(case, n), |b| {
                b.iter_batched_ref(
                    setup,
                    |sim| {
                        for &q in &targets {
                            black_box(sim.mz_forced(q, true));
                        }
                    },
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

/// Reproduce the mixed circuits used to compare packed and scalar row products.
/// Keep the xorshift64 stream independent of the simulator and host word size.
fn mixed_mz_input(n: usize, seed: u64) -> DenseStabColOnly {
    let mut sim = DenseStabColOnly::with_seed(n, seed);
    let mut state = seed * 89_581;
    let mut draw = |limit: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % limit as u64) as usize
    };
    for _ in 0..30 * n {
        let a = draw(n);
        let b = (a + 1 + draw(n - 1)) % n;
        let (a, b) = (QubitId(a), QubitId(b));
        sim.h(&[a]).sz(&[b]).cx(&[(a, b)]);
    }
    sim
}

/// Earlier measurements change later candidates. Check the evolving tableau
/// and require work in every packed word even after excluding the pivot.
fn check_mixed_mz(mut sim: DenseStabColOnly, seed: u64, measurements: &[(usize, bool)]) {
    let n = sim.num_qubits();
    for &(q, outcome) in measurements {
        let candidates = mz_candidates(&sim, &[q]);
        let rows = &candidates[0];
        assert!(rows.len() >= n / 4, "few rows at {q} of {n}, seed {seed}");
        let mut counts = vec![0; n.div_ceil(64)];
        for &(row, score) in rows {
            assert!(score >= n / 2, "sparse pivot at {q} of {n}, seed {seed}");
            counts[row / 64] += 1;
        }
        assert!(
            counts.iter().all(|&count| count >= 2),
            "sparse word at {q} of {n}, seed {seed}"
        );
        let result = sim.mz_forced(q, outcome);
        assert!(
            !result.is_deterministic && result.outcome == outcome,
            "unexpected MZ at {q} of {n}, seed {seed}"
        );
    }
    check_mz_repeats(&mut sim, seed, measurements.iter().copied());
}

fn bench_col_only_mixed_mz<M: Measurement>(c: &mut Criterion<M>) {
    let mut group = c.benchmark_group("DenseStabColOnly mixed MZ");
    let measurements: [_; 32] = std::array::from_fn(|q| (q, q % 2 == 0));
    group.throughput(Throughput::Elements(measurements.len() as u64));
    for n in [128, 256, 512, 1024] {
        for seed in [55, 77, 99] {
            // Prepare and validate once per selected case, outside the timed loop.
            let prepared = LazyCell::new(|| {
                let sim = mixed_mz_input(n, seed);
                check_mixed_mz(sim.clone(), seed, &measurements);
                sim
            });
            group.bench_function(BenchmarkId::new(format!("seed-{seed}"), n), |b| {
                let sim = LazyCell::force(&prepared);
                b.iter_batched_ref(
                    || sim.clone(),
                    |sim| {
                        for &(q, outcome) in &measurements {
                            black_box(sim.mz_forced(q, outcome));
                        }
                        black_box(&*sim);
                    },
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

/// Time the same disjoint layer as one batch and as individual CX calls.
/// Repeating a layer alternates between two tableaux without a reset.
fn bench_dense_cx<S: StabilizerSimulator, M: Measurement>(c: &mut Criterion<M>, backend: &str) {
    for (mode, single) in [("batch", false), ("single", true)] {
        let mut group = c.benchmark_group(format!("{backend} CX {mode}"));
        // Cover each short width, both sides of the 4/5 and 15/16 boundaries
        // and the longer columns used in the CX performance comparisons.
        for words in [1, 2, 3, 4, 5, 8, 9, 11, 12, 15, 16, 19, 32] {
            let n = 64 * words;
            let pairs: Vec<_> = (0..n / 2)
                .map(|q| (QubitId(q), QubitId(q + n / 2)))
                .collect();
            let mut sim = S::with_seed(n, 42);
            group.throughput(Throughput::Elements(pairs.len() as u64));
            group.bench_function(BenchmarkId::from_parameter(n), |b| {
                if single {
                    b.iter(|| {
                        for pair in black_box(&pairs) {
                            sim.cx(std::slice::from_ref(pair));
                        }
                        black_box(&sim);
                    });
                } else {
                    b.iter(|| {
                        sim.cx(black_box(&pairs));
                        black_box(&sim);
                    });
                }
            });
        }
        group.finish();
    }
}

/// Surface code parameters for a given distance.
struct SurfaceCodeParams {
    distance: usize,
    num_qubits: usize,
    num_data: usize,
    num_ancillas: usize,
    ancilla_start: usize,
}

impl SurfaceCodeParams {
    fn new(distance: usize) -> Self {
        let num_data = distance * distance;
        let num_ancillas = num_data - 1;
        let num_qubits = num_data + num_ancillas;
        Self {
            distance,
            num_qubits,
            num_data,
            num_ancillas,
            ancilla_start: num_data,
        }
    }

    fn ancilla_neighbors(&self, ancilla_idx: usize) -> Vec<usize> {
        let d = self.distance;
        let ancilla_local = ancilla_idx;

        let mut neighbors = Vec::with_capacity(4);
        let base = ancilla_local % self.num_data;
        neighbors.push(base);

        if ancilla_local + 1 < self.num_data {
            neighbors.push((base + 1) % self.num_data);
        }

        if ancilla_local < self.num_ancillas / 2 {
            if base + d < self.num_data {
                neighbors.push(base + d);
            }
            if ancilla_local > d && base >= d {
                neighbors.push(base - d);
            }
        } else {
            if base + d < self.num_data {
                neighbors.push(base + d);
            }
            if base + d + 1 < self.num_data {
                neighbors.push((base + d + 1) % self.num_data);
            }
        }

        neighbors
    }
}

/// Run surface code syndrome extraction on any `CliffordGateable + QuantumSimulator`.
fn run_circuit<S: CliffordGateable + QuantumSimulator>(
    sim: &mut S,
    params: &SurfaceCodeParams,
    rounds: usize,
) {
    // Initialize data qubits in |+> state
    for i in 0..params.num_data {
        sim.h(&[QubitId::from(i)]);
    }

    for _round in 0..rounds {
        for a in 0..params.num_ancillas {
            let ancilla = QubitId::from(params.ancilla_start + a);
            let neighbors = params.ancilla_neighbors(a);

            if a < params.num_ancillas / 2 {
                for &data in &neighbors {
                    sim.cx(&[(ancilla, QubitId::from(data))]);
                }
            } else {
                for &data in &neighbors {
                    sim.cx(&[(QubitId::from(data), ancilla)]);
                }
            }
        }

        for a in 0..params.num_ancillas {
            let ancilla = QubitId::from(params.ancilla_start + a);
            sim.mz(&[ancilla]);
        }
    }
}

/// Compare all CPU stabilizer simulators on surface code syndrome extraction.
fn bench_cpu_stabilizer_surface_code<M: Measurement>(c: &mut Criterion<M>) {
    use criterion::BatchSize;

    let mut group = c.benchmark_group("CPU Stabilizer Comparison");

    for distance in [5, 11, 17] {
        let params = SurfaceCodeParams::new(distance);

        for rounds in [1, 5, 10] {
            let label = format!("d{distance}_r{rounds}");

            let ops_per_run = rounds * (params.num_ancillas * 3 + params.num_ancillas);
            group.throughput(Throughput::Elements(ops_per_run as u64));

            // --- DenseStab (row+col dual, what Stabilizer currently wraps) ---
            group.bench_with_input(BenchmarkId::new("DenseStab", &label), &(), |b, ()| {
                b.iter_batched(
                    || {
                        let mut sim = DenseStab::new(params.num_qubits);
                        sim.reset();
                        sim
                    },
                    |mut sim| {
                        run_circuit(&mut sim, &params, rounds);
                        black_box(sim)
                    },
                    BatchSize::SmallInput,
                );
            });

            // --- DenseStabColOnly ---
            group.bench_with_input(
                BenchmarkId::new("DenseStabColOnly", &label),
                &(),
                |b, ()| {
                    b.iter_batched(
                        || {
                            let mut sim = DenseStabColOnly::new(params.num_qubits);
                            sim.reset();
                            sim
                        },
                        |mut sim| {
                            run_circuit(&mut sim, &params, rounds);
                            black_box(sim)
                        },
                        BatchSize::SmallInput,
                    );
                },
            );

            // --- DenseStabRowOnly ---
            group.bench_with_input(
                BenchmarkId::new("DenseStabRowOnly", &label),
                &(),
                |b, ()| {
                    b.iter_batched(
                        || {
                            let mut sim = DenseStabRowOnly::new(params.num_qubits);
                            sim.reset();
                            sim
                        },
                        |mut sim| {
                            run_circuit(&mut sim, &params, rounds);
                            black_box(sim)
                        },
                        BatchSize::SmallInput,
                    );
                },
            );

            // --- SparseColOnly ---
            group.bench_with_input(BenchmarkId::new("SparseColOnly", &label), &(), |b, ()| {
                b.iter_batched(
                    || {
                        let mut sim = SparseColOnly::new(params.num_qubits);
                        sim.reset();
                        sim
                    },
                    |mut sim| {
                        run_circuit(&mut sim, &params, rounds);
                        black_box(sim)
                    },
                    BatchSize::SmallInput,
                );
            });

            // --- SparseRowOnly ---
            group.bench_with_input(BenchmarkId::new("SparseRowOnly", &label), &(), |b, ()| {
                b.iter_batched(
                    || {
                        let mut sim = SparseRowOnly::new(params.num_qubits);
                        sim.reset();
                        sim
                    },
                    |mut sim| {
                        run_circuit(&mut sim, &params, rounds);
                        black_box(sim)
                    },
                    BatchSize::SmallInput,
                );
            });

            // --- SparseStab (adaptive, row+col) ---
            group.bench_with_input(BenchmarkId::new("SparseStab", &label), &(), |b, ()| {
                b.iter_batched(
                    || {
                        let mut sim = SparseStab::new(params.num_qubits);
                        sim.reset();
                        sim
                    },
                    |mut sim| {
                        run_circuit(&mut sim, &params, rounds);
                        black_box(sim)
                    },
                    BatchSize::SmallInput,
                );
            });

            // --- GpuStab (column-only, u32 words) ---
            group.bench_with_input(BenchmarkId::new("GpuStab", &label), &(), |b, ()| {
                b.iter_batched(
                    || {
                        let mut sim = GpuStab::new(params.num_qubits);
                        sim.reset();
                        sim
                    },
                    |mut sim| {
                        run_circuit(&mut sim, &params, rounds);
                        black_box(sim)
                    },
                    BatchSize::SmallInput,
                );
            });

            // --- GpuStabOpt ---
            group.bench_with_input(BenchmarkId::new("GpuStabOpt", &label), &(), |b, ()| {
                b.iter_batched(
                    || {
                        let mut sim = GpuStabOpt::new(params.num_qubits);
                        sim.reset();
                        sim
                    },
                    |mut sim| {
                        run_circuit(&mut sim, &params, rounds);
                        black_box(sim)
                    },
                    BatchSize::SmallInput,
                );
            });

            // --- GpuStabParallel ---
            group.bench_with_input(BenchmarkId::new("GpuStabParallel", &label), &(), |b, ()| {
                b.iter_batched(
                    || {
                        let mut sim = GpuStabParallel::new(params.num_qubits);
                        sim.reset();
                        sim
                    },
                    |mut sim| {
                        run_circuit(&mut sim, &params, rounds);
                        black_box(sim)
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }

    group.finish();
}
