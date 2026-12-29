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

use super::rotated_memory::RotatedMemory;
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
    bench_fixed_mz::<DenseStabColOnly, _>(c, "DenseStabColOnly");
    bench_fixed_mz::<DenseStab, _>(c, "DenseStab");
    bench_random_mz::<DenseStabColOnly, _>(c, "DenseStabColOnly");
    bench_random_mz::<DenseStab, _>(c, "DenseStab");
    bench_col_only_mixed_mz(c);
    bench_dense_h(c);
    bench_dense_cx::<DenseStabColOnly, _>(c, "DenseStabColOnly");
    bench_dense_cx::<DenseStab, _>(c, "DenseStab");
}

/// Compare the single selected generator with sparse and dense products.
/// A deterministic measurement leaves the state unchanged between iterations.
fn bench_fixed_mz<S: StabilizerSimulator, M: Measurement>(c: &mut Criterion<M>, backend: &str) {
    let mut group = c.benchmark_group(format!("{backend} fixed MZ"));
    for n in [64, 129, 320, 1024] {
        for (case, factors) in [("one", 1), ("two", 2), ("all", n)] {
            let mut sim = S::with_seed(n, 42);
            let target = QubitId(n - 1);
            sim.x(&[target]);
            for i in 0..factors - 1 {
                // CX adds one factor without flipping the target. Rotate
                // the control afterwards to exercise the product phases.
                let q = QubitId(i);
                sim.cx(&[(q, target)]).h(&[q]).sz(&[q]).z(&[q]);
            }
            // The target stays in |1> even if a CX is missing. Check how many
            // destabilizers select a factor before timing the measurement.
            let selected = sim
                .destab_tableau()
                .lines()
                .filter(|line| matches!(tableau_ops(line, n)[target.index()], b'X' | b'Y'))
                .count();
            assert_eq!(selected, factors, "{backend} fixed MZ/{case}/{n}");
            let check = sim.mz_forced(target.index(), false);
            assert!(check.is_deterministic && check.outcome);
            group.bench_function(BenchmarkId::new(case, n), |b| {
                b.iter(|| sim.mz_forced(black_box(target.index()), false));
            });
        }
    }
    group.finish();
}

fn tableau_ops(line: &str, n: usize) -> &[u8] {
    let ops = line.trim_start_matches(['+', '-', 'i']).as_bytes();
    assert_eq!(ops.len(), n);
    ops
}

/// Collect (row, X-plus-Z score) for each target from the public tableau.
fn mz_candidates(
    sim: &impl StabilizerTableauSimulator,
    targets: &[usize],
) -> Vec<Vec<(usize, usize)>> {
    let n = sim.num_qubits();
    let mut candidates = vec![Vec::new(); targets.len()];
    for (row, line) in sim.stab_tableau().lines().enumerate() {
        let ops = tableau_ops(line, n);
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
fn check_random_mz_candidates(
    sim: &impl StabilizerTableauSimulator,
    targets: &[usize],
    paired: bool,
) {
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
    sim: &mut impl StabilizerSimulator,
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
fn bench_random_mz<S: StabilizerSimulator, M: Measurement>(c: &mut Criterion<M>, backend: &str) {
    let mut group = c.benchmark_group(format!("{backend} random MZ"));
    for n in [64, 129, 320, 1024] {
        // Include the final qubit even when the last word has one valid bit.
        let targets: Vec<_> = (1 + n % 2..n).step_by(2).collect();
        group.throughput(Throughput::Elements(targets.len() as u64));
        let seed = 42;
        for (case, paired) in [("one", false), ("two", true)] {
            let setup = || {
                let mut sim = S::with_seed(n, seed);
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

/// Separate grouping overhead from the saving when two targets share a word.
/// Each call alternates between two tableaux, with no timed reset.
fn bench_dense_h<M: Measurement>(c: &mut Criterion<M>) {
    let mut group = c.benchmark_group("DenseStab H");
    for n in [8, 64, 65, 128, 129, 241, 577] {
        for (case, targets) in [
            ("single", &[0][..]),
            ("same-word", &[0, 1]),
            ("cross-word", &[63, 64]),
        ] {
            if targets.iter().any(|&q| q >= n) {
                continue;
            }
            let sites: Vec<_> = targets.iter().copied().map(QubitId).collect();
            let mut sim = DenseStab::with_seed(n, 42);
            group.throughput(Throughput::Elements(sites.len() as u64));
            group.bench_function(BenchmarkId::new(case, n), |b| {
                b.iter(|| {
                    sim.h(black_box(&sites));
                    black_box(&sim);
                });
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

fn bench_cpu_stabilizer_surface_code<M: Measurement>(c: &mut Criterion<M>) {
    let mut group = c.benchmark_group("CPU Stabilizer Comparison");
    for distance in [5, 11, 17] {
        for rounds in [1, 5, 10] {
            let memory = RotatedMemory::new(distance, rounds);
            memory.bench(&mut group, "DenseStab", DenseStab::with_seed);
            memory.bench(&mut group, "DenseStabColOnly", DenseStabColOnly::with_seed);
            memory.bench(&mut group, "DenseStabRowOnly", DenseStabRowOnly::with_seed);
            memory.bench(&mut group, "SparseColOnly", SparseColOnly::with_seed);
            memory.bench(&mut group, "SparseRowOnly", SparseRowOnly::with_seed);
            memory.bench(&mut group, "SparseStab", SparseStab::with_seed);
            memory.bench(&mut group, "GpuStab", GpuStab::with_seed);
            memory.bench(&mut group, "GpuStabOpt", GpuStabOpt::with_seed);
            memory.bench(&mut group, "GpuStabParallel", GpuStabParallel::with_seed);
        }
    }
    group.finish();
}
