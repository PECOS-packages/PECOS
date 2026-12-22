// Copyright 2026 The PECOS Developers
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

//! Performance comparison: Pure Rust `SparseStab` vs C++ `CppSparseStab` vs `DenseStab`.
//!
//! Benchmarks surface code syndrome extraction at various distances and round counts
//! to compare the three stabilizer simulator backends:
//!
//! - `SparseStab` (pure Rust, adaptive sparse representation)
//! - `CppSparseStab` (C++ implementation via cxx FFI)
//! - `DenseStab` (pure Rust, row+column bit-matrix layout)

use super::rotated_memory::RotatedMemory;
use criterion::{Criterion, measurement::Measurement};
use pecos::simulators::{DenseStab, SparseStab};
use pecos_cppsparsestab::CppSparseStab;

pub fn benchmarks<M: Measurement>(c: &mut Criterion<M>) {
    let mut group = c.benchmark_group("Rust vs C++ vs DenseStab - Surface Code");
    for distance in [5, 11, 17] {
        for rounds in [1, 5, 10, 20] {
            let memory = RotatedMemory::new(distance, rounds);
            memory.bench(&mut group, "SparseStab_Rust", SparseStab::with_seed);
            memory.bench(&mut group, "SparseStab_Cpp", CppSparseStab::with_seed);
            memory.bench(&mut group, "DenseStab", DenseStab::with_seed);
        }
    }
    group.finish();
}
