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

//! Benchmark comparing W-convention (`SparseStab`) vs Y-convention (`SparseStabY`)
//! sparse stabilizer simulators on surface code syndrome extraction.

use super::rotated_memory::RotatedMemory;
use criterion::{Criterion, measurement::Measurement};
use pecos::simulators::{SparseStab, SparseStabY};

pub fn benchmarks<M: Measurement>(c: &mut Criterion<M>) {
    let mut group = c.benchmark_group("SparseStab W vs Y Convention");
    for distance in [5, 11, 17] {
        for rounds in [1, 5, 10] {
            let memory = RotatedMemory::new(distance, rounds);
            memory.bench(&mut group, "SparseStab_W", SparseStab::with_seed);
            memory.bench(&mut group, "SparseStabY", SparseStabY::with_seed);
        }
    }
    group.finish();
}
