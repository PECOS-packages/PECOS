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

use criterion::{BenchmarkGroup, Criterion, measurement::Measurement};
use pecos_core::pauli::pauli_bitmask::{
    conjugate_cx_in_place, conjugate_cz_in_place, conjugate_h_in_place, conjugate_sz_in_place,
};
use pecos_core::{PauliBitmask, PauliBitmaskSmall, PauliBitmaskVec};
use std::hint::black_box;

macro_rules! define_operand_builders {
    ($dense:ident, $sparse:ident, $pauli:ty) => {
        fn $dense(num_qubits: usize, offset: usize) -> $pauli {
            let mut result = <$pauli>::identity();
            for qubit in 0..num_qubits {
                let factor = match (qubit + offset) % 3 {
                    0 => <$pauli>::x(qubit),
                    1 => <$pauli>::y(qubit),
                    _ => <$pauli>::z(qubit),
                };
                result = result.multiply(&factor);
            }
            result
        }

        fn $sparse(sites: &[usize], register_width: usize, offset: usize) -> $pauli {
            let mut result = <$pauli>::identity();
            for &qubit in sites {
                let factor = match (qubit + offset) % 3 {
                    0 => <$pauli>::x(qubit),
                    1 => <$pauli>::y(qubit),
                    _ => <$pauli>::z(qubit),
                };
                result = result.multiply(&factor);
            }

            // Preserve a wide backing store while leaving the top qubit as identity.
            let padding = <$pauli>::y(register_width - 1);
            result = result.multiply(&padding);
            result.multiply(&padding)
        }
    };
}

define_operand_builders!(dense_u128, sparse_u128, PauliBitmask);
define_operand_builders!(dense_vec, sparse_vec, PauliBitmaskVec);
define_operand_builders!(dense_small, sparse_small, PauliBitmaskSmall);

macro_rules! bench_multiply_with_phase {
    ($group:expr, $id:expr, $left:expr, $right:expr) => {{
        let left = $left;
        let right = $right;
        $group.bench_function($id, move |b| {
            b.iter(|| black_box(black_box(&left).multiply_with_phase(black_box(&right))));
        });
    }};
}

macro_rules! bench_multiply {
    ($group:expr, $id:expr, $left:expr, $right:expr) => {{
        let left = $left;
        let right = $right;
        $group.bench_function($id, move |b| {
            b.iter(|| black_box(black_box(&left).multiply(black_box(&right))));
        });
    }};
}

/// One Clifford layer on 128 qubits, conjugated in place: H and SZ on every
/// qubit, then CX and CZ on neighbouring pairs. The qubit list goes through
/// `black_box` so per-call index checks cannot be hoisted out of the loop, as
/// in callers whose indices come from a circuit.
macro_rules! bench_clifford_layer {
    ($group:expr, $id:expr, $pauli:expr) => {{
        let mut pauli = $pauli;
        let qubits: Vec<usize> = black_box((0..128).collect());
        $group.bench_function($id, move |b| {
            b.iter(|| {
                let mut sign = false;
                for &q in &qubits {
                    sign ^= conjugate_h_in_place(&mut pauli, q);
                    sign ^= conjugate_sz_in_place(&mut pauli, q);
                }
                for pair in qubits.chunks_exact(2) {
                    sign ^= conjugate_cx_in_place(&mut pauli, pair[0], pair[1]);
                    sign ^= conjugate_cz_in_place(&mut pauli, pair[1], pair[0]);
                }
                black_box(sign)
            });
        });
    }};
}

macro_rules! bench_apply_to_basis_state {
    ($group:expr, $id:expr, $pauli:expr, $state:expr) => {{
        let pauli = $pauli;
        let state = $state;
        $group.bench_function($id, move |b| {
            b.iter(|| black_box(black_box(&pauli).apply_to_basis_state(black_box(&state))));
        });
    }};
}

pub fn benchmarks<M: Measurement>(c: &mut Criterion<M>) {
    let mut group = c.benchmark_group("Pauli Operations");
    bench_u128(&mut group);
    bench_vec(&mut group);
    bench_small(&mut group);
    bench_basis_state(&mut group);
    bench_clifford_layer!(group, "conjugate_layer/u128/128q", dense_u128(128, 0));
    bench_clifford_layer!(
        group,
        "conjugate_layer/smallvec_u64/128q",
        dense_small(128, 0)
    );
    group.finish();
}

/// A Pauli whose Z plane holds exactly the given sites (built through the
/// public constructors).
fn z_only_small(sites: &[usize]) -> PauliBitmaskSmall {
    let mut pauli = PauliBitmaskSmall::identity();
    for &q in sites {
        pauli = pauli.multiply(&PauliBitmaskSmall::z(q));
    }
    pauli
}

fn bench_basis_state<M: Measurement>(group: &mut BenchmarkGroup<M>) {
    // Mirror the action table in pecos-eeg's matrix_pauli_adjoint. Even
    // |0000> uses one inline word. Time the table, excluding the matrix update.
    for (name, label) in [
        ("x", PauliBitmaskSmall::x(0)),
        ("y", PauliBitmaskSmall::y(0)),
        ("z", PauliBitmaskSmall::z(0)),
    ] {
        group.bench_function(
            format!("apply_to_basis_state/eeg_table/{name}/4q"),
            move |b| {
                b.iter(|| {
                    let label = black_box(&label);
                    (0_u64..black_box(1 << 4))
                        .map(|i| {
                            let state = [i].as_slice().into();
                            let (image, phase) = label.apply_to_basis_state(&state);
                            (usize::try_from(image[0]).expect("four-bit index"), phase)
                        })
                        .collect::<Vec<_>>()
                });
            },
        );
    }

    bench_apply_to_basis_state!(
        group,
        "apply_to_basis_state/dense/u128/128q",
        dense_u128(128, 0),
        dense_u128(128, 1).x_bits
    );
    bench_apply_to_basis_state!(
        group,
        "apply_to_basis_state/dense/vec_u64/1024q",
        dense_vec(1024, 0),
        dense_vec(1024, 1).x_bits
    );
    // Compare inline storage with the first word past the SmallVec capacity.
    for width in [512, 513] {
        bench_apply_to_basis_state!(
            group,
            format!("apply_to_basis_state/dense/smallvec_u64/{width}q"),
            dense_small(width, 0),
            dense_small(width, 1).x_bits
        );
    }
    // States are the public X plane of a deterministically built Pauli:
    // dense_small marks roughly two thirds of the register's qubits.
    // Dense Pauli acting on a dense wide state: the full-walk shape.
    bench_apply_to_basis_state!(
        group,
        "apply_to_basis_state/dense/smallvec_u64/1024q",
        dense_small(1024, 0),
        dense_small(1024, 1).x_bits
    );
    // A few Z sites at high indices on a dense state: the Z plane is stored
    // out to word 15 but almost every word in the walk is all-identity. This
    // is the shape an interior all-zero-Z skip would target.
    bench_apply_to_basis_state!(
        group,
        "apply_to_basis_state/sparse_z_high/smallvec_u64/1024q",
        z_only_small(&[1000, 1007, 1016, 1023]),
        dense_small(1024, 1).x_bits
    );
    // A few low Z sites on a dense wide state: the walk bound is already
    // small, so a skip has nothing to save.
    bench_apply_to_basis_state!(
        group,
        "apply_to_basis_state/sparse_z_low/smallvec_u64/1024q",
        z_only_small(&[0, 3, 9, 17]),
        dense_small(1024, 1).x_bits
    );
    // Dense Pauli on the empty state: exercises padded state reads.
    bench_apply_to_basis_state!(
        group,
        "apply_to_basis_state/dense_on_empty/smallvec_u64/1024q",
        dense_small(1024, 0),
        PauliBitmaskSmall::identity().x_bits
    );
}

fn bench_u128<M: Measurement>(group: &mut BenchmarkGroup<M>) {
    bench_multiply_with_phase!(
        group,
        "multiply_with_phase/dense/u128/64q",
        dense_u128(64, 0),
        dense_u128(64, 1)
    );
    bench_multiply_with_phase!(
        group,
        "multiply_with_phase/dense/u128/128q",
        dense_u128(128, 0),
        dense_u128(128, 1)
    );
    bench_multiply_with_phase!(
        group,
        "multiply_with_phase/sparse_low/u128/128q",
        sparse_u128(&[0, 1, 2, 3], 128, 0),
        sparse_u128(&[0, 1, 2, 3], 128, 1)
    );
    bench_multiply!(
        group,
        "multiply/dense/u128/128q",
        dense_u128(128, 0),
        dense_u128(128, 1)
    );
}

fn bench_vec<M: Measurement>(group: &mut BenchmarkGroup<M>) {
    for (size, id) in [
        (64, "multiply_with_phase/dense/vec_u64/64q"),
        (128, "multiply_with_phase/dense/vec_u64/128q"),
        (512, "multiply_with_phase/dense/vec_u64/512q"),
        (1024, "multiply_with_phase/dense/vec_u64/1024q"),
    ] {
        bench_multiply_with_phase!(group, id, dense_vec(size, 0), dense_vec(size, 1));
    }
    bench_multiply_with_phase!(
        group,
        "multiply_with_phase/sparse_low/vec_u64/1024q",
        sparse_vec(&[0, 1, 2, 3], 1024, 0),
        sparse_vec(&[0, 1, 2, 3], 1024, 1)
    );
    bench_multiply_with_phase!(
        group,
        "multiply_with_phase/sparse_high/vec_u64/1024q",
        sparse_vec(&[1000, 1007, 1016, 1023], 1024, 0),
        sparse_vec(&[1000, 1007, 1016, 1023], 1024, 1)
    );

    let identity = PauliBitmaskVec::identity();
    let dense = dense_vec(1024, 0);
    bench_multiply_with_phase!(
        group,
        "multiply_with_phase/empty_times_long/vec_u64/identity_left/1024q",
        identity.clone(),
        dense.clone()
    );
    bench_multiply_with_phase!(
        group,
        "multiply_with_phase/empty_times_long/vec_u64/identity_right/1024q",
        dense,
        identity
    );
    bench_multiply!(
        group,
        "multiply/dense/vec_u64/128q",
        dense_vec(128, 0),
        dense_vec(128, 1)
    );
}

fn bench_small<M: Measurement>(group: &mut BenchmarkGroup<M>) {
    for (size, id) in [
        (64, "multiply_with_phase/dense/smallvec_u64/64q"),
        (128, "multiply_with_phase/dense/smallvec_u64/128q"),
        (512, "multiply_with_phase/dense/smallvec_u64/512q"),
        (1024, "multiply_with_phase/dense/smallvec_u64/1024q"),
    ] {
        bench_multiply_with_phase!(group, id, dense_small(size, 0), dense_small(size, 1));
    }
    bench_multiply_with_phase!(
        group,
        "multiply_with_phase/sparse_low/smallvec_u64/1024q",
        sparse_small(&[0, 1, 2, 3], 1024, 0),
        sparse_small(&[0, 1, 2, 3], 1024, 1)
    );
    bench_multiply_with_phase!(
        group,
        "multiply_with_phase/sparse_high/smallvec_u64/1024q",
        sparse_small(&[1000, 1007, 1016, 1023], 1024, 0),
        sparse_small(&[1000, 1007, 1016, 1023], 1024, 1)
    );

    let identity = PauliBitmaskSmall::identity();
    let dense = dense_small(1024, 0);
    bench_multiply_with_phase!(
        group,
        "multiply_with_phase/empty_times_long/smallvec_u64/identity_left/1024q",
        identity.clone(),
        dense.clone()
    );
    bench_multiply_with_phase!(
        group,
        "multiply_with_phase/empty_times_long/smallvec_u64/identity_right/1024q",
        dense,
        identity
    );
    bench_multiply!(
        group,
        "multiply/dense/smallvec_u64/128q",
        dense_small(128, 0),
        dense_small(128, 1)
    );
}
