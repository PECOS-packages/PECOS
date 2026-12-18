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

//! Batched operations on `usize` qubit indices for stabilizer simulators.
//!
//! [`BatchedOps`] and [`RawOps`] apply a whole batch of one gate kind from
//! plain `usize` indices, and [`CommandBuffer`] collects gates of several kinds
//! and applies them in program order. On `SparseStab` these forward to the
//! standard [`CliffordGateable`] gate methods, so they
//! give exactly the same state.
//!
//! # Example
//!
//! ```
//! use pecos_simulators::{SparseStab, BatchedOps};
//!
//! let mut sim = SparseStab::new(100);
//!
//! let qubits: Vec<_> = (0..100).collect();
//! sim.h_batched(&qubits);
//! ```

use crate::CliffordGateable;
use crate::sparse_stab::SparseStabGeneric;
use pecos_core::{IndexSet, QubitId};
use pecos_random::{Rng, SeedableRng};
use smallvec::SmallVec;
use std::fmt::Debug;

/// Extension trait for batched operations on `SparseStab` from `usize` indices.
///
/// Each method applies one batch of a gate kind with the same result as the
/// standard [`CliffordGateable`] method.
///
/// The [`CliffordGateable`] batched-target precondition applies: a batch must
/// not repeat a qubit, including across all pairs of a two-qubit batch. These
/// methods do not check it.
pub trait BatchedOps {
    /// Applies H gates to multiple qubits.
    fn h_batched(&mut self, qubits: &[usize]) -> &mut Self;

    /// Applies X gates to multiple qubits.
    fn x_batched(&mut self, qubits: &[usize]) -> &mut Self;

    /// Applies Z gates to multiple qubits.
    fn z_batched(&mut self, qubits: &[usize]) -> &mut Self;

    /// Applies SZ (S) gates to multiple qubits.
    fn sz_batched(&mut self, qubits: &[usize]) -> &mut Self;

    /// Applies CX gates to multiple qubit pairs.
    ///
    /// Qubits are provided as pairs: [c0, t0, c1, t1, ...]
    ///
    /// # Panics
    /// Pairs must name two distinct qubits. The simulators in this crate panic before
    /// mutation if the list has an odd length, a pair repeats a qubit, or an operand
    /// is out of bounds.
    fn cx_batched(&mut self, qubits: &[usize]) -> &mut Self;

    /// Applies CZ gates to multiple qubit pairs.
    ///
    /// # Panics
    /// Pairs must name two distinct qubits. The simulators in this crate panic before
    /// mutation if the list has an odd length, a pair repeats a qubit, or an operand
    /// is out of bounds.
    fn cz_batched(&mut self, qubits: &[usize]) -> &mut Self;
}

/// Converts `usize` indices to the `QubitId`s the standard gate methods take.
fn qubit_ids(qubits: &[usize]) -> SmallVec<[QubitId; 16]> {
    qubits.iter().map(|&q| QubitId(q)).collect()
}

/// Converts flat `[a0, b0, a1, b1, ...]` indices to pairs after checking that
/// the list has whole pairs, no pair repeats a qubit, and every operand fits
/// the register.
fn checked_pairs(
    gate: &str,
    qubits: &[usize],
    num_qubits: usize,
) -> SmallVec<[(QubitId, QubitId); 8]> {
    let (pairs, leftover) = qubits.as_chunks::<2>();
    assert!(
        leftover.is_empty(),
        "{gate} takes flat qubit pairs; got an odd number of qubits ({})",
        qubits.len()
    );
    for &[a, b] in pairs {
        assert_ne!(
            a, b,
            "{gate} requires distinct qubits; repeated qubit {a} appears twice in a pair"
        );
        for qubit in [a, b] {
            assert!(
                qubit < num_qubits,
                "{gate}: qubit {qubit} is outside the {num_qubits}-qubit register"
            );
        }
    }
    pairs
        .iter()
        .map(|&[a, b]| (QubitId(a), QubitId(b)))
        .collect()
}

impl<S: IndexSet, R: SeedableRng + Rng + Debug> BatchedOps for SparseStabGeneric<S, R> {
    #[inline]
    fn h_batched(&mut self, qubits: &[usize]) -> &mut Self {
        self.h(&qubit_ids(qubits))
    }

    #[inline]
    fn x_batched(&mut self, qubits: &[usize]) -> &mut Self {
        self.x(&qubit_ids(qubits))
    }

    #[inline]
    fn z_batched(&mut self, qubits: &[usize]) -> &mut Self {
        self.z(&qubit_ids(qubits))
    }

    #[inline]
    fn sz_batched(&mut self, qubits: &[usize]) -> &mut Self {
        self.sz(&qubit_ids(qubits))
    }

    #[inline]
    fn cx_batched(&mut self, qubits: &[usize]) -> &mut Self {
        let pairs = checked_pairs("CX", qubits, self.num_qubits);
        self.cx(&pairs)
    }

    #[inline]
    fn cz_batched(&mut self, qubits: &[usize]) -> &mut Self {
        let pairs = checked_pairs("CZ", qubits, self.num_qubits);
        self.cz(&pairs)
    }
}

// ============================================================================
// Raw Operations (usize indices)
// ============================================================================

/// Trait for raw operations using usize indices directly.
///
/// Each method converts the indices to `QubitId`s and calls the standard
/// [`CliffordGateable`] method.
///
/// The [`CliffordGateable`] batched-target precondition applies: a batch must
/// not repeat a qubit, including across all pairs of a two-qubit batch. These
/// methods do not check it.
pub trait RawOps {
    /// Apply H gates using raw usize indices.
    fn h_raw(&mut self, qubits: &[usize]) -> &mut Self;

    /// Apply CX gates using raw usize indices (pairs: [c0, t0, c1, t1, ...]).
    ///
    /// # Panics
    /// Panics before mutation if the list has an odd length. `SparseStab` also
    /// panics before mutation if a pair repeats a qubit or an operand is outside
    /// the register.
    fn cx_raw(&mut self, qubits: &[usize]) -> &mut Self;

    /// Measure qubits using raw usize indices.
    fn mz_raw(&mut self, qubits: &[usize]) -> Vec<crate::MeasurementResult>;
}

impl<S: IndexSet, R: SeedableRng + Rng + Debug> RawOps for SparseStabGeneric<S, R> {
    #[inline]
    fn h_raw(&mut self, qubits: &[usize]) -> &mut Self {
        self.h(&qubit_ids(qubits))
    }

    #[inline]
    fn cx_raw(&mut self, qubits: &[usize]) -> &mut Self {
        let (pairs, leftover) = qubits.as_chunks::<2>();
        assert!(
            leftover.is_empty(),
            "cx_raw takes flat qubit pairs; got an odd number of qubits ({})",
            qubits.len()
        );
        let pairs: SmallVec<[(QubitId, QubitId); 8]> = pairs
            .iter()
            .map(|pair| (QubitId(pair[0]), QubitId(pair[1])))
            .collect();
        self.cx(&pairs)
    }

    #[inline]
    fn mz_raw(&mut self, qubits: &[usize]) -> Vec<crate::MeasurementResult> {
        self.mz(&qubit_ids(qubits))
    }
}

// ============================================================================
// Command Buffer for Deferred Execution
// ============================================================================

/// A command buffer that collects gates and applies them later, in the order
/// they were added.
///
/// # Example
///
/// ```
/// use pecos_simulators::{SparseStab, CommandBuffer};
///
/// let mut sim = SparseStab::new(8);
/// let mut buffer = CommandBuffer::new();
///
/// // Accumulate gates
/// buffer.h(&[0, 1, 2, 3]);
/// buffer.cx(&[(0, 1), (2, 3)]);
/// buffer.h(&[4, 5, 6, 7]);
///
/// // Apply them in program order
/// buffer.flush(&mut sim);
/// ```
#[derive(Debug, Default)]
pub struct CommandBuffer {
    /// Buffered gates in program order.
    gates: Vec<BufferedGate>,
}

/// One buffered gate.
#[derive(Debug, Clone, Copy)]
enum BufferedGate {
    H(usize),
    X(usize),
    Z(usize),
    SZ(usize),
    CX(usize, usize),
    CZ(usize, usize),
}

impl BufferedGate {
    fn qubits(self) -> SmallVec<[usize; 2]> {
        match self {
            Self::H(q) | Self::X(q) | Self::Z(q) | Self::SZ(q) => smallvec::smallvec![q],
            Self::CX(a, b) | Self::CZ(a, b) => smallvec::smallvec![a, b],
        }
    }
}

impl CommandBuffer {
    /// Creates a new empty command buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a command buffer with room for `single_qubit` single-qubit gates
    /// and `two_qubit` two-qubit gates.
    #[must_use]
    pub fn with_capacity(single_qubit: usize, two_qubit: usize) -> Self {
        Self {
            gates: Vec::with_capacity(single_qubit + two_qubit),
        }
    }

    /// Adds H gates to the buffer.
    #[inline]
    pub fn h(&mut self, qubits: &[usize]) -> &mut Self {
        self.gates
            .extend(qubits.iter().map(|&q| BufferedGate::H(q)));
        self
    }

    /// Adds X gates to the buffer.
    #[inline]
    pub fn x(&mut self, qubits: &[usize]) -> &mut Self {
        self.gates
            .extend(qubits.iter().map(|&q| BufferedGate::X(q)));
        self
    }

    /// Adds Z gates to the buffer.
    #[inline]
    pub fn z(&mut self, qubits: &[usize]) -> &mut Self {
        self.gates
            .extend(qubits.iter().map(|&q| BufferedGate::Z(q)));
        self
    }

    /// Adds SZ gates to the buffer.
    #[inline]
    pub fn sz(&mut self, qubits: &[usize]) -> &mut Self {
        self.gates
            .extend(qubits.iter().map(|&q| BufferedGate::SZ(q)));
        self
    }

    /// Adds CX gates to the buffer.
    ///
    /// # Panics
    /// Panics before buffering any gates if a pair repeats a qubit.
    #[inline]
    pub fn cx(&mut self, pairs: &[(usize, usize)]) -> &mut Self {
        for &(a, b) in pairs {
            assert_ne!(
                a, b,
                "CX requires distinct qubits; repeated qubit {a} appears twice in a pair"
            );
        }
        self.gates
            .extend(pairs.iter().map(|&(c, t)| BufferedGate::CX(c, t)));
        self
    }

    /// Adds CZ gates to the buffer.
    ///
    /// # Panics
    /// Panics before buffering any gates if a pair repeats a qubit.
    #[inline]
    pub fn cz(&mut self, pairs: &[(usize, usize)]) -> &mut Self {
        for &(a, b) in pairs {
            assert_ne!(
                a, b,
                "CZ requires distinct qubits; repeated qubit {a} appears twice in a pair"
            );
        }
        self.gates
            .extend(pairs.iter().map(|&(q1, q2)| BufferedGate::CZ(q1, q2)));
        self
    }

    /// Returns true if the buffer has no pending operations.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.gates.is_empty()
    }

    /// Clears all pending operations without executing them.
    #[inline]
    pub fn clear(&mut self) {
        self.gates.clear();
    }

    /// Applies all buffered gates to the simulator in the order they were added
    /// and clears the buffer.
    ///
    /// # Panics
    /// Panics before changing the simulator or clearing the buffer if a buffered
    /// qubit is outside the simulator's register.
    pub fn flush<S: IndexSet, R: SeedableRng + Rng + Debug>(
        &mut self,
        sim: &mut SparseStabGeneric<S, R>,
    ) {
        for gate in &self.gates {
            for qubit in gate.qubits() {
                assert!(
                    qubit < sim.num_qubits,
                    "CommandBuffer::flush: qubit {qubit} is outside the {}-qubit register",
                    sim.num_qubits
                );
            }
        }
        for &gate in &self.gates {
            match gate {
                BufferedGate::H(q) => sim.h(&[QubitId(q)]),
                BufferedGate::X(q) => sim.x(&[QubitId(q)]),
                BufferedGate::Z(q) => sim.z(&[QubitId(q)]),
                BufferedGate::SZ(q) => sim.sz(&[QubitId(q)]),
                BufferedGate::CX(c, t) => sim.cx(&[(QubitId(c), QubitId(t))]),
                BufferedGate::CZ(q1, q2) => sim.cz(&[(QubitId(q1), QubitId(q2))]),
            };
        }
        self.gates.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SparseStab;

    #[test]
    fn test_h_batched_matches_sequential() {
        let mut sim1 = SparseStab::with_seed(10, 42);
        let mut sim2 = SparseStab::with_seed(10, 42);

        // Sequential H
        for q in 0..10 {
            sim1.h(&[QubitId(q)]);
        }

        // Batched H
        let qubits: Vec<usize> = (0..10).collect();
        sim2.h_batched(&qubits);

        // Compare states
        assert_eq!(format!("{:?}", sim1.stabs), format!("{:?}", sim2.stabs));
        assert_eq!(format!("{:?}", sim1.destabs), format!("{:?}", sim2.destabs));
    }

    #[test]
    fn test_x_batched_matches_sequential() {
        let mut sim1 = SparseStab::with_seed(10, 42);
        let mut sim2 = SparseStab::with_seed(10, 42);

        // Apply some H gates first to create non-trivial state
        for q in 0..5 {
            sim1.h(&[QubitId(q)]);
            sim2.h(&[QubitId(q)]);
        }

        // Sequential X
        for q in 0..10 {
            sim1.x(&[QubitId(q)]);
        }

        // Batched X
        let qubits: Vec<usize> = (0..10).collect();
        sim2.x_batched(&qubits);

        assert_eq!(format!("{:?}", sim1.stabs), format!("{:?}", sim2.stabs));
    }

    #[test]
    fn test_cx_batched_matches_sequential() {
        let mut sim1 = SparseStab::with_seed(8, 42);
        let mut sim2 = SparseStab::with_seed(8, 42);

        // Apply some H gates first
        for q in [0, 2, 4, 6] {
            sim1.h(&[QubitId(q)]);
            sim2.h(&[QubitId(q)]);
        }

        // Sequential CX
        sim1.cx(&[(QubitId(0), QubitId(1))]);
        sim1.cx(&[(QubitId(2), QubitId(3))]);
        sim1.cx(&[(QubitId(4), QubitId(5))]);
        sim1.cx(&[(QubitId(6), QubitId(7))]);

        // Batched CX
        sim2.cx_batched(&[0, 1, 2, 3, 4, 5, 6, 7]);

        assert_eq!(format!("{:?}", sim1.stabs), format!("{:?}", sim2.stabs));
        assert_eq!(format!("{:?}", sim1.destabs), format!("{:?}", sim2.destabs));
    }

    #[test]
    fn test_command_buffer_basic() {
        let mut sim1 = SparseStab::with_seed(8, 42);
        let mut sim2 = SparseStab::with_seed(8, 42);

        // Direct calls
        sim1.h(&[QubitId(0), QubitId(1), QubitId(2), QubitId(3)]);
        sim1.cx(&[(QubitId(0), QubitId(1)), (QubitId(2), QubitId(3))]);

        // Via command buffer
        let mut buffer = CommandBuffer::new();
        buffer.h(&[0, 1, 2, 3]);
        buffer.cx(&[(0, 1), (2, 3)]);
        buffer.flush(&mut sim2);

        assert_eq!(format!("{:?}", sim1.stabs), format!("{:?}", sim2.stabs));
    }

    #[test]
    fn command_buffer_runs_gates_in_program_order() {
        type Step = fn(&mut SparseStab, &mut CommandBuffer);
        // Each sequence goes wrong if gates are grouped by kind and each kind
        // runs as one standard batch: a later gate kind on the same qubit, a
        // qubit shared across pairs, and a qubit repeated within one call.
        let sequences: [(&str, &[Step]); 4] = [
            (
                "h then x on one qubit",
                &[
                    |sim, buf| {
                        sim.h(&[QubitId(0)]);
                        buf.h(&[0]);
                    },
                    |sim, buf| {
                        sim.x(&[QubitId(0)]);
                        buf.x(&[0]);
                    },
                ],
            ),
            (
                "h, cx, h on a shared control",
                &[
                    |sim, buf| {
                        sim.h(&[QubitId(0)]);
                        buf.h(&[0]);
                    },
                    |sim, buf| {
                        sim.cx(&[(QubitId(0), QubitId(1))]);
                        buf.cx(&[(0, 1)]);
                    },
                    |sim, buf| {
                        sim.h(&[QubitId(0)]);
                        buf.h(&[0]);
                    },
                ],
            ),
            (
                "cz chain sharing a qubit",
                &[
                    |sim, buf| {
                        sim.h(&[QubitId(0), QubitId(1), QubitId(2)]);
                        buf.h(&[0, 1, 2]);
                    },
                    |sim, buf| {
                        sim.cz(&[(QubitId(0), QubitId(1))]);
                        sim.cz(&[(QubitId(1), QubitId(2))]);
                        buf.cz(&[(0, 1), (1, 2)]);
                    },
                ],
            ),
            (
                "repeated qubit in one call",
                &[|sim, buf| {
                    sim.h(&[QubitId(0)]);
                    sim.sz(&[QubitId(0)]);
                    sim.sz(&[QubitId(0)]);
                    sim.h(&[QubitId(0)]);
                    buf.h(&[0]).sz(&[0, 0]).h(&[0]);
                }],
            ),
        ];
        for (name, steps) in sequences {
            let mut sequential = SparseStab::with_seed(3, 42);
            let mut buffered = SparseStab::with_seed(3, 42);
            let mut buffer = CommandBuffer::new();
            for step in steps {
                step(&mut sequential, &mut buffer);
            }
            buffer.flush(&mut buffered);

            assert!(buffer.is_empty(), "{name}");
            assert_eq!(
                format!("{:?}", sequential.stabs),
                format!("{:?}", buffered.stabs),
                "{name}"
            );
            assert_eq!(
                format!("{:?}", sequential.destabs),
                format!("{:?}", buffered.destabs),
                "{name}"
            );
        }
    }

    #[test]
    fn batched_ops_match_standard_gates_with_y_support_and_destab_signs() {
        type Op = (&'static str, fn(&mut SparseStab), fn(&mut SparseStab));
        // Each op runs on a state with Y and XX support (qubits 4 and 5 hold a
        // Bell pair), with destabilizer sign tracking on, so sign rules and
        // destabilizer signs both matter.
        let ops: [Op; 6] = [
            (
                "H",
                |s| {
                    s.h_batched(&[0, 1, 2, 3, 6]);
                },
                |s| {
                    s.h(&[QubitId(0), QubitId(1), QubitId(2), QubitId(3), QubitId(6)]);
                },
            ),
            (
                "X",
                |s| {
                    s.x_batched(&[1, 3]);
                },
                |s| {
                    s.x(&[QubitId(1), QubitId(3)]);
                },
            ),
            (
                "Z",
                |s| {
                    s.z_batched(&[0, 1]);
                },
                |s| {
                    s.z(&[QubitId(0), QubitId(1)]);
                },
            ),
            (
                "SZ",
                |s| {
                    s.sz_batched(&[0, 3]);
                },
                |s| {
                    s.sz(&[QubitId(0), QubitId(3)]);
                },
            ),
            (
                "CX",
                |s| {
                    s.cx_batched(&[0, 1, 2, 3]);
                },
                |s| {
                    s.cx(&[(QubitId(0), QubitId(1)), (QubitId(2), QubitId(3))]);
                },
            ),
            (
                "CZ",
                |s| {
                    s.cz_batched(&[0, 1, 4, 5]);
                },
                |s| {
                    s.cz(&[(QubitId(0), QubitId(1)), (QubitId(4), QubitId(5))]);
                },
            ),
        ];
        for (name, batched_op, standard_op) in ops {
            let prepare = || {
                let mut sim = SparseStab::with_seed(7, 42).with_destab_sign_tracking();
                sim.h(&[QubitId(0), QubitId(1), QubitId(2), QubitId(3)])
                    .cx(&[(QubitId(0), QubitId(1))])
                    .sz(&[QubitId(0), QubitId(3)])
                    .h(&[QubitId(1)])
                    .x(&[QubitId(2)]);
                // A Bell pair: CZ maps XX to YY = -(XZ)(XZ), so the stored sign must flip.
                sim.h(&[QubitId(4)]).cx(&[(QubitId(4), QubitId(5))]);
                // SZ on qubit 6 leaves its destabilizer with both X and Z there,
                // where H must update the destabilizer sign.
                sim.sz(&[QubitId(6)]);
                sim
            };
            let mut batched = prepare();
            let mut standard = prepare();
            batched_op(&mut batched);
            standard_op(&mut standard);

            assert_eq!(
                format!("{:?}", batched.stabs),
                format!("{:?}", standard.stabs),
                "{name} stabilizers"
            );
            assert_eq!(
                format!("{:?}", batched.destabs),
                format!("{:?}", standard.destabs),
                "{name} destabilizers"
            );
        }
    }

    #[test]
    #[should_panic(expected = "CX takes flat qubit pairs; got an odd number of qubits (3)")]
    fn cx_batched_rejects_odd_length_pair_list() {
        SparseStab::new(3).cx_batched(&[0, 1, 2]);
    }

    #[test]
    #[should_panic(expected = "CZ takes flat qubit pairs; got an odd number of qubits (1)")]
    fn cz_batched_rejects_odd_length_pair_list() {
        SparseStab::new(3).cz_batched(&[0]);
    }

    #[test]
    #[should_panic(expected = "cx_raw takes flat qubit pairs; got an odd number of qubits (3)")]
    fn cx_raw_rejects_odd_length_pair_list() {
        SparseStab::new(3).cx_raw(&[0, 1, 2]);
    }
}
