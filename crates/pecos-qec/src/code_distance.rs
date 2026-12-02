// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the
// License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
// either express or implied. See the License for the specific language governing permissions and
// limitations under the License.

//! Connected-cluster distance searches for stabilizer codes.
//!
//! The reduction uses the connected-cluster method of Dumer, Kovalev and Pryadko
//! ([arXiv:1405.0348](https://arxiv.org/abs/1405.0348),
//! [arXiv:1611.07164](https://arxiv.org/abs/1611.07164)), surveyed in
//! [arXiv:2603.22532](https://arxiv.org/abs/2603.22532). A column of a binary check/logical pair
//! becomes a unit-weight mechanism: its check-row support is the detector set and its logical-row
//! support is the output set. The fault-distance engine can therefore search code distance without
//! duplicating the connected-cluster enumeration.

use crate::fault_tolerance::dem_builder::FaultMechanism;
#[cfg(test)]
use crate::fault_tolerance::fault_distance::connected_cluster_mechanism_distance_at_weight;
use crate::fault_tolerance::fault_distance::{
    connected_cluster_mechanism_distance, connected_cluster_mechanism_distance_with_seeds,
};
use crate::{
    DistanceProblem, DistanceProblemError, DistanceResult, FaultDistanceResult, ParityCheckMatrix,
    StabilizerCodeSpec,
};
use pecos_core::{BitSet, Pauli, PauliOperator, PauliString, QuarterPhase, QubitId};
use pecos_quantum::F2Matrix;
use thiserror::Error;

/// Invalid matrices or permutation symmetries for a code-distance search.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CodeSymmetryError {
    /// The matrices must describe the same qubits.
    #[error("{0}; supply H and L with matching widths")]
    Matrix(#[from] DistanceProblemError),
    /// A generator must have one image per qubit.
    #[error(
        "generator {generator} has length {actual}, expected {expected}; supply one image per qubit"
    )]
    GeneratorLength {
        /// Generator index.
        generator: usize,
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// Every image must be a valid column index.
    #[error("generator {generator} has out-of-range image {image}; use images below {num_qubits}")]
    ImageOutOfRange {
        /// Generator index.
        generator: usize,
        /// Invalid image.
        image: usize,
        /// Number of columns.
        num_qubits: usize,
    },
    /// A generator must be bijective.
    #[error("generator {generator} repeats image {image}; supply each column index exactly once")]
    RepeatedImage {
        /// Generator index.
        generator: usize,
        /// Repeated image.
        image: usize,
    },
    /// A check row leaves the check span.
    #[error(
        "generator {generator} maps H row {row} outside rowspace(H); use a permutation preserving the check space"
    )]
    CheckSpace {
        /// Generator index.
        generator: usize,
        /// Check row index.
        row: usize,
    },
    /// A logical row leaves the combined check/logical span.
    #[error(
        "generator {generator} maps L row {row} outside rowspace(H) + rowspace(L); use a permutation preserving logical triviality"
    )]
    LogicalTriviality {
        /// Generator index.
        generator: usize,
        /// Logical row index.
        row: usize,
    },
    /// Blocks must partition the qubits into nonempty cycles.
    #[error(
        "invalid period {period} for {num_qubits} qubits; use a nonzero period dividing num_qubits"
    )]
    InvalidPeriod {
        /// Number of qubits.
        num_qubits: usize,
        /// Supplied period.
        period: usize,
    },
}

/// Constructs `j -> (j / period) * period + (j % period + 1) % period`.
///
/// This expresses only within-block cyclic shifts; it cannot express, for example, the
/// bivariate-bicycle x-shift in the layout `block * l * m + x * m + y`.
///
/// # Errors
///
/// Returns [`CodeSymmetryError::InvalidPeriod`] if the period is zero or does not divide
/// `num_qubits`.
pub fn block_cyclic_translation(
    num_qubits: usize,
    period: usize,
) -> Result<Vec<usize>, CodeSymmetryError> {
    if period == 0 || !num_qubits.is_multiple_of(period) {
        return Err(CodeSymmetryError::InvalidPeriod { num_qubits, period });
    }
    Ok((0..num_qubits)
        .map(|j| (j / period) * period + (j % period + 1) % period)
        .collect())
}

fn packed_matrix_rows(matrix: &F2Matrix) -> Vec<BitSet> {
    (0..matrix.num_rows())
        .map(|row| {
            (0..matrix.num_cols())
                .filter(|&column| matrix.get(row, column) != 0)
                .collect()
        })
        .collect()
}

fn row_in_span(row: &mut BitSet, reduced: &[BitSet], pivots: &[usize]) -> bool {
    for (basis_row, &pivot) in pivots.iter().enumerate() {
        if row.contains(pivot) {
            *row ^= &reduced[basis_row];
        }
    }
    row.is_empty()
}

fn validate_code_symmetries(
    h: &F2Matrix,
    l: &F2Matrix,
    generators: &[Vec<usize>],
) -> Result<(), CodeSymmetryError> {
    let n = h.num_cols();
    if n != l.num_cols() {
        return Err(DistanceProblemError::MatrixWidthMismatch {
            h_width: n,
            l_width: l.num_cols(),
        }
        .into());
    }
    let mut seen = vec![false; n];
    for (generator, images) in generators.iter().enumerate() {
        if images.len() != n {
            return Err(CodeSymmetryError::GeneratorLength {
                generator,
                expected: n,
                actual: images.len(),
            });
        }
        seen.fill(false);
        for &image in images {
            if image >= n {
                return Err(CodeSymmetryError::ImageOutOfRange {
                    generator,
                    image,
                    num_qubits: n,
                });
            }
            if seen[image] {
                return Err(CodeSymmetryError::RepeatedImage { generator, image });
            }
            seen[image] = true;
        }
    }
    if generators.is_empty() {
        return Ok(());
    }
    // Preserve ker(H), equivalently rowspace(H), and the trivial kernel vectors
    // ker(H) intersect ker(L) = (rowspace(H) + rowspace(L))^perp. For a permutation,
    // mapping a spanning set into its span is equivalent to preserving that span.
    let (h_reduced, h_pivots) = h.row_reduce();
    let mut combined = F2Matrix::zeros(h.num_rows() + l.num_rows(), n);
    for (offset, matrix) in [(0, h), (h.num_rows(), l)] {
        for row in 0..matrix.num_rows() {
            for column in 0..n {
                combined.set(offset + row, column, matrix.get(row, column));
            }
        }
    }
    let (combined_reduced, combined_pivots) = combined.row_reduce();
    // Convert source and reduced rows once. Images stay packed, and reducing against a
    // pivot row uses word-wise XOR rather than visiting every column through F2Matrix::get.
    let h_rows = packed_matrix_rows(h);
    let l_rows = packed_matrix_rows(l);
    let h_reduced = packed_matrix_rows(&h_reduced);
    let combined_reduced = packed_matrix_rows(&combined_reduced);
    let mut image = BitSet::with_capacity(n);
    for (generator, images) in generators.iter().enumerate() {
        for (matrix, reduced, pivots, is_check) in [
            (&h_rows, &h_reduced, &h_pivots, true),
            (&l_rows, &combined_reduced, &combined_pivots, false),
        ] {
            for (row, source) in matrix.iter().enumerate() {
                image.clear();
                for column in source {
                    image.insert(images[column]);
                }
                if !row_in_span(&mut image, reduced, pivots) {
                    return Err(if is_check {
                        CodeSymmetryError::CheckSpace { generator, row }
                    } else {
                        CodeSymmetryError::LogicalTriviality { generator, row }
                    });
                }
            }
        }
    }
    Ok(())
}

fn symmetry_orbit_minima(num_qubits: usize, generators: &[Vec<usize>]) -> Vec<usize> {
    fn find(parents: &mut [usize], mut site: usize) -> usize {
        while parents[site] != site {
            parents[site] = parents[parents[site]];
            site = parents[site];
        }
        site
    }

    // Union-find on generator edges computes joint orbits without enumerating the group.
    // Attach the larger root to the smaller root so each representative is its orbit minimum.
    let mut parents: Vec<_> = (0..num_qubits).collect();
    for generator in generators {
        for (site, &image) in generator.iter().enumerate() {
            let left = find(&mut parents, site);
            let right = find(&mut parents, image);
            parents[left.max(right)] = left.min(right);
        }
    }
    (0..num_qubits)
        .filter(|&site| find(&mut parents, site) == site)
        .collect()
}

/// Computes connected-cluster distance using verified qubit-permutation symmetries.
///
/// A generator maps column `j` to column `generators[i][j]`. The distance (including `None`
/// within the budget) equals [`connected_cluster_code_distance`]. The sorted witness is SOME
/// minimum-weight nontrivial logical, **not necessarily the lexicographically smallest**:
/// this search stops at the first witness at the minimum weight. Empty generators search all
/// seeds, still stopping at the first witness.
///
/// # Errors
///
/// Returns [`CodeSymmetryError`] for unequal matrix widths, malformed permutations, or
/// permutations that fail to preserve the check space or logical triviality.
///
/// # Panics
///
/// Panics if either matrix row count exceeds the `u32` id space.
pub fn connected_cluster_code_distance_with_symmetry(
    h: &ParityCheckMatrix,
    l: &ParityCheckMatrix,
    max_weight: usize,
    generators: &[Vec<usize>],
) -> Result<Option<FaultDistanceResult>, CodeSymmetryError> {
    validate_code_symmetries(h.matrix(), l.matrix(), generators)?;
    // Root coverage (arXiv:2611.21709): for a minimum nontrivial logical W, choose the
    // occupied orbit with smallest minimum r. Some group element maps an occupied site to r.
    // Every index below r belongs to an earlier, unoccupied orbit, which remains unoccupied
    // under the group. Thus min(gW) = r, a seed, and the span conditions preserve both weight
    // and logical nontriviality. See https://arxiv.org/abs/2611.21709.
    let seeds = symmetry_orbit_minima(h.num_qubits(), generators);
    let mechanisms = mechanisms_from_matrices(h.matrix(), l.matrix());
    let num_outputs =
        u32::try_from(l.matrix().num_rows()).expect("logical row count fits in the u32 id space");
    Ok(connected_cluster_mechanism_distance_with_seeds(
        &mechanisms,
        num_outputs,
        max_weight,
        &seeds,
    ))
}

/// Outcome of a budgeted connected-cluster stabilizer-code distance search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StabilizerDistanceSearchOutcome {
    /// The exact distance and a minimum-weight logical operator were found.
    Certified(DistanceResult),
    /// No logical operator was found through the requested physical weight.
    BudgetExhausted {
        /// Largest physical weight included in the search.
        max_weight: usize,
    },
}

fn mechanisms_from_matrices(h: &F2Matrix, l: &F2Matrix) -> Vec<FaultMechanism> {
    assert_eq!(
        h.num_cols(),
        l.num_cols(),
        "code-distance matrices must have matching widths"
    );
    let num_detectors =
        u32::try_from(h.num_rows()).expect("check row count fits in the u32 id space");
    let num_outputs =
        u32::try_from(l.num_rows()).expect("logical row count fits in the u32 id space");

    (0..h.num_cols())
        .map(|column| {
            FaultMechanism::from_unsorted(
                (0..num_detectors).filter(|&row| h.get(row as usize, column) == 1),
                (0..num_outputs).filter(|&row| l.get(row as usize, column) == 1),
            )
        })
        .collect()
}

fn matrix_distance(h: &F2Matrix, l: &F2Matrix, max_weight: usize) -> Option<FaultDistanceResult> {
    let mechanisms = mechanisms_from_matrices(h, l);
    let num_outputs =
        u32::try_from(l.num_rows()).expect("logical row count fits in the u32 id space");
    connected_cluster_mechanism_distance(&mechanisms, num_outputs, max_weight)
}

/// Computes connected-cluster distance for a binary `(H, L)` pair.
///
/// Column `j` is one unit-weight mechanism, so returned mechanism indices are qubit indices.
/// `H e = 0` enforces an undetectable support and `L e != 0` enforces a nontrivial logical effect.
///
/// # Panics
///
/// Panics if the matrices have different widths or either row count exceeds the `u32` id space.
#[must_use]
pub fn connected_cluster_code_distance(
    h: &ParityCheckMatrix,
    l: &ParityCheckMatrix,
    max_weight: usize,
) -> Option<FaultDistanceResult> {
    matrix_distance(h.matrix(), l.matrix(), max_weight)
}

/// Computes pure-X distance for a CSS-form stabilizer code.
///
/// # Errors
///
/// Returns the same CSS-form and bounds errors as
/// [`DistanceProblem::from_css_code_x_distance`].
pub fn x_distance(
    code: &StabilizerCodeSpec,
    max_weight: usize,
) -> Result<Option<FaultDistanceResult>, DistanceProblemError> {
    let problem = DistanceProblem::from_css_code_x_distance(code)?;
    let (h, l) = problem.matrices();
    Ok(matrix_distance(h, l, max_weight))
}

/// Computes pure-Z distance for a CSS-form stabilizer code.
///
/// # Errors
///
/// Returns the same CSS-form and bounds errors as
/// [`DistanceProblem::from_css_code_z_distance`].
pub fn z_distance(
    code: &StabilizerCodeSpec,
    max_weight: usize,
) -> Result<Option<FaultDistanceResult>, DistanceProblemError> {
    let problem = DistanceProblem::from_css_code_z_distance(code)?;
    let (h, l) = problem.matrices();
    Ok(matrix_distance(h, l, max_weight))
}

fn single_qubit_pauli(pauli: Pauli, qubit: usize) -> PauliString {
    PauliString::with_phase_and_paulis(QuarterPhase::PlusOne, vec![(pauli, QubitId::new(qubit))])
        .expect("witness conversion emits at most one Pauli per enumerated qubit")
}

pub(crate) fn mechanisms_from_stabilizer_code(
    code: &StabilizerCodeSpec,
) -> Result<Vec<FaultMechanism>, DistanceProblemError> {
    // Reuse the symplectic constructor's established out-of-range validation. Logical
    // completeness is enforced by each ordinary-code entry point; subsystem distance applies
    // its gauge-aware count before reaching this shared mechanism construction.
    DistanceProblem::from_stabilizer_spec_without_logical_completeness(code)?;
    let logicals: Vec<_> = code.logical_zs().iter().chain(code.logical_xs()).collect();

    Ok((0..code.num_qubits())
        .flat_map(|qubit| {
            [Pauli::X, Pauli::Y, Pauli::Z].map(|pauli| {
                let error = single_qubit_pauli(pauli, qubit);
                FaultMechanism::from_unsorted(
                    code.stabilizers()
                        .iter()
                        .enumerate()
                        .filter(|(_, stabilizer)| error.anticommutes_with(stabilizer))
                        .map(|(index, _)| {
                            u32::try_from(index).expect("stabilizer count fits in the u32 id space")
                        }),
                    logicals
                        .iter()
                        .enumerate()
                        .filter(|(_, logical)| error.anticommutes_with(logical))
                        .map(|(index, _)| {
                            u32::try_from(index).expect("logical count fits in the u32 id space")
                        }),
                )
            })
        })
        .collect())
}

fn xor_pauli(left: Pauli, right: Pauli) -> Pauli {
    match (left, right) {
        (Pauli::I, pauli) | (pauli, Pauli::I) => pauli,
        (Pauli::X, Pauli::X) | (Pauli::Y, Pauli::Y) | (Pauli::Z, Pauli::Z) => Pauli::I,
        (Pauli::X, Pauli::Y) | (Pauli::Y, Pauli::X) => Pauli::Z,
        (Pauli::X, Pauli::Z) | (Pauli::Z, Pauli::X) => Pauli::Y,
        (Pauli::Y, Pauli::Z) | (Pauli::Z, Pauli::Y) => Pauli::X,
    }
}

fn mechanism_witness_to_pauli(num_qubits: usize, mechanism_indices: &[usize]) -> PauliString {
    let mut paulis = vec![Pauli::I; num_qubits];
    for &mechanism_index in mechanism_indices {
        let qubit = mechanism_index / 3;
        let pauli = [Pauli::X, Pauli::Y, Pauli::Z][mechanism_index % 3];
        paulis[qubit] = xor_pauli(paulis[qubit], pauli);
    }
    PauliString::with_phase_and_paulis(
        QuarterPhase::PlusOne,
        paulis
            .into_iter()
            .enumerate()
            .filter(|(_, pauli)| *pauli != Pauli::I)
            .map(|(qubit, pauli)| (pauli, QubitId::new(qubit)))
            .collect(),
    )
    .expect("witness conversion emits at most one Pauli per enumerated qubit")
}

/// Computes connected-cluster distance for any stabilizer code specification.
///
/// Each qubit supplies X, Y, and Z mechanisms whose detector and output sets are their
/// anticommuting stabilizers and logicals. Although the engine counts mechanisms, a minimum
/// solution never needs two mechanisms on one qubit: the binary effect rows for X and Z XOR
/// exactly to the Y row (and likewise for the other pairs), so replacing either pair by the third
/// mechanism gives the same effect at strictly lower weight. Thus a physical-support minimum
/// exists among the mechanism-count minima, and the connected-cluster argument of Dumer,
/// Kovalev and Pryadko ([arXiv:1405.0348](https://arxiv.org/abs/1405.0348),
/// [arXiv:1611.07164](https://arxiv.org/abs/1611.07164)) applies (support irreducibility is also
/// discussed in [arXiv:1412.6172](https://arxiv.org/abs/1412.6172)); surveyed in
/// [arXiv:2603.22532](https://arxiv.org/abs/2603.22532).
///
/// # Errors
///
/// Returns a stabilizer-spec error if the logical basis is incomplete or the code encodes no
/// logical qubits. Returns [`DistanceProblemError::QubitOutOfRange`] if an operator addresses a
/// qubit outside the declared code width.
///
/// # Panics
///
/// Panics if the stabilizer or logical count exceeds the `u32` id space.
pub fn stabilizer_code_distance(
    code: &StabilizerCodeSpec,
    max_weight: usize,
) -> Result<StabilizerDistanceSearchOutcome, DistanceProblemError> {
    code.verify_as_complete_code()?;
    // No qubit-support witness can weigh more than the code's qubit count, so a larger
    // budget is semantically exhaustive: clamp it. A verified complete spec encodes at
    // least one logical qubit, and its logical operators weigh at most `num_qubits`, so
    // a completed search at the clamped budget always certifies — `BudgetExhausted`
    // therefore always carries a budget below `num_qubits`, keeping the
    // `lower_bound = max_weight + 1` invariant free of overflow.
    let max_weight = max_weight.min(code.num_qubits());
    Ok(
        match stabilizer_code_distance_without_logical_completeness(code, max_weight)? {
            Some(result) => StabilizerDistanceSearchOutcome::Certified(result),
            None => StabilizerDistanceSearchOutcome::BudgetExhausted { max_weight },
        },
    )
}

/// Searches after a caller has validated either ordinary or subsystem logical completeness.
pub(crate) fn stabilizer_code_distance_without_logical_completeness(
    code: &StabilizerCodeSpec,
    max_weight: usize,
) -> Result<Option<DistanceResult>, DistanceProblemError> {
    let mechanisms = mechanisms_from_stabilizer_code(code)?;
    let num_outputs = u32::try_from(code.logical_zs().len() + code.logical_xs().len())
        .expect("logical count fits in the u32 id space");
    let Some(result) = connected_cluster_mechanism_distance(&mechanisms, num_outputs, max_weight)
    else {
        return Ok(None);
    };
    let min_weight_operator =
        mechanism_witness_to_pauli(code.num_qubits(), &result.mechanism_indices);
    debug_assert_eq!(min_weight_operator.weight(), result.distance);
    Ok(Some(DistanceResult {
        distance: result.distance,
        min_weight_operator,
    }))
}

#[cfg(test)]
fn matrix_distance_at_weight(
    h: &F2Matrix,
    l: &F2Matrix,
    weight: usize,
) -> Option<FaultDistanceResult> {
    let mechanisms = mechanisms_from_matrices(h, l);
    let num_outputs =
        u32::try_from(l.num_rows()).expect("logical row count fits in the u32 id space");
    connected_cluster_mechanism_distance_at_weight(&mechanisms, num_outputs, weight)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        StabilizerCode, StabilizerCodeSpecError, bounded_enumeration_stabilizer_distance,
        bounded_enumeration_x_distance, bounded_enumeration_z_distance, certified_distance,
    };
    use pecos_core::{PauliOperator, X, Xs, Y, Ys, Z, Zs};
    use proptest::prelude::*;
    use rand::rngs::SmallRng;
    use rand::seq::SliceRandom;
    use rand::{RngExt, SeedableRng};
    use std::time::Instant;

    fn assert_symmetry_distance(
        h: &ParityCheckMatrix,
        l: &ParityCheckMatrix,
        max_weight: usize,
        generators: &[Vec<usize>],
    ) -> Option<FaultDistanceResult> {
        let plain = connected_cluster_code_distance(h, l, max_weight);
        let symmetric =
            connected_cluster_code_distance_with_symmetry(h, l, max_weight, generators).unwrap();
        assert_eq!(
            symmetric.as_ref().map(|result| result.distance),
            plain.as_ref().map(|result| result.distance)
        );
        if let Some(result) = &symmetric {
            let indices = &result.mechanism_indices;
            assert_eq!(indices.len(), result.distance);
            assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(indices.iter().all(|&index| index < h.num_qubits()));
            let parity = |matrix: &F2Matrix, row| {
                indices
                    .iter()
                    .fold(0, |sum, &column| sum ^ matrix.get(row, column))
            };
            assert!((0..h.num_checks()).all(|row| parity(h.matrix(), row) == 0));
            assert!((0..l.num_checks()).any(|row| parity(l.matrix(), row) != 0));
        }
        symmetric
    }

    fn circulant_matrix(period: usize, n: usize, seeds: &[Vec<u8>]) -> ParityCheckMatrix {
        let mut rows = Vec::new();
        for seed in seeds {
            for shift in 0..period {
                let mut row = vec![0; n];
                for (column, &bit) in seed.iter().enumerate() {
                    row[column / period * period + (column % period + shift) % period] = bit;
                }
                rows.push(row);
            }
        }
        if rows.is_empty() {
            ParityCheckMatrix::zeros(0, n)
        } else {
            ParityCheckMatrix::from_dense(rows).unwrap()
        }
    }

    fn relabel_symmetry_problem(
        h: &ParityCheckMatrix,
        l: &ParityCheckMatrix,
        generators: &[Vec<usize>],
        labels: &[usize],
    ) -> (ParityCheckMatrix, ParityCheckMatrix, Vec<Vec<usize>>) {
        let relabel_matrix = |matrix: &ParityCheckMatrix| {
            let rows: Vec<_> = matrix
                .rows()
                .into_iter()
                .map(|row| {
                    let mut image = vec![0; labels.len()];
                    for (column, &destination) in labels.iter().enumerate() {
                        image[destination] = row[column];
                    }
                    image
                })
                .collect();
            if rows.is_empty() {
                ParityCheckMatrix::zeros(0, labels.len())
            } else {
                ParityCheckMatrix::from_dense(rows).unwrap()
            }
        };
        let generators = generators
            .iter()
            .map(|generator| {
                let mut conjugate = vec![0; labels.len()];
                for (column, &destination) in generator.iter().enumerate() {
                    // Conjugation by the relabelling p: (p g p^-1)[p(j)] = p(g(j)).
                    conjugate[labels[column]] = labels[destination];
                }
                conjugate
            })
            .collect();
        (relabel_matrix(h), relabel_matrix(l), generators)
    }

    #[test]
    #[ignore = "release timing probe for symmetry validation"]
    fn symmetry_validation_timing_probe() {
        fn measure(label: &str, h: &F2Matrix, l: &F2Matrix, generators: &[Vec<usize>]) {
            let mut best = std::time::Duration::MAX;
            for _ in 0..3 {
                let started = Instant::now();
                validate_code_symmetries(h, l, generators).unwrap();
                best = best.min(started.elapsed());
            }
            println!("{label}: {:.6} s (best of 3)", best.as_secs_f64());
        }

        let mut rng = SmallRng::seed_from_u64(0xDE05_E123_5678_9ABC);
        for n in [1024, 2048, 3072] {
            // Construction and rank selection are untimed. Full rank makes the nontrivial
            // cyclic permutation a genuine symmetry, with all validation rows exercised.
            let h = loop {
                let rows = (0..n)
                    .map(|_| (0..n).map(|_| u8::from(rng.random_bool(0.5))).collect())
                    .collect();
                let h = F2Matrix::from_rows(rows);
                if h.row_reduce().1.len() == n {
                    break h;
                }
            };
            measure(
                &format!("dense {n}"),
                &h,
                &F2Matrix::zeros(0, n),
                &[block_cyclic_translation(n, n).unwrap()],
            );
        }
        let (h, l, _) = bb_code_pair(6, 6);
        measure(
            "BB 72",
            h.matrix(),
            l.matrix(),
            &product_translations(2, 6, 6),
        );
    }

    #[test]
    fn symmetry_seeded_random_circulants_match_plain_distance() {
        let mut rng = SmallRng::seed_from_u64(0x5EED_C1AC_0123_4567);
        for _ in 0..128 {
            let period = rng.random_range(1..=4);
            let n = period * rng.random_range(1..=3);
            let mut matrix = || {
                let seeds: Vec<Vec<u8>> = (0..rng.random_range(0..=2))
                    .map(|_| (0..n).map(|_| u8::from(rng.random_bool(0.5))).collect())
                    .collect();
                circulant_matrix(period, n, &seeds)
            };
            let h = matrix();
            let l = matrix();
            let generators = [block_cyclic_translation(n, period).unwrap()];
            let mut labels: Vec<_> = (0..n).collect();
            labels.shuffle(&mut rng);
            let (h, l, generators) = relabel_symmetry_problem(&h, &l, &generators, &labels);
            assert_symmetry_distance(&h, &l, n, &generators);
            assert_symmetry_distance(&h, &l, rng.random_range(0..=n), &generators);
            assert_symmetry_distance(&h, &l, n, &[]);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn symmetry_random_circulants_shrink(
            (period, blocks, h_bits, l_bits, label_keys) in (1usize..=4, 1usize..=3).prop_flat_map(|(p, b)| {
                (Just(p), Just(b), proptest::collection::vec(any::<bool>(), p * b),
                    proptest::collection::vec(any::<bool>(), p * b),
                    proptest::collection::vec(any::<u64>(), p * b))
            })
        ) {
            let n = period * blocks;
            let h = circulant_matrix(period, n, &[h_bits.into_iter().map(u8::from).collect()]);
            let l = circulant_matrix(period, n, &[l_bits.into_iter().map(u8::from).collect()]);
            let mut labels: Vec<_> = (0..n).collect();
            labels.sort_unstable_by_key(|&site| (label_keys[site], site));
            let (h, l, generators) = relabel_symmetry_problem(
                &h, &l, &[block_cyclic_translation(n, period).unwrap()], &labels
            );
            assert_symmetry_distance(&h, &l, n, &generators);
        }
    }

    #[test]
    fn symmetry_reverse_cycle_uses_minimum_root() {
        let h = ParityCheckMatrix::from_dense(vec![vec![1, 1, 0], vec![0, 1, 1]]).unwrap();
        let l = ParityCheckMatrix::from_dense(vec![vec![1, 1, 1]]).unwrap();
        let generators = [vec![2, 0, 1]];
        assert_eq!(symmetry_orbit_minima(3, &generators), vec![0]);
        let result = assert_symmetry_distance(&h, &l, 3, &generators).unwrap();
        assert_eq!(result.distance, 3);
        assert_eq!(result.mechanism_indices, vec![0, 1, 2]);
    }

    #[test]
    fn symmetry_single_orbit_requires_minimum_root() {
        let h = ParityCheckMatrix::from_dense(vec![vec![1, 1, 0], vec![0, 1, 1]]).unwrap();
        let l = ParityCheckMatrix::from_dense(vec![vec![1, 1, 1]]).unwrap();
        let generators = [block_cyclic_translation(3, 3).unwrap()];
        assert_eq!(assert_symmetry_distance(&h, &l, 2, &generators), None);
        let result = assert_symmetry_distance(&h, &l, 3, &generators).unwrap();
        assert_eq!(result.distance, 3);
        assert_eq!(result.mechanism_indices, vec![0, 1, 2]);
        assert_eq!(
            connected_cluster_mechanism_distance_with_seeds(
                &mechanisms_from_matrices(h.matrix(), l.matrix()),
                1,
                3,
                &[1]
            ),
            None
        );
    }

    #[test]
    fn symmetry_orbits_are_joint_minima_in_ascending_order() {
        let x = vec![2, 3, 0, 1, 6, 7, 4, 5];
        let y = vec![1, 0, 3, 2, 5, 4, 7, 6];
        assert_eq!(
            symmetry_orbit_minima(8, std::slice::from_ref(&x)),
            vec![0, 1, 4, 5]
        );
        assert_eq!(
            symmetry_orbit_minima(8, &[y.clone(), x.clone()]),
            vec![0, 4]
        );
        assert_eq!(symmetry_orbit_minima(8, &[x, y]), vec![0, 4]);
        assert_eq!(symmetry_orbit_minima(4, &[]), vec![0, 1, 2, 3]);
    }

    fn product_translations(blocks: usize, x_size: usize, y_size: usize) -> [Vec<usize>; 2] {
        let n = blocks * x_size * y_size;
        let x = (0..n)
            .map(|j| {
                let block = j / (x_size * y_size);
                let x = (j / y_size + 1) % x_size;
                block * x_size * y_size + x * y_size + j % y_size
            })
            .collect();
        [x, block_cyclic_translation(n, y_size).unwrap()]
    }

    #[test]
    fn symmetry_product_translations_preserve_repetition_code() {
        let generators = product_translations(1, 2, 3);
        let rows = generators
            .iter()
            .flat_map(|generator| {
                generator.iter().enumerate().map(|(column, &image)| {
                    let mut row = vec![0; 6];
                    row[column] ^= 1;
                    row[image] ^= 1;
                    row
                })
            })
            .collect();
        let h = ParityCheckMatrix::from_dense(rows).unwrap();
        let l = ParityCheckMatrix::from_dense(vec![vec![1, 0, 0, 0, 0, 0]]).unwrap();
        assert_eq!(assert_symmetry_distance(&h, &l, 5, &generators), None);
        assert_eq!(
            assert_symmetry_distance(&h, &l, 6, &generators)
                .unwrap()
                .distance,
            6
        );
    }

    #[test]
    fn symmetry_bb_translations_need_combined_logical_span() {
        for (x_size, y_size) in [(6, 6), (12, 6)] {
            let (h, l, _) = bb_code_pair(x_size, y_size);
            let generators = product_translations(2, x_size, y_size);
            let (l_reduced, l_pivots) = l.matrix().row_reduce();
            let l_reduced = packed_matrix_rows(&l_reduced);
            let mut outside_l = false;
            for generator in &generators {
                for row in l.rows() {
                    let mut image = BitSet::with_capacity(h.num_qubits());
                    for (column, &destination) in generator.iter().enumerate() {
                        if row[column] != 0 {
                            image.insert(destination);
                        }
                    }
                    outside_l |= !row_in_span(&mut image, &l_reduced, &l_pivots);
                }
            }
            assert!(
                outside_l,
                "BB translations must exercise H + L rather than L alone"
            );
            assert_symmetry_distance(&h, &l, 6, &generators);
            assert_symmetry_distance(&h, &l, 6, &generators[1..]);
        }
    }

    #[test]
    fn symmetry_invalid_permutations_report_index_and_image() {
        let h = ParityCheckMatrix::zeros(0, 2);
        let l = h.clone();
        let identity = vec![0, 1];
        for (bad, expected) in [
            (
                vec![0],
                CodeSymmetryError::GeneratorLength {
                    generator: 1,
                    expected: 2,
                    actual: 1,
                },
            ),
            (
                vec![0, 2],
                CodeSymmetryError::ImageOutOfRange {
                    generator: 1,
                    image: 2,
                    num_qubits: 2,
                },
            ),
            (
                vec![0, 0],
                CodeSymmetryError::RepeatedImage {
                    generator: 1,
                    image: 0,
                },
            ),
        ] {
            let error =
                connected_cluster_code_distance_with_symmetry(&h, &l, 2, &[identity.clone(), bad])
                    .unwrap_err();
            assert_eq!(error, expected);
            assert!(error.to_string().contains("generator 1"));
            assert!(error.to_string().contains(
                if matches!(error, CodeSymmetryError::GeneratorLength { .. }) {
                    "length 1, expected 2"
                } else if matches!(error, CodeSymmetryError::RepeatedImage { .. }) {
                    "image 0"
                } else {
                    "image 2"
                }
            ));
        }
    }

    #[test]
    fn symmetry_matrix_width_and_period_errors() {
        let error = connected_cluster_code_distance_with_symmetry(
            &ParityCheckMatrix::zeros(0, 2),
            &ParityCheckMatrix::zeros(0, 3),
            0,
            &[vec![]],
        )
        .unwrap_err();
        assert_eq!(
            error,
            CodeSymmetryError::Matrix(DistanceProblemError::MatrixWidthMismatch {
                h_width: 2,
                l_width: 3
            })
        );
        assert!(error.to_string().contains("H has 2, L has 3"));
        for period in [0, 4] {
            let error = block_cyclic_translation(6, period).unwrap_err();
            assert_eq!(
                error,
                CodeSymmetryError::InvalidPeriod {
                    num_qubits: 6,
                    period
                }
            );
            assert!(
                error
                    .to_string()
                    .contains(&format!("period {period} for 6 qubits"))
            );
        }
        assert_eq!(
            block_cyclic_translation(6, 3).unwrap(),
            vec![1, 2, 0, 4, 5, 3]
        );
        assert_eq!(block_cyclic_translation(3, 1).unwrap(), vec![0, 1, 2]);
        assert_eq!(block_cyclic_translation(0, 2).unwrap(), Vec::<usize>::new());
        assert_eq!(
            connected_cluster_code_distance_with_symmetry(
                &ParityCheckMatrix::zeros(0, 0),
                &ParityCheckMatrix::zeros(0, 0),
                2,
                &[vec![]]
            )
            .unwrap(),
            None
        );
    }

    #[test]
    fn symmetry_logical_span_guard_prevents_missing_weight_one() {
        let h = ParityCheckMatrix::zeros(0, 2);
        let l = ParityCheckMatrix::from_dense(vec![vec![0, 1]]).unwrap();
        let mechanisms = mechanisms_from_matrices(h.matrix(), l.matrix());
        assert_eq!(
            connected_cluster_code_distance(&h, &l, 2).unwrap().distance,
            1
        );
        assert_eq!(
            connected_cluster_mechanism_distance_with_seeds(&mechanisms, 1, 2, &[0]),
            None
        );
        let error =
            connected_cluster_code_distance_with_symmetry(&h, &l, 2, &[vec![1, 0]]).unwrap_err();
        assert_eq!(
            error,
            CodeSymmetryError::LogicalTriviality {
                generator: 0,
                row: 0
            }
        );
        assert!(error.to_string().contains("generator 0 maps L row 0"));
    }

    #[test]
    fn symmetry_check_span_guard_prevents_missing_weight_one() {
        let h = ParityCheckMatrix::from_dense(vec![vec![1, 0]]).unwrap();
        let l = ParityCheckMatrix::from_dense(vec![vec![0, 1]]).unwrap();
        let mechanisms = mechanisms_from_matrices(h.matrix(), l.matrix());
        assert_eq!(
            connected_cluster_code_distance(&h, &l, 2).unwrap().distance,
            1
        );
        assert_eq!(
            connected_cluster_mechanism_distance_with_seeds(&mechanisms, 1, 2, &[0]),
            None
        );
        let error =
            connected_cluster_code_distance_with_symmetry(&h, &l, 2, &[vec![1, 0]]).unwrap_err();
        assert_eq!(
            error,
            CodeSymmetryError::CheckSpace {
                generator: 0,
                row: 0
            }
        );
        assert!(error.to_string().contains("generator 0 maps H row 0"));
    }

    #[test]
    fn symmetry_validation_orders_permutations_then_generators_then_rows() {
        let h = ParityCheckMatrix::from_dense(vec![vec![0, 0], vec![1, 0]]).unwrap();
        let l = ParityCheckMatrix::from_dense(vec![vec![0, 0], vec![0, 1]]).unwrap();
        // Generator 0 fails H, but every generator's permutation must be checked first.
        assert!(matches!(
            connected_cluster_code_distance_with_symmetry(&h, &l, 2, &[vec![1, 0], vec![0, 0]]),
            Err(CodeSymmetryError::RepeatedImage {
                generator: 1,
                image: 0
            })
        ));
        let error =
            connected_cluster_code_distance_with_symmetry(&h, &l, 2, &[vec![0, 1], vec![1, 0]])
                .unwrap_err();
        assert_eq!(
            error,
            CodeSymmetryError::CheckSpace {
                generator: 1,
                row: 1
            }
        );
        assert!(error.to_string().contains("generator 1 maps H row 1"));
        let error = connected_cluster_code_distance_with_symmetry(
            &ParityCheckMatrix::zeros(0, 2),
            &l,
            2,
            &[vec![0, 1], vec![1, 0]],
        )
        .unwrap_err();
        assert_eq!(
            error,
            CodeSymmetryError::LogicalTriviality {
                generator: 1,
                row: 1
            }
        );
        assert!(error.to_string().contains("generator 1 maps L row 1"));

        // Generator order takes precedence over whether the violation is in H or L.
        let h = ParityCheckMatrix::from_dense(vec![vec![1, 0, 0]]).unwrap();
        let l = ParityCheckMatrix::from_dense(vec![vec![0, 1, 0]]).unwrap();
        assert_eq!(
            connected_cluster_code_distance_with_symmetry(
                &h,
                &l,
                3,
                &[vec![0, 2, 1], vec![1, 0, 2]]
            )
            .unwrap_err(),
            CodeSymmetryError::LogicalTriviality {
                generator: 0,
                row: 0
            }
        );
    }

    #[test]
    fn symmetry_validation_across_packed_word_boundaries() {
        for n in [65, 129] {
            let rows = F2Matrix::identity(n);
            let empty = F2Matrix::zeros(0, n);
            let generators = [block_cyclic_translation(n, n).unwrap()];
            assert_eq!(validate_code_symmetries(&rows, &empty, &generators), Ok(()));
            let rows = F2Matrix::from_rows((0..n - 1).map(|row| rows.row(row)).collect());
            // Only the last source row maps outside the span, into the partial final word.
            assert_eq!(
                validate_code_symmetries(&rows, &empty, &generators),
                Err(CodeSymmetryError::CheckSpace {
                    generator: 0,
                    row: n - 2
                })
            );
            assert_eq!(
                validate_code_symmetries(&empty, &rows, &generators),
                Err(CodeSymmetryError::LogicalTriviality {
                    generator: 0,
                    row: n - 2
                })
            );
        }
    }

    #[test]
    fn symmetry_row_images_use_forward_column_permutation() {
        // A three-cycle distinguishes the forward image from the inverse convention:
        // row 0 maps inside the span, and row 1 is the first row to leave it.
        let rows = ParityCheckMatrix::from_dense(vec![vec![1, 0, 0], vec![0, 1, 0]]).unwrap();
        let empty = ParityCheckMatrix::zeros(0, 3);
        let generators = [vec![1, 2, 0]];
        assert_eq!(
            connected_cluster_code_distance_with_symmetry(&rows, &empty, 3, &generators)
                .unwrap_err(),
            CodeSymmetryError::CheckSpace {
                generator: 0,
                row: 1
            }
        );
        assert_eq!(
            connected_cluster_code_distance_with_symmetry(&empty, &rows, 3, &generators)
                .unwrap_err(),
            CodeSymmetryError::LogicalTriviality {
                generator: 0,
                row: 1
            }
        );
    }

    #[test]
    fn symmetry_empty_generators_stop_at_first_without_changing_plain_witness() {
        let h = ParityCheckMatrix::from_dense(vec![
            vec![0, 1, 0, 0, 1],
            vec![0, 0, 1, 1, 0],
            vec![1, 0, 0, 1, 1],
        ])
        .unwrap();
        let l = ParityCheckMatrix::from_dense(vec![vec![1; 5]]).unwrap();
        let plain = connected_cluster_code_distance(&h, &l, 3).unwrap();
        let first = assert_symmetry_distance(&h, &l, 3, &[]).unwrap();
        assert_eq!(plain.mechanism_indices, vec![0, 1, 4]);
        assert_eq!(first.mechanism_indices, vec![0, 2, 3]);
    }

    fn steane_spec() -> StabilizerCodeSpec {
        StabilizerCodeSpec::from_stabilizer_code(&StabilizerCode::steane()).unwrap()
    }

    fn yy_code() -> StabilizerCodeSpec {
        // Y0 commutes with Y0Y1. X0Z1 also commutes because it anticommutes once with Y on
        // each qubit, while Y0 and X0Z1 anticommute on qubit 0. Thus these are a valid logical
        // pair. Every single-qubit X or Z anticommutes with Y0Y1, whereas Y0 and Y1 commute and
        // anticommute with X0Z1, so every minimum logical is a single-qubit Y.
        StabilizerCodeSpec::builder(2)
            .check(Ys([0, 1]))
            .logical_z(Y(0))
            .logical_x(X(0) & Z(1))
            .build_verified()
            .unwrap()
    }

    fn incomplete_five_qubit_spec() -> StabilizerCodeSpec {
        StabilizerCodeSpec::new(
            5,
            vec![Xs(1..=4), Zs(1..=4)],
            vec![Zs([1, 2])],
            vec![Xs([2, 3])],
        )
        .unwrap()
    }

    fn incomplete_basis_error() -> DistanceProblemError {
        DistanceProblemError::StabilizerSpec(StabilizerCodeSpecError::IncompleteLogicalBasis {
            supplied_logical_pairs: 1,
            num_logical_qubits: 3,
        })
    }

    fn certified(outcome: StabilizerDistanceSearchOutcome) -> DistanceResult {
        match outcome {
            StabilizerDistanceSearchOutcome::Certified(result) => result,
            StabilizerDistanceSearchOutcome::BudgetExhausted { max_weight } => {
                panic!("expected certified distance, exhausted weight {max_weight}")
            }
        }
    }

    #[test]
    fn mismatched_logical_lists_are_rejected_not_searched_one_sided() {
        // A logical Z added through the mutator without its X partner: the pair checks
        // iterate over the shorter list, so nothing pairs, completeness counts only the
        // Z side, and an unchecked search would certify distance 3 via the X coset while
        // the weight-1 logical Z0 stays invisible to the Z-only searches.
        let mut spec =
            StabilizerCodeSpec::from_stabilizers(3, vec![Zs([0, 1]), Zs([1, 2])]).unwrap();
        spec.add_logical_z(Zs([0])).unwrap();
        assert_eq!(
            stabilizer_code_distance(&spec, 3).unwrap_err(),
            DistanceProblemError::StabilizerSpec(StabilizerCodeSpecError::MismatchedLogicalLists {
                num_logical_zs: 1,
                num_logical_xs: 0,
            })
        );
    }

    #[test]
    fn logical_anticommuting_with_a_stabilizer_is_rejected_not_certified() {
        // Frozen qubit 0 tensor the Steane code (true distance 3). The supplied count is
        // complete (k = 1), but the logical X anticommutes with the frozen-qubit stabilizer
        // Z0, so an unchecked search certifies the stabilizer Z0 as a weight-1 "logical".
        let spec = StabilizerCodeSpec::new(
            8,
            vec![
                Zs([0]),
                Xs([1, 3, 5, 7]),
                Xs([2, 3, 6, 7]),
                Xs([4, 5, 6, 7]),
                Zs([1, 3, 5, 7]),
                Zs([2, 3, 6, 7]),
                Zs([4, 5, 6, 7]),
            ],
            vec![Zs(1..=7)],
            vec![Xs([0])],
        )
        .unwrap();
        assert_eq!(
            stabilizer_code_distance(&spec, 3).unwrap_err(),
            DistanceProblemError::StabilizerSpec(
                StabilizerCodeSpecError::LogicalAnticommutesWithStabilizer {
                    logical: "X0".to_string(),
                    stabilizer: 0,
                }
            )
        );
    }

    #[test]
    fn duplicate_logical_pairs_are_rejected_not_overstated() {
        // Bare qubit 0 direct-summed with the five-qubit code on qubits 1-5 (true distance
        // 1 via the bare qubit). Supplying the five-qubit logical pair twice satisfies the
        // count (k = 2) while hiding the bare logical qubit; an unchecked search reports 3.
        // X of pair 0 anticommutes with Z of pair 1 (the same coset), violating delta_ij.
        let five_qubit_stabilizers = vec![
            Xs([1, 4]) * Zs([2, 3]),
            Xs([2, 5]) * Zs([3, 4]),
            Xs([1, 3]) * Zs([4, 5]),
            Xs([2, 4]) * Zs([1, 5]),
        ];
        let spec = StabilizerCodeSpec::new(
            6,
            five_qubit_stabilizers,
            vec![Zs(1..=5), Zs(1..=5)],
            vec![Xs(1..=5), Xs(1..=5)],
        )
        .unwrap();
        assert_eq!(
            stabilizer_code_distance(&spec, 3).unwrap_err(),
            DistanceProblemError::StabilizerSpec(StabilizerCodeSpecError::CrossLogicalAnticommute(
                0, 1
            ))
        );
    }

    #[test]
    fn anticommuting_stabilizers_are_rejected_not_certified() {
        // X0 and Z0 anticommute: there is no common code space, yet independence and the
        // logical count both pass. An unchecked search certifies distance 1 for a spec
        // that describes nothing.
        let spec = StabilizerCodeSpec::new(3, vec![Xs([0]), Zs([0])], vec![Zs([1])], vec![Xs([1])])
            .unwrap();
        assert_eq!(
            stabilizer_code_distance(&spec, 1).unwrap_err(),
            DistanceProblemError::StabilizerSpec(StabilizerCodeSpecError::StabilizersAnticommute(
                0, 1
            ))
        );
    }

    #[test]
    fn maximum_budget_is_clamped_and_always_certifies_a_valid_spec() {
        // A budget beyond the qubit count is semantically exhaustive, and a verified
        // complete spec always has a logical of weight <= n, so the search certifies
        // instead of reporting a budget exhaustion whose lower bound would overflow.
        let outcome = stabilizer_code_distance(&steane_spec(), usize::MAX).unwrap();
        assert_eq!(certified(outcome).distance, 3);
    }

    #[test]
    fn incomplete_logical_basis_is_rejected_by_all_spec_distance_entry_points() {
        let spec = incomplete_five_qubit_spec();

        assert_eq!(
            stabilizer_code_distance(&spec, 5).unwrap_err(),
            incomplete_basis_error()
        );
        assert_eq!(
            DistanceProblem::from_stabilizer_spec(&spec).unwrap_err(),
            incomplete_basis_error()
        );
        assert_eq!(
            DistanceProblem::from_css_code_x_distance(&spec).unwrap_err(),
            incomplete_basis_error()
        );
        assert_eq!(
            DistanceProblem::from_css_code_z_distance(&spec).unwrap_err(),
            incomplete_basis_error()
        );
        assert_eq!(x_distance(&spec, 5).unwrap_err(), incomplete_basis_error());
        assert_eq!(z_distance(&spec, 5).unwrap_err(), incomplete_basis_error());
        assert_eq!(
            bounded_enumeration_x_distance(&spec, 5).unwrap_err(),
            incomplete_basis_error()
        );
        assert_eq!(
            bounded_enumeration_z_distance(&spec, 5).unwrap_err(),
            incomplete_basis_error()
        );
        assert_eq!(
            bounded_enumeration_stabilizer_distance(&spec, 5).unwrap_err(),
            incomplete_basis_error()
        );
    }

    #[test]
    fn stabilizer_distance_distinguishes_budget_exhaustion_and_no_logical_qubits() {
        let five_qubit =
            StabilizerCodeSpec::from_stabilizer_code(&StabilizerCode::five_qubit()).unwrap();
        assert_eq!(
            stabilizer_code_distance(&five_qubit, 2).unwrap(),
            StabilizerDistanceSearchOutcome::BudgetExhausted { max_weight: 2 }
        );

        let stabilizer_state = StabilizerCodeSpec::builder(1).check(Z(0)).build().unwrap();
        assert_eq!(
            stabilizer_code_distance(&stabilizer_state, 1).unwrap_err(),
            DistanceProblemError::StabilizerSpec(StabilizerCodeSpecError::NoLogicalQubits)
        );
    }

    #[test]
    fn four_two_two_z_distance_matches_enumeration() {
        let spec =
            StabilizerCodeSpec::from_stabilizer_code(&StabilizerCode::four_two_two()).unwrap();
        // Distance 2 returns before the weight-3 parity skip; the skip is tested in fault_distance.
        assert_eq!(z_distance(&spec, 1).unwrap(), None);
        let result = z_distance(&spec, 4).unwrap().unwrap();
        assert_eq!(result.distance, 2);
        let enumerated = bounded_enumeration_z_distance(&spec, 4).unwrap().unwrap();
        assert_eq!((enumerated.lower_bound(), enumerated.upper_bound()), (2, 2));
    }

    #[test]
    fn steane_css_distances_agree_with_sat_and_weight_search() {
        let mut spec = steane_spec();
        let searched = spec.calculate_distance().unwrap().unwrap();
        assert_eq!(searched.distance, 3);
        assert_eq!(spec.distance(), Some(3));

        let cases = [
            (
                x_distance(&spec, 3).unwrap(),
                DistanceProblem::from_css_code_x_distance(&spec).unwrap(),
            ),
            (
                z_distance(&spec, 3).unwrap(),
                DistanceProblem::from_css_code_z_distance(&spec).unwrap(),
            ),
        ];
        for (connected, problem) in cases {
            let connected = connected.unwrap();
            let certified = certified_distance(&problem, 3).unwrap().unwrap();
            assert_eq!(connected.distance, 3);
            assert_eq!(certified.distance, connected.distance);
        }
    }

    #[test]
    fn css_conveniences_reject_non_css_codes() {
        let spec = StabilizerCodeSpec::from_stabilizer_code(&StabilizerCode::five_qubit()).unwrap();
        assert!(matches!(
            x_distance(&spec, 3),
            Err(DistanceProblemError::NonCssOperator { .. })
        ));
        assert!(matches!(
            z_distance(&spec, 3),
            Err(DistanceProblemError::NonCssOperator { .. })
        ));
    }

    #[test]
    fn five_qubit_distance_agrees_with_sat_and_weight_search() {
        let mut spec =
            StabilizerCodeSpec::from_stabilizer_code(&StabilizerCode::five_qubit()).unwrap();
        let searched = spec.calculate_distance().unwrap().unwrap();
        let connected = certified(stabilizer_code_distance(&spec, 3).unwrap());
        let problem = DistanceProblem::from_stabilizer_spec(&spec).unwrap();
        let certified = certified_distance(&problem, 3).unwrap().unwrap();

        assert_eq!(searched.distance, 3);
        assert_eq!(spec.distance(), Some(3));
        assert_eq!(connected.distance, searched.distance);
        assert_eq!(certified.distance, connected.distance);
        assert_eq!(connected.min_weight_operator.weight(), 3);
        assert!(spec.commutes_with_all_stabilizers(&connected.min_weight_operator));
        assert!(spec.anticommutes_with_logical(&connected.min_weight_operator));
        assert!(spec.is_logical_error(&connected.min_weight_operator));
    }

    #[test]
    fn yy_code_requires_a_y_mechanism_at_distance_one() {
        let spec = yy_code();
        let connected = certified(stabilizer_code_distance(&spec, 1).unwrap());

        assert_eq!(connected.distance, 1);
        assert!(
            connected.min_weight_operator == Y(0) || connected.min_weight_operator == Y(1),
            "minimum witness must be Y on one qubit: {:?}",
            connected.min_weight_operator
        );
        assert!(spec.is_logical_error(&connected.min_weight_operator));
    }

    #[test]
    fn y_mechanism_effects_are_exact_for_each_qubit() {
        let mechanisms = mechanisms_from_stabilizer_code(&yy_code()).unwrap();
        assert_eq!(mechanisms.len(), 6);

        let y0 = &mechanisms[1];
        assert!(y0.detectors.is_empty());
        assert_eq!(y0.dem_outputs.as_slice(), &[1]);

        let y1 = &mechanisms[4];
        assert!(y1.detectors.is_empty());
        assert_eq!(y1.dem_outputs.as_slice(), &[1]);
    }

    #[test]
    fn matrix_search_is_deterministic_bounded_and_peels_unique_detectors() {
        let h = ParityCheckMatrix::from_dense(vec![vec![1, 0, 0], vec![0, 1, 1]]).unwrap();
        let l = ParityCheckMatrix::from_dense(vec![vec![1, 1, 0]]).unwrap();

        assert_eq!(connected_cluster_code_distance(&h, &l, 1), None);
        let first = connected_cluster_code_distance(&h, &l, 2).unwrap();
        let second = connected_cluster_code_distance(&h, &l, 2).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.distance, 2);
        assert_eq!(first.mechanism_indices, vec![1, 2]);
        assert!(!first.mechanism_indices.contains(&0));
    }

    fn bb_code_pair(l: usize, m: usize) -> (ParityCheckMatrix, ParityCheckMatrix, usize) {
        let code = crate::BivariateBicycleCode::new(
            l,
            m,
            &[(3, 0), (0, 1), (0, 2)],
            &[(0, 3), (1, 0), (2, 0)],
        )
        .unwrap();
        (
            code.hx().clone(),
            code.logical_x().clone(),
            code.num_logical_qubits(),
        )
    }

    #[test]
    fn bb_72_distance_agrees_with_sat() {
        let (h, logicals, num_logical_qubits) = bb_code_pair(6, 6);
        assert_eq!(h.num_qubits(), 72);
        assert_eq!(num_logical_qubits, 12);

        let connected = connected_cluster_code_distance(&h, &logicals, 6).unwrap();
        let problem = DistanceProblem::from_css_checks(&h, &logicals).unwrap();
        let certified = certified_distance(&problem, 6).unwrap().unwrap();
        assert_eq!(connected.distance, 6);
        assert_eq!(certified.distance, connected.distance);
    }

    fn run_bb_timing_probe(l: usize, m: usize, expected_distance: usize, label: &str) {
        let (h, logicals, num_logical_qubits) = bb_code_pair(l, m);
        assert_eq!(num_logical_qubits, 12);
        let total_started = Instant::now();
        for weight in 1..=expected_distance {
            let started = Instant::now();
            let result = matrix_distance_at_weight(h.matrix(), logicals.matrix(), weight);
            println!("{label} CC weight {weight}: {:?}", started.elapsed());
            if weight < expected_distance {
                assert_eq!(result, None);
            } else {
                assert_eq!(result.unwrap().distance, expected_distance);
            }
        }
        println!("{label} CC total: {:?}", total_started.elapsed());
    }

    #[test]
    #[ignore = "timing probe for connected-cluster code distance"]
    fn connected_cluster_bb_72_12_6_timing_probe() {
        run_bb_timing_probe(6, 6, 6, "BB [[72,12,6]]");
    }

    #[test]
    #[ignore = "timing probe for connected-cluster code distance"]
    fn connected_cluster_gross_144_12_12_timing_probe() {
        run_bb_timing_probe(12, 6, 12, "gross [[144,12,12]]");
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::symmetry_orbit_minima;

    /// Every 0..=4-qubit problem with 0..=2 permutation generators. The independent
    /// oracle closes the generator relation by Floyd-Warshall, without union-find.
    fn check_orbits(num_qubits: usize, num_generators: usize) {
        // Allocate both full vectors before truncating; symbolic allocation histories are
        // far more expensive for CBMC than symbolic values in fixed allocations.
        let images: [[u8; 4]; 2] = kani::any();
        let mut generators = Vec::with_capacity(2);
        let mut reachable = [[false; 4]; 4];
        for site in 0..4 {
            reachable[site][site] = true;
        }
        for g in 0..2 {
            let mut generator = Vec::with_capacity(4);
            for site in 0..4 {
                let image = usize::from(images[g][site]);
                if site < num_qubits {
                    kani::assume(image < num_qubits);
                    for earlier in 0..site {
                        kani::assume(images[g][earlier] != images[g][site]);
                    }
                    if g < num_generators {
                        reachable[site][image] = true;
                        reachable[image][site] = true;
                    }
                }
                generator.push(image);
            }
            generator.truncate(num_qubits);
            generators.push(generator);
        }
        generators.truncate(num_generators);
        for via in 0..num_qubits {
            for from in 0..num_qubits {
                for to in 0..num_qubits {
                    reachable[from][to] |= reachable[from][via] && reachable[via][to];
                }
            }
        }
        let mut expected = Vec::with_capacity(4);
        for site in 0..4 {
            if site >= num_qubits {
                continue;
            }
            if !(0..site).any(|other| reachable[site][other]) {
                expected.push(site);
            }
        }
        let actual = symmetry_orbit_minima(num_qubits, &generators);
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_eq!(actual, expected);
        }
    }

    // Fixed sizes avoid symbolic allocation sizes in union-find's parent vector.
    macro_rules! orbit_proof {
        ($name:ident, $qubits:expr, $generators:expr) => {
            #[kani::proof]
            #[kani::unwind(5)]
            fn $name() {
                check_orbits($qubits, $generators);
            }
        };
    }
    orbit_proof!(orbit_minima_match_closure_0_0, 0, 0);
    orbit_proof!(orbit_minima_match_closure_0_1, 0, 1);
    orbit_proof!(orbit_minima_match_closure_0_2, 0, 2);
    orbit_proof!(orbit_minima_match_closure_1_0, 1, 0);
    orbit_proof!(orbit_minima_match_closure_1_1, 1, 1);
    orbit_proof!(orbit_minima_match_closure_1_2, 1, 2);
    orbit_proof!(orbit_minima_match_closure_2_0, 2, 0);
    orbit_proof!(orbit_minima_match_closure_2_1, 2, 1);
    orbit_proof!(orbit_minima_match_closure_2_2, 2, 2);
    orbit_proof!(orbit_minima_match_closure_3_0, 3, 0);
    orbit_proof!(orbit_minima_match_closure_3_1, 3, 1);
    orbit_proof!(orbit_minima_match_closure_3_2, 3, 2);
    orbit_proof!(orbit_minima_match_closure_4_0, 4, 0);
    orbit_proof!(orbit_minima_match_closure_4_1, 4, 1);
    orbit_proof!(orbit_minima_match_closure_4_2, 4, 2);
}
