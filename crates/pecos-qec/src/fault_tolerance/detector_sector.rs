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

//! Checked detector-sector reduction for unit-weight DEM fault distance.

use super::dem_builder::{DetectorErrorModel, FaultMechanism};
use super::fault_distance::{FaultDistanceResult, mechanisms_from_dem};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// A rejected detector selection or lifted witness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetectorSectorReductionError {
    /// The detector is neither declared nor present in a raw mechanism.
    UnknownDetector {
        /// Unknown detector id.
        id: u32,
    },
    /// No detector metadata carries the requested label.
    NoDetectorsInSector {
        /// Requested label.
        sector: String,
        /// Distinct available labels, sorted.
        available: Vec<String>,
    },
    /// A nonzero projection has no identical full mechanism supported on the kept set.
    NotClosed {
        /// Lowest failing full mechanism index.
        mechanism_index: usize,
        /// Full parity-normalised detector targets.
        detectors: Vec<u32>,
        /// Full parity-normalised observable targets.
        observables: Vec<u32>,
        /// Retained detector targets.
        projected_detectors: Vec<u32>,
        /// Total number of failing full mechanisms.
        failing_mechanisms: usize,
    },
    /// No individual candidate passes the exact closure check.
    NoExactSector {
        /// Number of candidate sectors tried.
        candidates: usize,
        /// Size and closure failure of the largest candidate (earliest on ties).
        largest: Option<(usize, Box<DetectorSectorReductionError>)>,
    },
    /// The supplied result is not a logical witness on the reduced model.
    NotAWitness {
        /// Failed validation check.
        reason: String,
    },
}

impl fmt::Display for DetectorSectorReductionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownDetector { id } => write!(
                f,
                "unknown detector {id}; choose an id declared in this DEM or present in its raw mechanisms"
            ),
            Self::NoDetectorsInSector { sector, available } => write!(
                f,
                "no detectors in fault sector {sector:?}; available labels: {available:?}. Labels come from detector metadata (circuit-built DEMs carry them; DEM text does not). Matching is exact and case-sensitive; choose an available label or use with_detectors"
            ),
            Self::NotClosed {
                mechanism_index,
                detectors,
                observables,
                projected_detectors,
                failing_mechanisms,
            } => write!(
                f,
                "detector set is not an exact reduction: mechanism {mechanism_index} with detectors {detectors:?} and observables {observables:?} projects to detectors {projected_detectors:?} without a full representative ({failing_mechanisms} failing mechanisms); a different detector set (for example the other sector) may work"
            ),
            Self::NoExactSector {
                candidates,
                largest,
            } => {
                write!(
                    f,
                    "no exact detector sector among {candidates} candidate sectors"
                )?;
                if let Some((size, error)) = largest {
                    write!(f, "; largest candidate ({size} distinct detectors)")?;
                    if let Self::NotClosed {
                        mechanism_index,
                        detectors,
                        observables,
                        projected_detectors,
                        failing_mechanisms,
                    } = error.as_ref()
                    {
                        write!(
                            f,
                            ": mechanism {mechanism_index} with detectors {detectors:?} and observables {observables:?} projects to detectors {projected_detectors:?} without a full representative ({failing_mechanisms} failing mechanisms)"
                        )?;
                    }
                }
                write!(
                    f,
                    "; each sector is tried on its own (unions are not tried). Mixed-sector observables or a non-CSS circuit have no exact sector; use with_detectors (keep_detectors in Python) or use the full model"
                )
            }
            Self::NotAWitness { reason } => write!(
                f,
                "not a witness on the reduced DEM: {reason}; the result probably came from a different DEM (for example the full DEM, or a code-distance search); run a fault-distance search on reduced_dem()"
            ),
        }
    }
}

impl std::error::Error for DetectorSectorReductionError {}

/// An exhaustively checked projection preserving unit-weight fault distance at every cap.
///
/// The reduced DEM is for distance only: its probabilities are not a physical noise model.
/// Tracked-Pauli effects are not part of distance and are not carried.
#[derive(Debug, Clone)]
pub struct DetectorSectorReduction {
    reduced: DetectorErrorModel,
    kept: Vec<u32>,
    representatives: Vec<usize>,
}

impl DetectorSectorReduction {
    /// Keep exactly these detector ids (set semantics: order and duplicates do not matter).
    ///
    /// # Errors
    /// Returns `UnknownDetector` for an unknown id, or `NotClosed` if closure fails.
    pub fn with_detectors(
        dem: &DetectorErrorModel,
        keep: &[u32],
    ) -> Result<Self, DetectorSectorReductionError> {
        let kept: BTreeSet<_> = keep.iter().copied().collect();
        let known = Self::known_detectors(dem);
        if let Some(&id) = kept.difference(&known).next() {
            return Err(DetectorSectorReductionError::UnknownDetector { id });
        }
        Self::reduce(dem, &kept)
    }

    fn known_detectors(dem: &DetectorErrorModel) -> BTreeSet<u32> {
        let raw = dem.to_mechanisms().0;
        dem.detectors
            .iter()
            .map(|d| d.id)
            .chain(
                raw.iter()
                    .flat_map(|(_, detectors, _)| detectors.iter().copied()),
            )
            .collect()
    }

    /// Keep the smallest individually exact candidate, breaking ties by input order.
    ///
    /// # Errors
    /// Validates all ids first, returning `UnknownDetector` for caller errors.
    /// Returns `NoExactSector` if no individual candidate passes closure.
    pub fn with_smallest_exact_sector(
        dem: &DetectorErrorModel,
        candidates: &[Vec<u32>],
    ) -> Result<Self, DetectorSectorReductionError> {
        let known = Self::known_detectors(dem);
        let mut ordered = Vec::with_capacity(candidates.len());
        for (position, candidate) in candidates.iter().enumerate() {
            let kept: BTreeSet<_> = candidate.iter().copied().collect();
            if let Some(&id) = kept.difference(&known).next() {
                return Err(DetectorSectorReductionError::UnknownDetector { id });
            }
            ordered.push((position, kept));
        }
        ordered.sort_by_key(|(position, kept)| (kept.len(), *position));
        let mut largest = None;
        for (_, kept) in ordered {
            match Self::reduce(dem, &kept) {
                Ok(reduction) => return Ok(reduction),
                Err(error) => {
                    if largest.as_ref().is_none_or(|(size, _)| kept.len() > *size) {
                        largest = Some((kept.len(), Box::new(error)));
                    }
                }
            }
        }
        Err(DetectorSectorReductionError::NoExactSector {
            candidates: candidates.len(),
            largest,
        })
    }

    /// Keep every detector whose `fault_sector` equals `sector` exactly (case-sensitive).
    ///
    /// # Errors
    /// Returns `NoDetectorsInSector` if the label is absent, or `NotClosed` if closure fails.
    pub fn with_fault_sector(
        dem: &DetectorErrorModel,
        sector: &str,
    ) -> Result<Self, DetectorSectorReductionError> {
        let kept: BTreeSet<_> = dem
            .detectors
            .iter()
            .filter(|d| d.fault_sector.as_deref() == Some(sector))
            .map(|d| d.id)
            .collect();
        if kept.is_empty() {
            return Err(DetectorSectorReductionError::NoDetectorsInSector {
                sector: sector.to_owned(),
                available: dem
                    .detectors
                    .iter()
                    .filter_map(|d| d.fault_sector.clone())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect(),
            });
        }
        Self::reduce(dem, &kept)
    }

    fn reduce(
        dem: &DetectorErrorModel,
        kept: &BTreeSet<u32>,
    ) -> Result<Self, DetectorSectorReductionError> {
        let full = mechanisms_from_dem(dem);
        let mut supported = BTreeMap::new();
        for (i, s) in full.iter().enumerate() {
            if !is_zero(s) && s.detectors.iter().all(|d| kept.contains(d)) {
                supported.entry(s.clone()).or_insert(i);
            }
        }
        let mut projections = BTreeMap::new();
        let mut first_failure = None;
        let mut failing_mechanisms = 0;
        for (i, s) in full.iter().enumerate() {
            let projected = FaultMechanism::from_unsorted(
                s.detectors.iter().copied().filter(|d| kept.contains(d)),
                s.dem_outputs.iter().copied(),
            );
            if is_zero(&projected) {
                continue;
            }
            if let Some(&rep) = supported.get(&projected) {
                projections.insert(projected, rep);
            } else {
                failing_mechanisms += 1;
                first_failure.get_or_insert((i, s, projected));
            }
        }
        if let Some((mechanism_index, s, projected)) = first_failure {
            return Err(DetectorSectorReductionError::NotClosed {
                mechanism_index,
                detectors: s.detectors.to_vec(),
                observables: s.dem_outputs.to_vec(),
                projected_detectors: projected.detectors.to_vec(),
                failing_mechanisms,
            });
        }
        let mut reduced = DetectorErrorModel::new();
        reduced.detectors = dem
            .detectors
            .iter()
            .filter(|d| kept.contains(&d.id))
            .cloned()
            .collect();
        reduced.observables.clone_from(&dem.observables);
        let raw = dem.to_mechanisms().0;
        for (s, &rep) in &projections {
            reduced.add_direct_contribution(s.clone(), raw[rep].0);
        }
        let mechanisms = mechanisms_from_dem(&reduced);
        assert_eq!(
            mechanisms.len(),
            projections.len(),
            "reduced mechanism count equals distinct nonzero projection count invariant"
        );
        let representatives = mechanisms
            .iter()
            .map(|s| {
                *projections
                    .get(s)
                    .expect("every reduced mechanism is a checked projection invariant")
            })
            .collect();
        Ok(Self {
            reduced,
            kept: kept.iter().copied().collect(),
            representatives,
        })
    }

    /// The distance-only reduced DEM; its probabilities are not a physical noise model.
    #[must_use]
    pub fn reduced_dem(&self) -> &DetectorErrorModel {
        &self.reduced
    }

    /// Kept detector ids, sorted ascending, deduplicated.
    #[must_use]
    pub fn kept_detectors(&self) -> &[u32] {
        &self.kept
    }

    /// Lift a reduced witness to indices of the full DEM as it was when this reduction was built.
    ///
    /// Accepts results from graphlike, exhaustive, connected-cluster searches and per-observable
    /// entries run on `reduced_dem()`. The lift has the same weight and exactly the same observable
    /// flips. A minimum reduced witness (overall or for one observable) lifts to a minimum full
    /// witness, but need not be the lexicographically smallest witness a full search would return.
    ///
    /// # Errors
    /// Returns `NotAWitness` for unordered, duplicate, out-of-range or inconsistent indices,
    /// a nonzero detector syndrome, or no observable flips.
    pub fn lift(
        &self,
        result: &FaultDistanceResult,
    ) -> Result<FaultDistanceResult, DetectorSectorReductionError> {
        let invalid = |reason| DetectorSectorReductionError::NotAWitness { reason };
        if result.mechanism_indices.windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid(format!(
                "indices {:?} must be strictly increasing (no duplicates)",
                result.mechanism_indices
            )));
        }
        if let Some(index) = result
            .mechanism_indices
            .iter()
            .find(|&&i| i >= self.representatives.len())
        {
            return Err(invalid(format!(
                "index {index} is outside reduced mechanism count {}",
                self.representatives.len()
            )));
        }
        if result.distance != result.mechanism_indices.len() {
            return Err(invalid(format!(
                "distance {} differs from index count {}",
                result.distance,
                result.mechanism_indices.len()
            )));
        }
        let mechanisms = mechanisms_from_dem(&self.reduced);
        let effect = FaultMechanism::from_unsorted_parity(
            result
                .mechanism_indices
                .iter()
                .flat_map(|&i| mechanisms[i].detectors.iter().copied()),
            result
                .mechanism_indices
                .iter()
                .flat_map(|&i| mechanisms[i].dem_outputs.iter().copied()),
        );
        if !effect.detectors.is_empty() {
            return Err(invalid(format!(
                "nonzero detector syndrome {:?}",
                effect.detectors
            )));
        }
        if effect.dem_outputs.is_empty() {
            return Err(invalid("no observable flipped".to_owned()));
        }
        let mut mechanism_indices: Vec<_> = result
            .mechanism_indices
            .iter()
            .map(|&i| self.representatives[i])
            .collect();
        mechanism_indices.sort_unstable();
        Ok(FaultDistanceResult {
            distance: result.distance,
            mechanism_indices,
        })
    }
}

fn is_zero(s: &FaultMechanism) -> bool {
    s.detectors.is_empty() && s.dem_outputs.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DemBuilder, DemOutput, DetectorDef, FaultDistanceError, HypergraphProductCode, MemoryBasis,
        ParityCheckMatrix, coloration_memory_circuit, connected_cluster_fault_distance,
        graphlike_fault_distance, per_observable_fault_distances,
    };

    fn dem(effects: &[(&[u32], &[u32])]) -> DetectorErrorModel {
        let mut dem = DetectorErrorModel::new();
        dem.add_observable(DemOutput::new(0));
        for &(d, o) in effects {
            dem.add_direct_contribution(
                FaultMechanism::from_unsorted(d.iter().copied(), o.iter().copied()),
                0.01,
            );
        }
        dem
    }

    fn example_a() -> DetectorErrorModel {
        dem(&[
            (&[0, 9], &[]),
            (&[1, 5], &[]),
            (&[5], &[]),
            (&[5], &[0]),
            (&[9], &[]),
        ])
    }

    fn index(dem: &DetectorErrorModel, d: &[u32], o: &[u32]) -> usize {
        mechanisms_from_dem(dem)
            .iter()
            .position(|s| s.detectors.as_slice() == d && s.dem_outputs.as_slice() == o)
            .unwrap()
    }

    fn witness_effect(dem: &DetectorErrorModel, result: &FaultDistanceResult) -> FaultMechanism {
        let full = mechanisms_from_dem(dem);
        FaultMechanism::from_unsorted_parity(
            result
                .mechanism_indices
                .iter()
                .flat_map(|&i| full[i].detectors.iter().copied()),
            result
                .mechanism_indices
                .iter()
                .flat_map(|&i| full[i].dem_outputs.iter().copied()),
        )
    }

    fn assert_logical(dem: &DetectorErrorModel, result: &FaultDistanceResult) {
        let effect = witness_effect(dem, result);
        assert!(effect.detectors.is_empty());
        assert!(!effect.dem_outputs.is_empty());
        assert_eq!(result.distance, result.mechanism_indices.len());
    }

    #[test]
    fn a_lift_and_order_and_set_semantics() {
        let full = example_a();
        let r = DetectorSectorReduction::with_detectors(&full, &[9, 5, 9]).unwrap();
        assert_eq!(r.kept_detectors(), &[5, 9]);
        assert_eq!(r.reduced_dem().num_observables(), full.num_observables());
        assert_eq!(
            connected_cluster_fault_distance(&full, 3).unwrap().distance,
            2
        );
        let witness = connected_cluster_fault_distance(r.reduced_dem(), 3).unwrap();
        assert_eq!(
            witness,
            FaultDistanceResult {
                distance: 2,
                mechanism_indices: vec![0, 1]
            }
        );
        let lifted = r.lift(&witness).unwrap();
        let mut expected = vec![index(&full, &[5], &[]), index(&full, &[5], &[0])];
        expected.sort_unstable();
        assert_eq!(lifted.mechanism_indices, expected);
        assert_logical(&full, &lifted);
    }

    #[test]
    fn b_observable_sensitive_refusal() {
        let full = dem(&[(&[0, 1], &[0]), (&[0], &[]), (&[1], &[])]);
        assert_eq!(
            DetectorSectorReduction::with_detectors(&full, &[0]).unwrap_err(),
            DetectorSectorReductionError::NotClosed {
                mechanism_index: index(&full, &[0, 1], &[0]),
                detectors: vec![0, 1],
                observables: vec![0],
                projected_detectors: vec![0],
                failing_mechanisms: 1
            }
        );
    }

    #[test]
    fn b2_exhaustive_failure_count() {
        let full = dem(&[(&[0, 1], &[0]), (&[0], &[]), (&[1], &[]), (&[0, 2], &[0])]);
        let error = DetectorSectorReduction::with_detectors(&full, &[0]).unwrap_err();
        let DetectorSectorReductionError::NotClosed {
            mechanism_index,
            failing_mechanisms,
            ..
        } = error
        else {
            panic!("{error:?}")
        };
        assert_eq!(failing_mechanisms, 2);
        assert_eq!(
            mechanism_index,
            index(&full, &[0, 1], &[0]).min(index(&full, &[0, 2], &[0]))
        );
    }

    #[test]
    fn c_observable_only_projection() {
        let full = dem(&[(&[1], &[0]), (&[1], &[])]);
        assert!(
            matches!(DetectorSectorReduction::with_detectors(&full, &[]), Err(DetectorSectorReductionError::NotClosed { projected_detectors, .. }) if projected_detectors.is_empty())
        );
        let full = dem(&[(&[1], &[0]), (&[1], &[]), (&[], &[0])]);
        let r = DetectorSectorReduction::with_detectors(&full, &[]).unwrap();
        assert_eq!(
            mechanisms_from_dem(r.reduced_dem()),
            vec![FaultMechanism::from_unsorted([], [0])]
        );
        assert_eq!(r.reduced_dem().num_observables(), full.num_observables());
        for model in [&full, r.reduced_dem()] {
            assert_eq!(
                connected_cluster_fault_distance(model, 2).unwrap().distance,
                1
            );
        }
    }

    #[test]
    fn d_repeated_targets_and_lowest_representative() {
        let full = dem(&[(&[3, 3], &[0]), (&[3], &[])]);
        let r = DetectorSectorReduction::with_detectors(&full, &[3]).unwrap();
        for model in [&full, r.reduced_dem()] {
            assert_eq!(
                connected_cluster_fault_distance(model, 2).unwrap().distance,
                1
            );
        }
        let witness = connected_cluster_fault_distance(r.reduced_dem(), 2).unwrap();
        let raw_index = full
            .to_mechanisms()
            .0
            .iter()
            .position(|(_, d, o)| d == &[3, 3] && o == &[0])
            .unwrap();
        assert_eq!(r.lift(&witness).unwrap().mechanism_indices, vec![raw_index]);
        let full = dem(&[(&[3], &[]), (&[3, 3, 3], &[]), (&[3], &[0])]);
        let raw = full.to_mechanisms().0;
        assert_eq!(
            raw.iter()
                .map(|(_, d, o)| (d.clone(), o.clone()))
                .collect::<Vec<_>>(),
            vec![
                (vec![3], vec![]),
                (vec![3], vec![0]),
                (vec![3, 3, 3], vec![])
            ]
        );
        let r = DetectorSectorReduction::with_detectors(&full, &[3]).unwrap();
        assert_eq!(mechanisms_from_dem(r.reduced_dem()).len(), 2);
        assert_eq!(
            r.lift(&connected_cluster_fault_distance(r.reduced_dem(), 2).unwrap())
                .unwrap()
                .mechanism_indices,
            vec![0, 1]
        );
    }

    #[test]
    fn d2_lift_output_is_sorted() {
        let full = dem(&[(&[5, 6, 6], &[]), (&[5], &[0])]);
        assert_eq!(
            full.to_mechanisms().0,
            vec![(0.01, vec![5], vec![0]), (0.01, vec![5, 6, 6], vec![])]
        );
        let r = DetectorSectorReduction::with_detectors(&full, &[5]).unwrap();
        assert_eq!(
            r.reduced_dem().to_mechanisms().0,
            vec![(0.01, vec![5], vec![]), (0.01, vec![5], vec![0])]
        );
        assert_eq!(r.representatives, vec![1, 0]);
        assert_eq!(
            r.lift(&FaultDistanceResult {
                distance: 2,
                mechanism_indices: vec![0, 1]
            })
            .unwrap()
            .mechanism_indices,
            vec![0, 1]
        );
    }

    #[test]
    fn e_unknown_detector_membership() {
        let mut full = dem(&[]);
        full.detectors = vec![DetectorDef::new(0), DetectorDef::new(2)];
        for (keep, id) in [(vec![1], 1), (vec![10], 10), (vec![10, 1], 1)] {
            assert_eq!(
                DetectorSectorReduction::with_detectors(&full, &keep).unwrap_err(),
                DetectorSectorReductionError::UnknownDetector { id }
            );
        }
    }

    #[test]
    fn f_fault_sector_metadata() {
        let mut full = dem(&[(&[0, 1], &[]), (&[1], &[]), (&[1], &[0]), (&[3], &[])]);
        full.detectors = (0..4).map(DetectorDef::new).collect();
        for (d, label) in full
            .detectors
            .iter_mut()
            .zip([Some("X"), Some("Z"), Some("Z"), None])
        {
            d.fault_sector = label.map(str::to_owned);
        }
        assert_eq!(
            DetectorSectorReduction::with_fault_sector(&full, "z").unwrap_err(),
            DetectorSectorReductionError::NoDetectorsInSector {
                sector: "z".into(),
                available: vec!["X".into(), "Z".into()],
            }
        );
        let r = DetectorSectorReduction::with_fault_sector(&full, "Z").unwrap();
        assert_eq!(r.kept_detectors(), &[1, 2]);
        assert_eq!(
            DetectorSectorReduction::with_fault_sector(&full, "Q").unwrap_err(),
            DetectorSectorReductionError::NoDetectorsInSector {
                sector: "Q".into(),
                available: vec!["X".into(), "Z".into()]
            }
        );
    }

    #[test]
    fn two_observable_signatures_and_lifts() {
        let mut full = dem(&[(&[0], &[0]), (&[0], &[1]), (&[0], &[])]);
        full.add_observable(DemOutput::new(1));
        let r = DetectorSectorReduction::with_detectors(&full, &[0]).unwrap();
        assert_eq!(mechanisms_from_dem(r.reduced_dem()).len(), 3);
        let results = per_observable_fault_distances(r.reduced_dem(), 2);
        assert_eq!(results.len(), 2);
        for result in results {
            let result = result.unwrap();
            assert_eq!(result.distance, 2);
            let lifted = r.lift(&result).unwrap();
            assert_logical(&full, &lifted);
            assert_eq!(
                witness_effect(&full, &lifted),
                witness_effect(r.reduced_dem(), &result)
            );
        }
        let mut invalid = dem(&[(&[0, 1], &[0]), (&[0], &[1]), (&[1], &[])]);
        invalid.add_observable(DemOutput::new(1));
        assert_eq!(
            DetectorSectorReduction::with_detectors(&invalid, &[0]).unwrap_err(),
            DetectorSectorReductionError::NotClosed {
                mechanism_index: index(&invalid, &[0, 1], &[0]),
                detectors: vec![0, 1],
                observables: vec![0],
                projected_detectors: vec![0],
                failing_mechanisms: 1,
            }
        );
    }

    #[test]
    fn g_lift_validation() {
        let r = DetectorSectorReduction::with_detectors(&example_a(), &[5, 9]).unwrap();
        assert_eq!(
            mechanisms_from_dem(r.reduced_dem()),
            vec![
                FaultMechanism::from_unsorted([5], []),
                FaultMechanism::from_unsorted([5], [0]),
                FaultMechanism::from_unsorted([9], [])
            ]
        );
        for (mechanism_indices, distance, expected_reason) in [
            (vec![0, 3], 2, "outside reduced mechanism count"),
            (vec![1, 0], 2, "strictly increasing"),
            (vec![0, 1, 2, 2], 4, "no duplicates"),
            (vec![0, 1], 3, "differs from index count"),
            (vec![0, 2], 2, "nonzero detector syndrome"),
            (vec![], 0, "no observable flipped"),
        ] {
            assert!(matches!(
                r.lift(&FaultDistanceResult {
                    distance,
                    mechanism_indices
                }),
                Err(DetectorSectorReductionError::NotAWitness { reason }) if reason.contains(expected_reason)
            ));
        }
        let neutral = dem(&[(&[1], &[]), (&[2], &[]), (&[1, 2], &[])]);
        let r = DetectorSectorReduction::with_detectors(&neutral, &[1, 2]).unwrap();
        assert!(
            matches!(r.lift(&FaultDistanceResult { distance: 3, mechanism_indices: vec![0, 1, 2] }),
            Err(DetectorSectorReductionError::NotAWitness { reason }) if reason.contains("observable"))
        );
    }

    #[test]
    fn h_circuit_level_coloration() {
        let rep3 = ParityCheckMatrix::from_dense(vec![vec![1, 1, 0], vec![0, 1, 1]]).unwrap();
        let code = HypergraphProductCode::new(&rep3, &rep3).unwrap();
        let circuit = coloration_memory_circuit(code.hx(), code.hz(), 3, MemoryBasis::Z).unwrap();
        let full = DemBuilder::try_from_tick_circuit(&circuit, 0.001, 0.001, 0.001, 0.001).unwrap();
        let r = DetectorSectorReduction::with_fault_sector(&full, "Z").unwrap();
        assert!(matches!(
            graphlike_fault_distance(&full),
            Err(FaultDistanceError::HyperedgesPresent { .. })
        ));
        let full_result = connected_cluster_fault_distance(&full, 4).unwrap();
        let reduced_result = connected_cluster_fault_distance(r.reduced_dem(), 4).unwrap();
        println!(
            "H: full distance {}, reduced distance {}, mechanisms {} -> {}",
            full_result.distance,
            reduced_result.distance,
            full.to_mechanisms().0.len(),
            r.reduced_dem().to_mechanisms().0.len()
        );
        assert_eq!(full_result.distance, reduced_result.distance);
        assert!(full_result.distance >= 2);
        for model in [&full, r.reduced_dem()] {
            assert_eq!(
                connected_cluster_fault_distance(model, full_result.distance - 1),
                None
            );
        }
        let lifted = r.lift(&reduced_result).unwrap();
        assert_eq!(lifted.distance, full_result.distance);
        assert_logical(&full, &lifted);
        assert!(r.reduced_dem().to_mechanisms().0.len() < full.to_mechanisms().0.len());
    }

    #[test]
    fn smallest_exact_sector_selection() {
        let full = dem(&[(&[5], &[0]), (&[5], &[]), (&[9], &[])]);
        let choose = |candidates: &[Vec<u32>]| {
            DetectorSectorReduction::with_smallest_exact_sector(&full, candidates)
        };
        assert_eq!(
            choose(&[vec![5, 9], vec![5, 5]]).unwrap().kept_detectors(),
            &[5]
        );
        assert_eq!(
            choose(&[vec![5], vec![5, 101, 99], vec![98]]).unwrap_err(),
            DetectorSectorReductionError::UnknownDetector { id: 99 }
        );
        assert_eq!(choose(&[vec![5, 9]]).unwrap().kept_detectors(), &[5, 9]);
        let neutral = dem(&[(&[5], &[]), (&[9], &[])]);
        assert_eq!(
            DetectorSectorReduction::with_smallest_exact_sector(&neutral, &[vec![9, 9], vec![5]],)
                .unwrap()
                .kept_detectors(),
            &[9]
        );
        assert_eq!(
            DetectorSectorReduction::with_smallest_exact_sector(&neutral, &[vec![9], vec![]])
                .unwrap()
                .kept_detectors(),
            [0_u32; 0]
        );
    }

    #[test]
    fn no_exact_sector_diagnostics() {
        let full = dem(&[(&[0, 1, 2], &[0])]);
        let candidates = vec![vec![], vec![1, 2, 1], vec![0, 1], vec![0]];
        let error =
            DetectorSectorReduction::with_smallest_exact_sector(&full, &candidates).unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("no exact detector sector among 4 candidate sectors")
        );
        let message = error.to_string();
        assert!(!message.contains("the other sector"));
        assert!(message.contains(
            "largest candidate (2 distinct detectors): mechanism 0 with detectors [0, 1, 2] and observables [0] projects to detectors [1, 2]"
        ));
        assert!(message.contains("each sector is tried on its own"));
        assert!(message.contains("with_detectors (keep_detectors in Python)"));
        let expected = DetectorSectorReduction::with_detectors(&full, &[1, 2]).unwrap_err();
        assert!(matches!(
            expected,
            DetectorSectorReductionError::NotClosed { .. }
        ));
        assert_eq!(
            error,
            DetectorSectorReductionError::NoExactSector {
                candidates: 4,
                largest: Some((2, Box::new(expected))),
            }
        );
        assert_eq!(
            DetectorSectorReduction::with_smallest_exact_sector(&full, &[]).unwrap_err(),
            DetectorSectorReductionError::NoExactSector {
                candidates: 0,
                largest: None
            }
        );
    }

    #[test]
    fn derived_detector_sectors_coloration() {
        let rep3 = ParityCheckMatrix::from_dense(vec![vec![1, 1, 0], vec![0, 1, 1]]).unwrap();
        let code = HypergraphProductCode::new(&rep3, &rep3).unwrap();
        let circuit = coloration_memory_circuit(code.hx(), code.hz(), 3, MemoryBasis::Z).unwrap();
        let sectors = crate::derive_detector_sectors_from_tick_circuit(&circuit).unwrap();
        let dag = pecos_quantum::DagCircuit::try_from(&circuit).unwrap();
        assert_eq!(sectors, crate::derive_detector_sectors(&dag).unwrap());
        let full = DemBuilder::try_from_tick_circuit(&circuit, 0.001, 0.001, 0.001, 0.001).unwrap();
        let mut ids: Vec<_> = sectors.iter().flatten().copied().collect();
        ids.sort_unstable();
        let mut expected: Vec<_> = full.detectors.iter().map(|d| d.id).collect();
        expected.sort_unstable();
        assert_eq!(ids, expected);
        assert!(
            sectors
                .iter()
                .all(|s| !s.is_empty() && s.windows(2).all(|w| w[0] < w[1]))
        );
        assert!(sectors.windows(2).all(|w| w[0][0] < w[1][0]));
        assert!(sectors.iter().filter(|s| s.len() > 1).count() >= 2);
        let reduction =
            DetectorSectorReduction::with_smallest_exact_sector(&full, &sectors).unwrap();
        assert!(reduction.reduced_dem().to_mechanisms().0.len() < full.to_mechanisms().0.len());
        let witness = connected_cluster_fault_distance(reduction.reduced_dem(), 4).unwrap();
        assert_eq!(witness.distance, 3);
        assert_eq!(
            connected_cluster_fault_distance(&full, 4).unwrap().distance,
            witness.distance
        );
        for model in [&full, reduction.reduced_dem()] {
            assert_eq!(
                connected_cluster_fault_distance(model, witness.distance - 1),
                None
            );
        }
        assert_logical(&full, &reduction.lift(&witness).unwrap());
        let labels: BTreeSet<_> = full
            .detectors
            .iter()
            .filter(|d| reduction.kept_detectors().contains(&d.id))
            .map(|d| d.fault_sector.as_deref())
            .collect();
        assert_eq!(labels.len(), 1);
        assert!(!labels.contains(&None));
    }

    #[test]
    fn derived_detector_sectors_skip_noiseless() {
        use pecos_core::Gate;
        use pecos_num::graph::Attribute;
        let mut dag = pecos_quantum::DagCircuit::new();
        let preparation = dag.add_gate_auto_wire(Gate::pz(&[0]));
        dag.pz(&[1]);
        dag.pz(&[2]);
        dag.cx(&[(0, 1)]);
        dag.cx(&[(0, 2)]);
        dag.mz(&[1]);
        dag.mz(&[2]);
        dag.set_attr("num_measurements", Attribute::String("2".into()));
        dag.set_attr(
            "detectors",
            Attribute::String(r#"[{"id":0,"meas_ids":[0]},{"id":1,"meas_ids":[1]}]"#.into()),
        );
        dag.set_attr("observables", Attribute::String("[]".into()));
        assert_eq!(
            crate::derive_detector_sectors(&dag).unwrap(),
            vec![vec![0, 1]]
        );
        dag.set_gate_attr(preparation, "noiseless", Attribute::Bool(true));
        assert_eq!(
            crate::derive_detector_sectors(&dag).unwrap(),
            vec![vec![0], vec![1]]
        );
    }

    #[test]
    fn derived_detector_sectors_sparse_ids_and_reader_errors_propagate() {
        use pecos_num::graph::Attribute;
        let mut dag = pecos_quantum::DagCircuit::new();
        dag.pz(&[0]);
        dag.mz(&[0]);
        dag.set_attr("num_measurements", Attribute::String("1".into()));
        dag.set_attr(
            "detectors",
            Attribute::String(r#"[{"id":9,"meas_ids":[0,0]},{"id":5,"meas_ids":[0]}]"#.into()),
        );
        dag.set_attr("observables", Attribute::String("[]".into()));
        assert_eq!(
            crate::derive_detector_sectors(&dag).unwrap(),
            vec![vec![5], vec![9]]
        );
        dag.set_attr("num_measurements", Attribute::String("2".into()));
        assert!(matches!(
            crate::derive_detector_sectors(&dag),
            Err(crate::DemBuilderError::Definition(_))
        ));
        dag.set_attr("num_measurements", Attribute::String("1".into()));
        dag.set_attr(
            "detectors",
            Attribute::String(r#"[{"id":5,"meas_ids":[2]}]"#.into()),
        );
        assert!(matches!(
            crate::derive_detector_sectors(&dag),
            Err(crate::DemBuilderError::Definition(_))
        ));
    }

    #[test]
    fn derived_detector_sectors_upfront_checks() {
        use pecos_num::graph::Attribute;
        let mut tick = pecos_quantum::TickCircuit::new();
        tick.tick().pz(&[0]);
        tick.get_tick_mut(0)
            .unwrap()
            .set_gate_attr(0, "noiseless", Attribute::Int(1));
        assert!(matches!(
            crate::derive_detector_sectors_from_tick_circuit(&tick),
            Err(crate::DemBuilderError::ConfigurationError(message)) if message.contains("tick 0")
        ));
        tick.tick().channel(pecos_core::channel::BitFlip(0.1, 0));
        let dag = pecos_quantum::DagCircuit::try_from(&tick).unwrap();
        for result in [
            crate::derive_detector_sectors(&dag),
            crate::derive_detector_sectors_from_tick_circuit(&tick),
        ] {
            let Err(crate::DemBuilderError::ConfigurationError(message)) = result else {
                panic!("expected inline-noise configuration error");
            };
            assert!(message.contains("does not support inline-noise circuits"));
            assert!(message.contains("keep_detectors"));
        }
    }

    #[test]
    fn derived_detector_sectors_unsupported_tick_gate() {
        let mut tick = pecos_quantum::TickCircuit::new();
        tick.tick().t(&[0]);
        let Err(crate::DemBuilderError::UnsupportedGate(error)) =
            crate::derive_detector_sectors_from_tick_circuit(&tick)
        else {
            panic!("expected an unsupported-gate error");
        };
        assert_eq!(error.gate_type, pecos_core::gate_type::GateType::T);
        // A tick location shows the tick entry's own check fired, not the DAG path's.
        assert!(matches!(
            error.location,
            crate::fault_tolerance::propagator::UnsupportedGateLocation::Tick {
                tick: 0,
                gate_in_tick: 0
            }
        ));
    }

    #[test]
    fn empty_zero_and_probability_one_models() {
        let empty = dem(&[]);
        assert_eq!(
            DetectorSectorReduction::with_detectors(&empty, &[])
                .unwrap()
                .reduced_dem()
                .to_mechanisms()
                .0,
            vec![]
        );
        let mut full = dem(&[(&[3, 3], &[])]);
        full.add_direct_contribution(FaultMechanism::from_unsorted([3], []), 1.0);
        full.add_direct_contribution(FaultMechanism::from_unsorted([3, 3, 3], []), 1.0);
        let r = DetectorSectorReduction::with_detectors(&full, &[3]).unwrap();
        assert_eq!(
            r.reduced_dem().to_mechanisms().0,
            vec![(1.0, vec![3], vec![])]
        );
    }
}
