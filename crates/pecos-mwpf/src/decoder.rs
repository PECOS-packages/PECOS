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

//! MWPF hypergraph decoder implementation
//!
//! Wraps the Minimum-Weight Parity Factor solver by Yue Wu (Yale).
//! Unlike MWPM decoders, MWPF handles hyperedges natively -- it does not
//! need graphlike decomposition, so it can decode Y errors, depolarizing
//! noise, color codes, and small QLDPC codes with higher accuracy.

use crate::errors::{MwpfError, Result};
use mwpf::mwpf_solver::{
    SolverBPWrapper, SolverBase, SolverSerialJointSingleHair, SolverSerialSingleHair,
    SolverSerialUnionFind, SolverTrait,
};
use mwpf::util::{HyperEdge, SolverInitializer, SyndromePattern};
use pecos_decoder_core::correlation_table::bernoulli_xor;
use pecos_decoder_core::dem::DemCheckMatrix;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Which MWPF solver variant to use.
#[derive(Debug, Clone, Copy, Default)]
pub enum MwpfSolverType {
    /// Union-find only -- fastest, lowest accuracy.
    UnionFind,
    /// Single hair plugin pass -- moderate speed and accuracy.
    SingleHair,
    /// BP preprocessing + `JointSingleHair`. BP guides the solver to
    /// converge faster while maintaining accuracy.
    BpHybrid,
    /// Joint single hair with repeated optimization -- best accuracy, slowest.
    #[default]
    JointSingleHair,
}

/// Configuration for the MWPF decoder.
///
/// MWPF has three knobs at the solver level:
/// - `cluster_node_limit`: controls optimization depth (accuracy vs speed)
/// - `timeout`: wall-clock cap, falls back to union-find on expiry
/// - `only_solve_primal_once`: skip intermediate primal solutions
#[derive(Debug, Clone, Copy)]
pub struct MwpfConfig {
    /// Which solver variant to use. Default: `JointSingleHair` (best accuracy).
    pub solver_type: MwpfSolverType,

    /// Maximum number of nodes per cluster during optimization.
    /// Lower values are faster but less accurate.
    /// Default: 50 (paper's sweet spot for d=7 circuit-level).
    pub cluster_node_limit: usize,

    /// Timeout in seconds for the solver. When exceeded, the solver stops
    /// optimizing and returns the best solution found so far (union-find
    /// baseline). `None` means no timeout.
    ///
    /// Setting this is the main way to tame the p99 latency tail.
    pub timeout: Option<f64>,

    /// If true, solve the primal only once at the end instead of after each
    /// plugin iteration. Can be faster at the cost of missing local optima.
    pub only_solve_primal_once: bool,
}

impl Default for MwpfConfig {
    fn default() -> Self {
        Self {
            solver_type: MwpfSolverType::default(),
            cluster_node_limit: 50,
            timeout: None,
            only_solve_primal_once: false,
        }
    }
}

impl MwpfConfig {
    /// Build the `serde_json` config object for the MWPF solver.
    fn to_solver_config(self) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        map.insert(
            "cluster_node_limit".to_string(),
            serde_json::Number::from(self.cluster_node_limit).into(),
        );
        if let Some(t) = self.timeout
            && let Some(n) = serde_json::Number::from_f64(t)
        {
            map.insert("timeout".to_string(), serde_json::Value::Number(n));
        }
        if self.only_solve_primal_once {
            map.insert("only_solve_primal_once".to_string(), true.into());
        }
        serde_json::Value::Object(map)
    }
}

/// Decoding result from the MWPF decoder.
#[derive(Debug, Clone)]
pub struct MwpfDecodingResult {
    /// Observable prediction as a bitmask (bit i set = observable i flipped).
    pub observable_mask: u64,
    /// Edge indices in the solution subgraph.
    pub subgraph: Vec<usize>,
}

/// Internal solver enum holding any MWPF solver variant.
#[allow(clippy::large_enum_variant)] // Solver structs are owned to avoid extra solver indirection.
enum Solver {
    UnionFind(SolverSerialUnionFind),
    SingleHair(SolverSerialSingleHair),
    JointSingleHair(SolverSerialJointSingleHair),
    BpHybrid(SolverBPWrapper),
}

struct EdgeInfo {
    prob: f64,
    obs_mask: u64,
    best_prob: f64,
}

/// Groups the DEM's mechanisms into hyperedges, one per distinct detector set.
///
/// Decomposed DEMs can have several mechanisms with the same detector set. They are
/// merged as independent events (XOR: the edge fires when an odd number of them
/// fire), and the edge keeps the observable mask of its highest-probability
/// mechanism (the first one on ties). Mechanisms with no detectors or a zero prior
/// are skipped.
fn merged_edges(dem: &DemCheckMatrix) -> BTreeMap<Vec<usize>, EdgeInfo> {
    let mut edge_map: BTreeMap<Vec<usize>, EdgeInfo> = BTreeMap::new();
    for m in 0..dem.num_mechanisms {
        let p = dem.error_priors[m];
        if p <= 0.0 {
            continue;
        }

        let vertices: Vec<usize> = (0..dem.num_detectors)
            .filter(|&d| dem.check_matrix[[d, m]] != 0)
            .collect();

        if vertices.is_empty() {
            continue;
        }

        // Compute this mechanism's observable mask.
        let mut obs: u64 = 0;
        for o in 0..dem.num_observables {
            if dem.observable_matrix[[o, m]] != 0 {
                obs |= 1 << o;
            }
        }

        let entry = edge_map.entry(vertices).or_insert(EdgeInfo {
            prob: 0.0,
            obs_mask: obs,
            best_prob: p,
        });
        entry.prob = bernoulli_xor(entry.prob, p);
        if p > entry.best_prob {
            entry.obs_mask = obs;
            entry.best_prob = p;
        }
    }

    edge_map
}

impl Solver {
    fn solve(&mut self, syndrome: SyndromePattern) {
        match self {
            Self::UnionFind(s) => s.solve(syndrome),
            Self::SingleHair(s) => s.solve(syndrome),
            Self::JointSingleHair(s) => s.solve(syndrome),
            Self::BpHybrid(s) => s.solve(syndrome),
        }
    }

    fn subgraph(&mut self) -> mwpf::util::OutputSubgraph {
        match self {
            Self::UnionFind(s) => s.subgraph(),
            Self::SingleHair(s) => s.subgraph(),
            Self::JointSingleHair(s) => s.subgraph(),
            Self::BpHybrid(s) => s.subgraph(),
        }
    }

    fn clear(&mut self) {
        match self {
            Self::UnionFind(s) => s.clear(),
            Self::SingleHair(s) => s.clear(),
            Self::JointSingleHair(s) => s.clear(),
            Self::BpHybrid(s) => s.clear(),
        }
    }
}

/// MWPF hypergraph decoder.
///
/// Constructed from a full (non-decomposed) DEM string. Each error mechanism
/// in the DEM becomes one hyperedge in the solver, preserving correlations
/// that MWPM decoders must decompose away.
pub struct MwpfDecoder {
    /// The MWPF solver, or `None` when the model has no edges, so no detector can fire.
    solver: Option<Solver>,
    parity_rules: pecos_decoder_core::feasibility::ParityRules,
    /// Per-edge observable bitmask (indexed by deduped edge index).
    edge_obs: Vec<u64>,
    /// Number of detectors.
    num_detectors: usize,
    /// MWPF vertex of each detector; `None` for a detector no mechanism can flip.
    vertex_of_detector: Vec<Option<usize>>,
    /// Reusable buffer for defect vertices (avoids per-shot allocation).
    defect_buf: Vec<usize>,
}

impl MwpfDecoder {
    /// Create a decoder from a DEM string and configuration.
    ///
    /// The DEM should be full (non-decomposed) to preserve hyperedges.
    ///
    /// # Errors
    ///
    /// Returns `MwpfError` if the DEM is malformed or the solver cannot be
    /// constructed.
    ///
    /// # Panics
    ///
    /// Does not panic for any input: every detector of a kept edge is given a
    /// vertex before the hyperedges are built.
    pub fn from_dem(dem_str: &str, config: MwpfConfig) -> Result<Self> {
        let dem = DemCheckMatrix::from_dem_str(dem_str)
            .map_err(|e| MwpfError::InvalidDem(e.to_string()))?;
        // Matching decoders pack observable flips into a u64; reject >64-observable
        // DEMs as an error rather than overflow-panicking in the `1 << o` loop below.
        dem.ensure_observables_fit_u64()
            .map_err(|e| MwpfError::InvalidDem(e.to_string()))?;

        let edge_map = merged_edges(&dem);

        // Keep the edges that can fire with a finite weight. Mechanisms that cancel
        // exactly (for example two certain ones) leave probability 0, and a subnormal
        // prior overflows the weight; neither edge can ever be chosen.
        let mut kept = Vec::with_capacity(edge_map.len());
        for (detectors, info) in edge_map {
            let weight = if info.prob < 1.0 {
                ((1.0 - info.prob) / info.prob).ln()
            } else {
                0.0
            };
            if weight.is_finite() {
                kept.push((detectors, weight, info.obs_mask));
            }
        }

        // MWPF requires every vertex to have an edge, so only detectors that some
        // kept edge flips become vertices, numbered in ascending detector order.
        // When every detector has an edge, vertex i is detector i.
        let mut has_edge = vec![false; dem.num_detectors];
        for (detectors, _, _) in &kept {
            for &detector in detectors {
                has_edge[detector] = true;
            }
        }
        let mut vertex_of_detector = Vec::with_capacity(dem.num_detectors);
        let mut num_vertices = 0;
        for detector_has_edge in has_edge {
            if detector_has_edge {
                vertex_of_detector.push(Some(num_vertices));
                num_vertices += 1;
            } else {
                vertex_of_detector.push(None);
            }
        }
        let parity_rules = pecos_decoder_core::feasibility::ParityRules::new(
            dem.num_detectors,
            kept.iter().map(|(ds, _, _)| ds.iter().copied()),
        );
        let mut hyperedges = Vec::with_capacity(kept.len());
        let mut edge_obs = Vec::with_capacity(kept.len());
        for (detectors, weight, obs_mask) in kept {
            let vertices = detectors
                .iter()
                .map(|&detector| {
                    vertex_of_detector[detector]
                        .expect("every detector of a kept edge was given a vertex above")
                })
                .collect();
            hyperedges.push(HyperEdge::new(vertices, weight.into()));
            edge_obs.push(obs_mask);
        }

        // MWPF rejects an empty graph. With no edges no detector can fire, so
        // `decode_syndrome` answers every shot without a solver.
        let solver = if hyperedges.is_empty() {
            None
        } else {
            let initializer = Arc::new(SolverInitializer::new(num_vertices, hyperedges));
            let solver_config = config.to_solver_config();
            Some(match config.solver_type {
                MwpfSolverType::UnionFind => {
                    Solver::UnionFind(SolverSerialUnionFind::new(&initializer, solver_config))
                }
                MwpfSolverType::SingleHair => {
                    Solver::SingleHair(SolverSerialSingleHair::new(&initializer, solver_config))
                }
                MwpfSolverType::JointSingleHair => Solver::JointSingleHair(
                    SolverSerialJointSingleHair::new(&initializer, solver_config),
                ),
                MwpfSolverType::BpHybrid => {
                    let base = SolverBase {
                        inner: mwpf::mwpf_solver::SolverEnum::SolverSerialJointSingleHair(
                            SolverSerialJointSingleHair::new(&initializer, solver_config),
                        ),
                    };
                    // BP with 50 iterations and 0.5 application ratio (paper defaults).
                    Solver::BpHybrid(SolverBPWrapper::new(base, 50, 0.5))
                }
            })
        };

        Ok(Self {
            parity_rules,
            solver,
            edge_obs,
            num_detectors: dem.num_detectors,
            vertex_of_detector,
            defect_buf: Vec::new(),
        })
    }

    /// Decode a syndrome and return the observable mask.
    ///
    /// The syndrome is a byte slice of length `num_detectors`, where
    /// non-zero entries indicate triggered detectors.
    ///
    /// # Errors
    ///
    /// Returns `MwpfError::InvalidDimensions` if the syndrome length differs from
    /// `num_detectors`, or `MwpfError::InvalidSyndrome` if a detector that no error
    /// mechanism can flip fired or the syndrome violates a parity rule of the
    /// retained hyperedge model.
    ///
    /// # Panics
    ///
    /// Does not panic for any input: a fired detector with a vertex belongs to a
    /// kept edge, so the solver exists whenever there is a defect to decode.
    pub fn decode_syndrome(&mut self, syndrome: &[u8]) -> Result<MwpfDecodingResult> {
        if syndrome.len() != self.num_detectors {
            return Err(MwpfError::InvalidDimensions {
                expected: self.num_detectors,
                actual: syndrome.len(),
            });
        }
        if let Some(message) = pecos_decoder_core::errors::unflippable_detector_message(
            self.parity_rules.untouched(),
            |d| syndrome[d] != 0,
        ) {
            return Err(MwpfError::InvalidSyndrome(message));
        }
        if let Some(violation) = self.parity_rules.check(|d| syndrome[d] != 0) {
            return Err(MwpfError::InvalidSyndrome(violation.message()));
        }
        // Reuse defect buffer across shots
        self.defect_buf.clear();
        for (detector, &value) in syndrome.iter().enumerate() {
            if value == 0 {
                continue;
            }
            if let Some(vertex) = self.vertex_of_detector[detector] {
                self.defect_buf.push(vertex);
            }
        }

        if self.defect_buf.is_empty() {
            return Ok(MwpfDecodingResult {
                observable_mask: 0,
                subgraph: Vec::new(),
            });
        }

        // Every fired detector has a vertex, so some edge exists and so does the solver.
        let solver = self
            .solver
            .as_mut()
            .expect("a fired detector with a vertex implies the model has an edge and a solver");
        solver.solve(SyndromePattern::new_vertices(self.defect_buf.clone()));
        let output = solver.subgraph();
        solver.clear();

        // Compute observable mask from the correction subgraph.
        let mut observable_mask = 0u64;
        for &edge_idx in &output.subgraph {
            if edge_idx < self.edge_obs.len() {
                observable_mask ^= self.edge_obs[edge_idx];
            }
        }

        Ok(MwpfDecodingResult {
            observable_mask,
            subgraph: output.subgraph,
        })
    }

    /// Number of detectors in the model.
    #[must_use]
    pub fn num_detectors(&self) -> usize {
        self.num_detectors
    }

    /// Number of edges in the model (after deduplication).
    #[must_use]
    pub fn num_edges(&self) -> usize {
        self.edge_obs.len()
    }

    /// Number of observables in the model.
    #[must_use]
    pub fn num_observables(&self) -> usize {
        let mut max_bit = 0usize;
        for &obs in &self.edge_obs {
            if obs != 0 {
                max_bit = max_bit.max(64 - obs.leading_zeros() as usize);
            }
        }
        max_bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_mechanisms_merge_as_independent_events() {
        let dem = DemCheckMatrix::from_dem_str("error(0.3) D0 D1\nerror(0.3) D0 D1 L0").unwrap();
        let edges = merged_edges(&dem);
        let edge = &edges[&vec![0, 1]];
        // XOR: 0.3 * 0.7 + 0.7 * 0.3 = 0.42. A union would give 0.51.
        assert!((edge.prob - 0.42).abs() < 1e-12, "{}", edge.prob);
        // Equal priors keep the first mechanism's observable.
        assert_eq!(edge.obs_mask, 0);
    }

    #[test]
    fn mechanisms_that_cancel_exactly_leave_no_edge() {
        let mut decoder = MwpfDecoder::from_dem(
            "error(1) D0 D1\nerror(1) D0 D1\nerror(0.1) D0",
            MwpfConfig::default(),
        )
        .unwrap();
        assert_eq!(decoder.num_edges(), 1);
        assert_eq!(decoder.decode_syndrome(&[1, 0]).unwrap().subgraph.len(), 1);
    }

    #[test]
    fn models_without_edges_decode_only_empty_syndromes() {
        for dem in [
            "detector D0",
            "error(0) D0 D1",
            "error(0.1) L0\ndetector D0",
            "error(1) D0 D1\nerror(1) D0 D1",
            "error(1e-320) D0 D1",
        ] {
            let mut decoder = MwpfDecoder::from_dem(dem, MwpfConfig::default()).unwrap();
            let width = decoder.num_detectors();
            assert_eq!(decoder.num_edges(), 0, "{dem}");
            assert_eq!(
                decoder
                    .decode_syndrome(&vec![0; width])
                    .unwrap()
                    .observable_mask,
                0
            );
            let mut fired = vec![0; width];
            fired[0] = 1;
            assert!(
                matches!(
                    decoder.decode_syndrome(&fired),
                    Err(MwpfError::InvalidSyndrome(_))
                ),
                "{dem}"
            );
        }
    }

    #[test]
    fn vertices_follow_detector_order() {
        // Edge keys iterate as [0, 2], [1], [2]; vertices must still be 0, 1, 2.
        let decoder = MwpfDecoder::from_dem(
            "error(0.1) D0 D2\nerror(0.1) D1\nerror(0.1) D2",
            MwpfConfig::default(),
        )
        .unwrap();
        assert_eq!(decoder.vertex_of_detector, [Some(0), Some(1), Some(2)]);
        let decoder = MwpfDecoder::from_dem(
            "error(0.1) D1 D3\nerror(0.1) D3\ndetector D0\ndetector D2",
            MwpfConfig::default(),
        )
        .unwrap();
        assert_eq!(decoder.vertex_of_detector, [None, Some(0), None, Some(1)]);
    }

    #[test]
    fn detectors_without_mechanisms_are_supported_until_they_fire() {
        let mut decoder = MwpfDecoder::from_dem(
            "error(0.1) D1 L0\ndetector D0\ndetector D2",
            MwpfConfig::default(),
        )
        .unwrap();
        assert_eq!(decoder.num_detectors(), 3);
        assert_eq!(
            decoder.decode_syndrome(&[0, 1, 0]).unwrap().observable_mask,
            1
        );
        assert_eq!(
            decoder.decode_syndrome(&[0, 0, 0]).unwrap().observable_mask,
            0
        );
        for syndrome in [[1, 0, 0], [0, 0, 1]] {
            assert!(matches!(
                decoder.decode_syndrome(&syndrome),
                Err(MwpfError::InvalidSyndrome(message)) if message.contains("no error mechanism")
            ));
        }
        assert!(matches!(
            decoder.decode_syndrome(&[0, 1]),
            Err(MwpfError::InvalidDimensions {
                expected: 3,
                actual: 2
            })
        ));
    }
}
