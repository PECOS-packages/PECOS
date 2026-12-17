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

//! Internal sampling engine for threshold estimation.
//!
//! This is the core CSR/geometric-skip engine used by [`super::DemSampler`].
//! External consumers should use `DemSampler` and `DemSamplerBuilder` from
//! the parent module.
#![allow(dead_code)] // Many methods are public for internal use but not called externally yet

//! Fast DEM-style sampler for threshold estimation.
//!
//! This module provides a sampler that aggregates fault effects directly into
//! detector/standard observable `L<n>` signatures, matching DEM sampling
//! semantics.
//!
//! # Data-Oriented Design
//!
//! The sampler uses Structure of Arrays (`SoA`) layout and CSR-style indexing for
//! cache-efficient sampling:
//!
//! - **Probabilities**: Stored in a contiguous array for sequential access
//! - **Detector/observable indices**: CSR layout (offsets + flat data) for variable-length lists
//! - **Bit-packed outcomes**: Uses `u64` words for compact detector/observable state
//!
//! # Example
//!
//! ```
//! use pecos_qec::fault_tolerance::DagFaultAnalyzer;
//! use pecos_qec::fault_tolerance::dem_builder::DemSamplerBuilder;
//! use pecos_quantum::DagCircuit;
//! use pecos_random::PecosRng;
//!
//! let mut dag = DagCircuit::new();
//! dag.pz(&[2]);
//! dag.cx(&[(0, 2)]);
//! dag.cx(&[(1, 2)]);
//! dag.mz(&[2]);
//!
//! let analyzer = DagFaultAnalyzer::new(&dag);
//! let influence_map = analyzer.build_influence_map().unwrap();
//!
//! // Build sampler with detector definitions
//! let sampler = DemSamplerBuilder::new(&influence_map)
//!     .with_noise(0.01, 0.01, 0.01, 0.01)
//!     .with_detectors_json(r#"[{"id": 0, "records": [-1]}]"#).unwrap()
//!     .with_observables_json("[]").unwrap()
//!     .build()
//!     .unwrap();
//!
//! // Fast batch sampling for threshold estimation
//! let mut rng = PecosRng::seed_from_u64(42);
//! let (det_events, dem_output_flips) = sampler.sample_batch(100, &mut rng);
//! ```

use crate::fault_tolerance::propagator::{
    DagFaultInfluenceMap, GateFaultLocation, GateNoiseKind, Pauli, gate_noise_kind,
};
use pecos_core::prelude::GateType;
use pecos_random::{PecosRng, RngProbabilityExt, nth_derived_seed};
use rand_core::Rng;
use rayon::prelude::*;
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet};
use wide::u64x4;

use super::types::{
    ContributionProbabilities, FaultMechanism, IdleChannelFamilies, MeasurementNoiseKind,
    NoiseChannelKind, NoiseChannelResidual, NoiseConfig, PauliProbs, PauliWeights,
    PerGateTypeNoise, ReplacementBranchApproximation, combine_independent_prob_set,
    fit_exclusive_signatures, is_two_qubit_noise_gate, validate_exclusive_probabilities,
    validate_idle_probabilities,
};

// ============================================================================
// DEM Mechanism (used during building)
// ============================================================================

/// A single fault mechanism with its detector and standard observable `L<n>` effects.
/// Used during building, then converted to `SoA` layout.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct DemMechanism {
    /// Sorted detector indices that flip when this mechanism fires.
    detectors: SmallVec<[u32; 4]>,
    /// Sorted standard observable `L<n>` indices that flip when this mechanism fires.
    dem_outputs: SmallVec<[u32; 2]>,
}

impl DemMechanism {
    fn new(mut detectors: SmallVec<[u32; 4]>, mut dem_outputs: SmallVec<[u32; 2]>) -> Self {
        detectors.sort_unstable();
        dem_outputs.sort_unstable();
        Self {
            detectors,
            dem_outputs,
        }
    }

    fn empty() -> Self {
        Self {
            detectors: SmallVec::new(),
            dem_outputs: SmallVec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.detectors.is_empty() && self.dem_outputs.is_empty()
    }

    fn xor(&self, other: &Self) -> Self {
        fn symmetric_difference<const N: usize>(
            left: &SmallVec<[u32; N]>,
            right: &SmallVec<[u32; N]>,
        ) -> SmallVec<[u32; N]>
        where
            [u32; N]: smallvec::Array<Item = u32>,
        {
            let mut result = SmallVec::new();
            let (mut i, mut j) = (0, 0);
            while i < left.len() && j < right.len() {
                match left[i].cmp(&right[j]) {
                    std::cmp::Ordering::Less => {
                        result.push(left[i]);
                        i += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        result.push(right[j]);
                        j += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        i += 1;
                        j += 1;
                    }
                }
            }
            result.extend_from_slice(&left[i..]);
            result.extend_from_slice(&right[j..]);
            result
        }

        Self {
            detectors: symmetric_difference(&self.detectors, &other.detectors),
            dem_outputs: symmetric_difference(&self.dem_outputs, &other.dem_outputs),
        }
    }

    fn as_fault_mechanism(&self) -> FaultMechanism {
        FaultMechanism::from_sorted(self.detectors.clone(), self.dem_outputs.clone())
    }
}

// ============================================================================
// Bit-packed outcome storage
// ============================================================================

/// Number of bits per word in packed storage.
const BITS_PER_WORD: usize = 64;

/// Target buffer size for chunked processing (6 MB fits in L3 cache).
const TARGET_CHUNK_BUFFER_BYTES: usize = 6 * 1024 * 1024;

/// Bit-packed boolean array for efficient XOR operations.
#[derive(Debug, Clone)]
struct PackedBits {
    words: Vec<u64>,
    len: usize,
}

impl PackedBits {
    fn new(len: usize) -> Self {
        let num_words = len.div_ceil(BITS_PER_WORD);
        Self {
            words: vec![0; num_words],
            len,
        }
    }

    #[inline]
    fn clear(&mut self) {
        for w in &mut self.words {
            *w = 0;
        }
    }

    #[inline]
    fn flip(&mut self, idx: usize) {
        let word_idx = idx / BITS_PER_WORD;
        let bit_idx = idx % BITS_PER_WORD;
        self.words[word_idx] ^= 1u64 << bit_idx;
    }

    #[inline]
    fn get(&self, idx: usize) -> bool {
        let word_idx = idx / BITS_PER_WORD;
        let bit_idx = idx % BITS_PER_WORD;
        (self.words[word_idx] >> bit_idx) & 1 != 0
    }

    /// Returns true if any bit is set.
    #[inline]
    fn any(&self) -> bool {
        self.words.iter().any(|&w| w != 0)
    }

    /// Convert to Vec<bool> for output.
    fn to_vec(&self) -> Vec<bool> {
        (0..self.len).map(|i| self.get(i)).collect()
    }
}

// ============================================================================
// DEM Sampler (SoA layout)
// ============================================================================

/// Fast DEM-style sampler for threshold estimation.
///
/// Uses Structure of Arrays (`SoA`) layout with CSR-style indexing for
/// cache-efficient sampling. Detector and `L<n>` target outcomes are bit-packed
/// for compact storage and fast XOR operations.
///
/// # Data-Oriented Design
///
/// - **Precomputed thresholds**: Probabilities converted to u64 thresholds at build time
/// - **CSR layout**: Detector/`L<n>` target indices in flat arrays with offsets
/// - **Bit-packed outcomes**: Uses u64 words for compact XOR operations
/// - **Batch RNG**: Can use bulk random number generation for cache efficiency
///
/// # Memory Layout
///
/// ```text
/// thresholds:          [t0, t1, t2, ...]           (precomputed u64, sequential read)
/// detector_offsets:    [0, 2, 3, 5, ...]           (CSR row pointers)
/// detector_data:       [d0, d1, d2, d3, d4, ...]   (flat detector indices)
/// dem_output_offsets:  [0, 0, 1, 1, ...]           (CSR row pointers)
/// dem_output_data:     [t0, ...]                   (flat `L<n>` target indices)
/// ```
///
/// For mechanism i:
/// - Detector indices: `detector_data[detector_offsets[i]..detector_offsets[i+1]]`
/// - `L<n>` target indices: `dem_output_data[dem_output_offsets[i]..dem_output_offsets[i+1]]`
#[derive(Debug, Clone)]
pub struct SamplingEngine {
    // SoA layout for cache efficiency
    /// Precomputed u64 thresholds (faster than f64 comparison).
    thresholds: Vec<u64>,

    /// Precomputed 1.0 / ln(1-p) for geometric sampling.
    /// Stored as negative reciprocal so we can multiply instead of divide.
    inv_log_1_minus_p: Vec<f64>,

    /// CSR-style offsets into `detector_data`. Length = `num_mechanisms` + 1.
    detector_offsets: Vec<u32>,
    /// Flat array of detector indices.
    detector_data: Vec<u32>,

    /// CSR-style offsets into `dem_output_data`. Length = `num_mechanisms` + 1.
    /// These are standard observable `L<n>` DEM outputs.
    dem_output_offsets: Vec<u32>,
    /// Flat array of `L<n>` target indices.
    dem_output_data: Vec<u32>,

    /// Number of detectors.
    num_detectors: usize,
    /// Number of DEM `L<n>` outputs.
    num_dem_outputs: usize,
    /// Quantified approximations introduced by categorical signature conversion.
    idle_noise_residuals: Vec<NoiseChannelResidual>,
}

const U32_BASE_AS_F64: f64 = 4_294_967_296.0;
const U64_MAX_AS_F64: f64 = 18_446_744_073_709_551_615.0;

fn threshold_to_probability(threshold: u64) -> f64 {
    let hi = u32::try_from(threshold >> 32).expect("upper threshold word fits in u32");
    let lo =
        u32::try_from(threshold & u64::from(u32::MAX)).expect("lower threshold word fits in u32");
    (f64::from(hi) * U32_BASE_AS_F64 + f64::from(lo)) / U64_MAX_AS_F64
}

impl SamplingEngine {
    /// Number of mechanisms in the sampler.
    #[must_use]
    pub fn num_mechanisms(&self) -> usize {
        self.thresholds.len()
    }

    /// Number of detectors.
    #[must_use]
    pub fn num_detectors(&self) -> usize {
        self.num_detectors
    }

    /// Number of observables represented by `L<n>` columns.
    ///
    /// When no PECOS tracked-Pauli metadata is present, every `L<n>` output
    /// is treated as an observable.
    #[must_use]
    pub fn num_observables(&self) -> usize {
        self.num_dem_outputs
    }

    /// Number of DEM `L<n>` outputs.
    #[must_use]
    pub fn num_dem_outputs(&self) -> usize {
        self.num_dem_outputs
    }

    /// Returns quantified categorical-channel approximations made while building.
    #[must_use]
    pub fn idle_noise_residuals(&self) -> &[NoiseChannelResidual] {
        &self.idle_noise_residuals
    }

    /// Reconstruct a [`DetectorErrorModel`] from the aggregated `SoA`
    /// mechanism state for text output (e.g. Stim-format via
    /// [`DetectorErrorModel::to_string`]).
    ///
    /// Each stored mechanism becomes a `direct` contribution with its
    /// approximate probability (recovered from the `u64` threshold).
    /// Detector / observable declarations are NOT emitted -- those
    /// require the original `DetectorDef` / observable metadata
    /// definitions held by higher-level wrappers such as
    /// [`crate::dem_stab::DemStabSim`]. Callers who need full metadata
    /// should populate those on the returned DEM.
    #[must_use]
    pub fn to_detector_error_model(&self) -> super::types::DetectorErrorModel {
        use super::types::{DetectorErrorModel, FaultMechanism};
        let mut dem = DetectorErrorModel::with_capacity(self.num_detectors, self.num_dem_outputs);
        for i in 0..self.thresholds.len() {
            let prob = threshold_to_probability(self.thresholds[i]);
            let det_start = self.detector_offsets[i] as usize;
            let det_end = self.detector_offsets[i + 1] as usize;
            let obs_start = self.dem_output_offsets[i] as usize;
            let obs_end = self.dem_output_offsets[i + 1] as usize;
            let mechanism = FaultMechanism::from_unsorted(
                self.detector_data[det_start..det_end].iter().copied(),
                self.dem_output_data[obs_start..obs_end].iter().copied(),
            );
            dem.add_direct_contribution(mechanism, prob);
        }
        for residual in &self.idle_noise_residuals {
            dem.add_idle_noise_residual(residual.clone());
        }
        dem
    }

    /// Create a [`SamplingEngine`] from raw mechanism data.
    ///
    /// This constructor is used when building from a parsed DEM string rather than
    /// from a circuit analysis. Each mechanism is specified by its probability and
    /// the detector/`L<n>` target indices it affects.
    ///
    /// # Arguments
    ///
    /// * `mechanisms` - Iterator of (probability, `detector_indices`, `dem_output_indices`)
    /// * `num_detectors` - Total number of detectors
    /// * `num_dem_outputs` - Total number of standard observable `L<n>` outputs
    #[must_use]
    pub fn from_mechanisms<I>(mechanisms: I, num_detectors: usize, num_dem_outputs: usize) -> Self
    where
        I: IntoIterator<Item = (f64, Vec<u32>, Vec<u32>)>,
    {
        let mechanisms: Vec<_> = mechanisms.into_iter().collect();
        let num_mechanisms = mechanisms.len();

        let mut thresholds = Vec::with_capacity(num_mechanisms);
        let mut inv_log_1_minus_p = Vec::with_capacity(num_mechanisms);
        let mut detector_offsets = Vec::with_capacity(num_mechanisms + 1);
        let mut detector_data = Vec::new();
        let mut dem_output_offsets = Vec::with_capacity(num_mechanisms + 1);
        let mut dem_output_data = Vec::new();

        detector_offsets.push(0);
        dem_output_offsets.push(0);

        for (prob, mut detectors, mut dem_outputs) in mechanisms {
            // Sort for canonical representation
            detectors.sort_unstable();
            dem_outputs.sort_unstable();

            // Precompute u64 threshold: p * u64::MAX
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let threshold = (prob * (u64::MAX as f64)) as u64;
            thresholds.push(threshold);

            // Precompute 1/ln(1-p) for geometric sampling
            let log_1_minus_p = (1.0 - prob).ln();
            let inv = if log_1_minus_p.abs() < f64::EPSILON {
                0.0 // p ≈ 0, mechanism never fires
            } else {
                1.0 / log_1_minus_p
            };
            inv_log_1_minus_p.push(inv);

            detector_data.extend_from_slice(&detectors);
            #[allow(clippy::cast_possible_truncation)] // detector data length fits in u32
            detector_offsets.push(detector_data.len() as u32);

            dem_output_data.extend_from_slice(&dem_outputs);
            #[allow(clippy::cast_possible_truncation)] // `L<n>` target data length fits in u32
            dem_output_offsets.push(dem_output_data.len() as u32);
        }

        Self {
            thresholds,
            inv_log_1_minus_p,
            detector_offsets,
            detector_data,
            dem_output_offsets,
            dem_output_data,
            num_detectors,
            num_dem_outputs,
            idle_noise_residuals: Vec::new(),
        }
    }

    /// Create a [`SamplingEngine`] directly from a [`DagFaultInfluenceMap`] and
    /// per-location error probabilities.
    ///
    /// Each fault location is treated as depolarizing: probability `p` at
    /// location `i` means X, Y, and Z faults each occur with probability
    /// `p/3`. Mechanisms with identical detector/`L<n>` target effects are
    /// aggregated automatically.
    ///
    /// This constructor works with the influence map's raw measurement and
    /// DEM-output indices — no explicit detector or observable metadata
    /// definitions are needed.
    ///
    /// # Arguments
    ///
    /// * `influence_map` - Precomputed fault influence map.
    /// * `per_location_probs` - Error probability for each per-qubit fault location
    ///   (length must equal `influence_map.locations.len()`).
    ///
    /// Uses the per-gate noise model: each gate faults with probability p,
    /// and each non-identity Pauli is equally likely (p/3 for 1-qubit,
    /// p/15 for 2-qubit). For idle gates with T1/T2 noise, the Pauli
    /// distribution is biased (more Z than X/Y).
    ///
    /// # Panics
    ///
    /// Panics if a noise-channel residual's location index exceeds `u32::MAX`,
    /// the largest index representable in residual metadata.
    ///
    /// # Errors
    ///
    /// Returns the structured unsupported-gate diagnostic retained by the
    /// influence map, or a configuration error if the probability slice length differs
    /// from `influence_map.locations.len()`, for an invalid replacement mode,
    /// or an invalid noise or signature channel, including repeated qubits at a gate location.
    pub fn from_influence_map(
        influence_map: &DagFaultInfluenceMap,
        per_location_probs: &[f64],
        noise: &super::NoiseConfig,
    ) -> Result<Self, super::DemBuilderError> {
        use pecos_core::gate_type::GateType;

        influence_map
            .validate_noise_attributes()
            .map_err(super::DemBuilderError::ConfigurationError)?;
        if per_location_probs.len() != influence_map.locations.len() {
            return Err(super::DemBuilderError::ConfigurationError(format!(
                "per-location probability length mismatch: received {}, expected {}; pass one probability per influence-map location",
                per_location_probs.len(),
                influence_map.locations.len(),
            )));
        }

        let measurement_rate = influence_map
            .locations
            .iter()
            .zip(per_location_probs)
            .filter(|(loc, _)| loc.before && loc.gate_type.consumes_measurement_record())
            .fold(noise.p_meas, |rate, (_, &probability)| {
                rate.max(probability)
            });
        noise.measurement_noise_kind.reject_record_noise(
            measurement_rate,
            None,
            "SamplingEngine::from_influence_map",
        )?;

        if let Some(error) = influence_map.unsupported_gate() {
            return Err(super::DemBuilderError::UnsupportedGate(error.clone()));
        }

        noise
            .validate_gate_rate_keys(&influence_map.locations)
            .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;

        if let Some(weights) = &noise.p2_weights {
            weights
                .validate_replacement_locations(
                    &influence_map.locations,
                    noise.p2_replacement_approximation,
                )
                .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;
        }

        if noise.p2_replacement_approximation == ReplacementBranchApproximation::ExactBranchReplay
            && noise
                .p2_weights
                .as_ref()
                .is_some_and(super::types::PauliWeights::has_replacement_entries)
        {
            return Err(super::DemBuilderError::ConfigurationError(
                super::types::EXACT_BRANCH_REPLAY_REQUIRES_PROVIDER.to_string(),
            ));
        }
        super::builder::validate_idle_noise_targets(influence_map, noise.idle_noise_request())?;

        let mut aggregated: BTreeMap<DemMechanism, ContributionProbabilities> = BTreeMap::new();
        let mut idle_noise_residuals = Vec::new();

        let gate_locs = influence_map.gate_fault_locations();

        for loc in &gate_locs {
            let duplicates =
                pecos_core::duplicate_qubits(loc.qubits.iter().map(pecos_core::QubitId::index));
            if !duplicates.is_empty() {
                return Err(super::DemBuilderError::ConfigurationError(format!(
                    "gate location node {} qubits {:?} contains duplicate qubits {duplicates:?}; use distinct qubits within each gate",
                    loc.node, loc.qubits
                )));
            }
        }

        for loc in gate_locs.iter().flat_map(GateFaultLocation::gate_instances) {
            let loc_idx = loc.location_index();
            let mut discarded = (BTreeMap::new(), Vec::new());
            let (aggregated, idle_noise_residuals) = if influence_map.locations[loc_idx].noiseless {
                (&mut discarded.0, &mut discarded.1)
            } else {
                (&mut aggregated, &mut idle_noise_residuals)
            };
            let p = super::sampler::gate_location_prob(&loc, per_location_probs);
            if p == 0.0 {
                continue;
            }

            let events = loc
                .all_events()
                .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;
            if events.is_empty() {
                continue;
            }

            let is_idle = loc.gate_type == GateType::Idle;
            if is_idle {
                let duration = influence_map.locations[loc_idx].idle_duration;
                let families = noise.try_idle_channel_families(duration).map_err(|error| {
                    super::DemBuilderError::ConfigurationError(error.to_string())
                })?;
                let mut effects: [Option<DemMechanism>; 4] = [None, None, None, None];
                for event in &events {
                    let pauli = event
                        .pauli
                        .paulis()
                        .first()
                        .map_or(pecos_core::Pauli::I, |&(pauli, _)| pauli);
                    let detectors = event.detectors.iter().copied().collect();
                    let dem_outputs = event
                        .dem_outputs
                        .iter()
                        .filter_map(|&idx| influence_map.observable_id_for_internal_dem_output(idx))
                        .collect();
                    let pauli_index = match pauli {
                        pecos_core::Pauli::I => 0,
                        pecos_core::Pauli::X => 1,
                        pecos_core::Pauli::Y => 2,
                        pecos_core::Pauli::Z => 3,
                    };
                    effects[pauli_index] = Some(DemMechanism::new(detectors, dem_outputs));
                }
                let x = effects[Pauli::X.as_u8() as usize]
                    .clone()
                    .unwrap_or_else(DemMechanism::empty);
                let y = effects[Pauli::Y.as_u8() as usize]
                    .clone()
                    .unwrap_or_else(DemMechanism::empty);
                let z = effects[Pauli::Z.as_u8() as usize]
                    .clone()
                    .unwrap_or_else(DemMechanism::empty);
                debug_assert_eq!(y, x.xor(&z));

                for (family_index, probabilities) in families.exclusive.into_iter().enumerate() {
                    let channel_weight = probabilities.total();
                    let mut exclusive = BTreeMap::new();
                    for (mechanism, probability) in [
                        (x.clone(), probabilities.px),
                        (y.clone(), probabilities.py),
                        (z.clone(), probabilities.pz),
                    ] {
                        if mechanism.is_empty() || probability == 0.0 {
                            continue;
                        }
                        *exclusive.entry(mechanism).or_insert(0.0) += probability;
                    }
                    let context = format!("location {loc_idx} exclusive family {family_index}");
                    let fit = fit_exclusive_signatures(exclusive, DemMechanism::xor, &context)
                        .map_err(|error| {
                            super::DemBuilderError::ConfigurationError(error.to_string())
                        })?;
                    for (mechanism, probability) in fit.mechanisms {
                        aggregated.entry(mechanism).or_default().push(probability);
                    }
                    if let Some((mechanism, magnitude)) = fit.residual {
                        idle_noise_residuals.push(NoiseChannelResidual {
                            location_index: u32::try_from(loc_idx)
                                .expect("fault-location index must fit in residual metadata"),
                            channel_kind: NoiseChannelKind::Idle,
                            effect: mechanism.as_fault_mechanism(),
                            magnitude,
                            channel_weight,
                        });
                    }
                }
                for probabilities in families.independent {
                    for (mechanism, probability) in [
                        (x.clone(), probabilities.px),
                        (y.clone(), probabilities.py),
                        (z.clone(), probabilities.pz),
                    ] {
                        if mechanism.is_empty() || probability == 0.0 {
                            continue;
                        }
                        aggregated.entry(mechanism).or_default().push(probability);
                    }
                }
                continue;
            }

            // Get per-event probabilities based on gate type and noise config
            let gate_kind = gate_noise_kind(loc.gate_type);
            let custom_weights = match gate_kind {
                GateNoiseKind::Single => noise.p1_weights.as_ref(),
                GateNoiseKind::Two => noise.p2_weights.as_ref(),
                _ => None,
            };

            let event_weights: Vec<f64> = if let Some(weights) = custom_weights {
                // Custom per-Pauli weights: p * weight_for(pauli)
                events
                    .iter()
                    .map(|event| {
                        let weight = if gate_kind == GateNoiseKind::Two {
                            weights.two_qubit_weight_for_on(
                                loc.clifford,
                                &event.pauli,
                                [loc.qubits[0], loc.qubits[1]],
                                noise.p2_replacement_approximation,
                            )
                        } else {
                            weights.weight_for(&event.pauli)
                        };
                        p * weight
                    })
                    .collect()
            } else {
                // Default uniform: p / num_events
                // Event count is a small integer; precision loss is not a concern.
                #[allow(clippy::cast_precision_loss)]
                let per_event = p / events.len() as f64;
                vec![per_event; events.len()]
            };

            let channel_kind = if gate_kind == GateNoiseKind::Two {
                NoiseChannelKind::TwoQubitGate
            } else {
                NoiseChannelKind::SingleQubitGate
            };
            let context = format!(
                "{} {} channel at location {loc_idx}",
                channel_kind.as_str(),
                loc.gate_type
            );
            validate_exclusive_probabilities(&event_weights, &context)
                .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;
            let channel_weight = event_weights.iter().sum();
            let mut exclusive = BTreeMap::new();
            for (event, &event_prob) in events.iter().zip(&event_weights) {
                let det_indices: SmallVec<[u32; 4]> = event.detectors.iter().copied().collect();
                let dem_output_indices: SmallVec<[u32; 2]> = event
                    .dem_outputs
                    .iter()
                    .filter_map(|&idx| influence_map.observable_id_for_internal_dem_output(idx))
                    .collect();

                let mech = DemMechanism::new(det_indices, dem_output_indices);
                if !mech.is_empty() && event_prob != 0.0 {
                    *exclusive.entry(mech).or_insert(0.0) += event_prob;
                }
            }
            let fit = fit_exclusive_signatures(exclusive, DemMechanism::xor, &context)
                .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;
            for (mechanism, probability) in fit.mechanisms {
                aggregated.entry(mechanism).or_default().push(probability);
            }
            if let Some((mechanism, magnitude)) = fit.residual {
                idle_noise_residuals.push(NoiseChannelResidual {
                    location_index: u32::try_from(loc_idx)
                        .expect("fault-location index must fit in residual metadata"),
                    channel_kind,
                    effect: mechanism.as_fault_mechanism(),
                    magnitude,
                    channel_weight,
                });
            }
        }

        let num_detectors = influence_map.detectors.len();
        let num_dem_outputs = influence_map.num_dem_outputs();

        let mechanisms = aggregated.into_iter().map(|(mech, mut probabilities)| {
            (
                combine_independent_prob_set(&mut probabilities),
                mech.detectors.to_vec(),
                mech.dem_outputs.to_vec(),
            )
        });

        let mut engine = Self::from_mechanisms(mechanisms, num_detectors, num_dem_outputs);
        engine.idle_noise_residuals = idle_noise_residuals;
        Ok(engine)
    }

    /// Sample a single shot.
    ///
    /// Returns (`detection_events`, `dem_output_flips`) as boolean vectors.
    #[must_use]
    pub fn sample<R: Rng>(&self, rng: &mut R) -> (Vec<bool>, Vec<bool>) {
        let mut det_bits = PackedBits::new(self.num_detectors);
        let mut obs_bits = PackedBits::new(self.num_dem_outputs);

        self.sample_into_packed(&mut det_bits, &mut obs_bits, rng);

        (det_bits.to_vec(), obs_bits.to_vec())
    }

    /// Sample into pre-allocated packed bit arrays.
    ///
    /// Uses precomputed u64 thresholds for fast integer comparison.
    #[inline]
    fn sample_into_packed<R: Rng>(
        &self,
        det_bits: &mut PackedBits,
        obs_bits: &mut PackedBits,
        rng: &mut R,
    ) {
        det_bits.clear();
        obs_bits.clear();

        let num_mechanisms = self.thresholds.len();

        for i in 0..num_mechanisms {
            // Fast integer comparison with precomputed threshold
            if rng.check_probability(self.thresholds[i]) {
                // Mechanism fired - XOR in detector/`L<n>` target effects
                let det_start = self.detector_offsets[i] as usize;
                let det_end = self.detector_offsets[i + 1] as usize;
                for &d in &self.detector_data[det_start..det_end] {
                    det_bits.flip(d as usize);
                }

                let obs_start = self.dem_output_offsets[i] as usize;
                let obs_end = self.dem_output_offsets[i + 1] as usize;
                for &o in &self.dem_output_data[obs_start..obs_end] {
                    obs_bits.flip(o as usize);
                }
            }
        }
    }

    /// Sample multiple shots.
    ///
    /// Uses geometric skip sampling internally — O(fired mechanisms) per
    /// shot instead of O(all mechanisms). Automatically converts from
    /// columnar bit-packed format to row-major `Vec<bool>`.
    ///
    /// Returns (`all_detection_events`, `all_dem_output_flips`).
    #[must_use]
    pub fn sample_batch<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> (Vec<Vec<bool>>, Vec<Vec<bool>>) {
        if num_shots == 0 {
            return (vec![], vec![]);
        }

        // Sample using geometric skip (fast at low error rates).
        let (det_columns, obs_columns) = self.sample_batch_columnar_geometric(num_shots, rng);

        // Convert columnar bit-packed → row-major Vec<bool>.
        let mut all_det_events: Vec<Vec<bool>> = (0..num_shots)
            .map(|_| vec![false; self.num_detectors])
            .collect();
        let mut all_obs_flips: Vec<Vec<bool>> = (0..num_shots)
            .map(|_| vec![false; self.num_dem_outputs])
            .collect();

        for (det_idx, col) in det_columns.iter().enumerate() {
            for (word_idx, &word) in col.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let base_shot = word_idx * BITS_PER_WORD;
                let mut w = word;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    let shot = base_shot + bit;
                    if shot < num_shots {
                        all_det_events[shot][det_idx] = true;
                    }
                    w &= w - 1;
                }
            }
        }

        for (obs_idx, col) in obs_columns.iter().enumerate() {
            for (word_idx, &word) in col.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let base_shot = word_idx * BITS_PER_WORD;
                let mut w = word;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    let shot = base_shot + bit;
                    if shot < num_shots {
                        all_obs_flips[shot][obs_idx] = true;
                    }
                    w &= w - 1;
                }
            }
        }

        (all_det_events, all_obs_flips)
    }

    /// Compute statistics without storing individual shots.
    ///
    /// This is the recommended method for threshold estimation. It automatically
    /// selects the best algorithm based on DEM size and error rates:
    /// - Uses parallel processing for larger DEMs (>50 mechanisms)
    /// - Uses geometric sampling for low error rates (p < 0.01)
    /// - Uses SIMD sampling for higher error rates
    ///
    /// # Arguments
    /// * `num_shots` - Number of shots to sample
    /// * `seed` - Random seed for reproducibility. Results reproduce for a fixed
    ///   Rayon thread count: the parallel path splits shots into chunks sized by
    ///   the thread count, so results can differ between thread counts.
    #[must_use]
    pub fn sample_statistics(&self, num_shots: usize, seed: u64) -> SamplingStatistics {
        if num_shots == 0 || self.thresholds.is_empty() {
            return SamplingStatistics::new(num_shots);
        }

        let num_mechanisms = self.thresholds.len();

        // Use parallel for larger problems (amortizes thread overhead)
        if num_mechanisms >= 50 && num_shots >= 1000 {
            return self.sample_statistics_parallel(num_shots, seed);
        }

        // For smaller problems, use single-threaded auto-selection
        let mut rng = PecosRng::seed_from_u64(seed);
        self.sample_statistics_auto_internal(&mut rng, num_shots)
    }

    /// Compute statistics where only the specified DEM outputs count as observables.
    ///
    /// The sampler still reports per-DEM-output flip counts for every `L<n>`
    /// output. `logical_error_count` and `undetectable_count` are computed
    /// from the selected observable outputs only, so unmeasured tracked
    /// Paulis do not affect decoder-style observable statistics.
    #[must_use]
    pub fn sample_statistics_for_observable_indices(
        &self,
        num_shots: usize,
        seed: u64,
        observable_indices: &[usize],
    ) -> SamplingStatistics {
        if self.all_dem_outputs_selected(observable_indices) {
            return self.sample_statistics(num_shots, seed);
        }

        let mut rng = PecosRng::seed_from_u64(seed);
        self.sample_statistics_with_rng_for_observable_indices(
            num_shots,
            &mut rng,
            observable_indices,
        )
    }

    /// Compute statistics with a user-provided RNG.
    ///
    /// Use this when you need control over the random number generator,
    /// such as for reproducibility with a specific RNG state.
    /// For most use cases, prefer `sample_statistics` which auto-selects
    /// the best algorithm.
    #[must_use]
    pub fn sample_statistics_with_rng<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> SamplingStatistics {
        if num_shots == 0 || self.thresholds.is_empty() {
            return SamplingStatistics::new(num_shots);
        }
        self.sample_statistics_auto_internal(rng, num_shots)
    }

    /// Compute statistics with a user-provided RNG and explicit observable DEM-output indices.
    #[must_use]
    pub fn sample_statistics_with_rng_for_observable_indices<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
        observable_indices: &[usize],
    ) -> SamplingStatistics {
        if self.all_dem_outputs_selected(observable_indices) {
            return self.sample_statistics_with_rng(num_shots, rng);
        }
        if num_shots == 0 || self.thresholds.is_empty() {
            return SamplingStatistics::with_channels(
                num_shots,
                self.num_detectors,
                self.num_dem_outputs,
            );
        }

        let (det_columns, dem_output_columns) =
            self.sample_batch_columnar_geometric(num_shots, rng);
        Self::compute_statistics_from_columns_for_observables(
            &det_columns,
            &dem_output_columns,
            num_shots,
            observable_indices,
        )
    }

    fn all_dem_outputs_selected(&self, observable_indices: &[usize]) -> bool {
        observable_indices.len() == self.num_dem_outputs
            && observable_indices
                .iter()
                .copied()
                .eq(0..self.num_dem_outputs)
    }

    /// Internal: sample statistics using the most efficient method.
    ///
    /// Uses chunked processing for large working sets (>6 MB) to improve cache
    /// locality, otherwise uses direct processing.
    fn sample_statistics_auto_internal<R: Rng>(
        &self,
        rng: &mut R,
        num_shots: usize,
    ) -> SamplingStatistics {
        // Use chunked processing for better cache efficiency on large problems
        self.sample_statistics_chunked(num_shots, rng)
    }

    /// Optimized statistics sampling using flat array layout.
    ///
    /// This method provides faster sampling than nested Vec<Vec<u64>> by:
    /// - Using a flat contiguous array for detector/`L<n>` target columns
    /// - Better cache locality due to predictable memory access patterns
    ///
    /// This method is semantically equivalent to the columnar methods.
    fn sample_statistics_direct<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> SamplingStatistics {
        let num_words = num_shots.div_ceil(BITS_PER_WORD);
        let num_mechanisms = self.thresholds.len();

        // Flat array for detector columns: det_data[det_idx * num_words + word_idx]
        // XOR semantics required for correct detector behavior
        let mut det_data: Vec<u64> = vec![0u64; self.num_detectors * num_words];

        // Flat array for `L<n>` target columns (XOR semantics)
        // Layout: obs_data[obs_idx * num_words + word_idx]
        let mut obs_data: Vec<u64> = vec![0u64; self.num_dem_outputs * num_words];

        for mech_idx in 0..num_mechanisms {
            let threshold = self.thresholds[mech_idx];
            if threshold == 0 {
                continue;
            }

            let det_start = self.detector_offsets[mech_idx] as usize;
            let det_end = self.detector_offsets[mech_idx + 1] as usize;
            let obs_start = self.dem_output_offsets[mech_idx] as usize;
            let obs_end = self.dem_output_offsets[mech_idx + 1] as usize;

            // Skip if mechanism affects nothing
            if det_start == det_end && obs_start == obs_end {
                continue;
            }

            let inv_log = self.inv_log_1_minus_p[mech_idx];

            let mut shot = 0usize;
            while shot < num_shots {
                #[allow(clippy::cast_precision_loss)]
                let u = (rng.next_u64() as f64) / (u64::MAX as f64);
                let u = if u == 0.0 { f64::MIN_POSITIVE } else { u };
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let skip = (u.ln() * inv_log).floor() as usize;

                shot += skip;
                if shot >= num_shots {
                    break;
                }

                let word_idx = shot / BITS_PER_WORD;
                let bit_idx = shot % BITS_PER_WORD;
                let mask = 1u64 << bit_idx;

                // XOR each affected detector (correct XOR semantics)
                for &d in &self.detector_data[det_start..det_end] {
                    let idx = d as usize * num_words + word_idx;
                    det_data[idx] ^= mask;
                }

                // XOR each affected observable
                for &o in &self.dem_output_data[obs_start..obs_end] {
                    let idx = o as usize * num_words + word_idx;
                    obs_data[idx] ^= mask;
                }

                shot += 1;
            }
        }

        // Compute syndrome mask by ORing all detector columns
        let mut syndrome_words = vec![0u64; num_words];
        for det_idx in 0..self.num_detectors {
            let base = det_idx * num_words;
            for word_idx in 0..num_words {
                syndrome_words[word_idx] |= det_data[base + word_idx];
            }
        }

        // Compute logical-error mask by ORing all selected standard observable columns.
        let mut observable_words = vec![0u64; num_words];
        for obs_idx in 0..self.num_dem_outputs {
            let base = obs_idx * num_words;
            for word_idx in 0..num_words {
                observable_words[word_idx] |= obs_data[base + word_idx];
            }
        }

        // Count statistics
        let mut stats =
            SamplingStatistics::with_channels(num_shots, self.num_detectors, self.num_dem_outputs);

        // Per-channel counts (cheap -- data is already in cache from the OR passes above)
        for (det_idx, detector_count) in stats.per_detector.iter_mut().enumerate() {
            let base = det_idx * num_words;
            let mut count = 0usize;
            for word_idx in 0..num_words {
                let valid_bits = if word_idx == num_words - 1 {
                    let remaining = num_shots % BITS_PER_WORD;
                    if remaining == 0 {
                        !0u64
                    } else {
                        (1u64 << remaining) - 1
                    }
                } else {
                    !0u64
                };
                count += (det_data[base + word_idx] & valid_bits).count_ones() as usize;
            }
            *detector_count = count;
        }

        for (obs_idx, output_count) in stats.per_dem_output.iter_mut().enumerate() {
            let base = obs_idx * num_words;
            let mut count = 0usize;
            for word_idx in 0..num_words {
                let valid_bits = if word_idx == num_words - 1 {
                    let remaining = num_shots % BITS_PER_WORD;
                    if remaining == 0 {
                        !0u64
                    } else {
                        (1u64 << remaining) - 1
                    }
                } else {
                    !0u64
                };
                count += (obs_data[base + word_idx] & valid_bits).count_ones() as usize;
            }
            *output_count = count;
        }

        // Aggregate counts
        for word_idx in 0..num_words {
            let syndrome = syndrome_words[word_idx];
            let observable = observable_words[word_idx];

            let valid_bits = if word_idx == num_words - 1 {
                let remaining = num_shots % BITS_PER_WORD;
                if remaining == 0 {
                    !0u64
                } else {
                    (1u64 << remaining) - 1
                }
            } else {
                !0u64
            };

            let syndrome_masked = syndrome & valid_bits;
            let observable_masked = observable & valid_bits;

            stats.syndrome_count += syndrome_masked.count_ones() as usize;
            stats.logical_error_count += observable_masked.count_ones() as usize;
            stats.undetectable_count +=
                (observable_masked & !syndrome_masked).count_ones() as usize;
        }

        stats
    }

    /// Compute optimal chunk size for cache-friendly processing.
    ///
    /// Returns the number of shots per chunk that keeps the detector buffer
    /// within the target cache size (L3). Returns `None` if the buffer is already
    /// small enough that chunking wouldn't help.
    fn optimal_chunk_size(&self, num_shots: usize) -> Option<usize> {
        // Calculate full buffer size: (num_detectors + num_dem_outputs) * num_words * 8 bytes
        let num_words = num_shots.div_ceil(BITS_PER_WORD);
        let full_buffer_bytes = (self.num_detectors + self.num_dem_outputs) * num_words * 8;

        // Only chunk if buffer exceeds target cache size
        if full_buffer_bytes <= TARGET_CHUNK_BUFFER_BYTES {
            return None;
        }

        // Calculate chunk size that fits in cache
        // Buffer = (num_detectors + num_dem_outputs) * (chunk_shots / 64) * 8
        // chunk_shots = TARGET * 64 / ((num_detectors + num_dem_outputs) * 8)
        let total_columns = self.num_detectors + self.num_dem_outputs;
        if total_columns == 0 {
            return None;
        }

        let chunk_shots = (TARGET_CHUNK_BUFFER_BYTES * BITS_PER_WORD) / (total_columns * 8);

        // Minimum chunk size to avoid excessive overhead
        let chunk_shots = chunk_shots.max(1000);

        // Round to word boundary for efficiency
        let chunk_shots = (chunk_shots / BITS_PER_WORD) * BITS_PER_WORD;
        let chunk_shots = chunk_shots.max(BITS_PER_WORD);

        // Only chunk if we'd have at least 2 chunks
        if chunk_shots >= num_shots {
            None
        } else {
            Some(chunk_shots)
        }
    }

    /// Optimized statistics sampling with chunked processing for cache efficiency.
    ///
    /// When the working set exceeds L3 cache, this method processes shots in
    /// chunks to improve cache locality, providing ~1.5x speedup for large
    /// problem sizes.
    fn sample_statistics_chunked<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> SamplingStatistics {
        let Some(chunk_size) = self.optimal_chunk_size(num_shots) else {
            return self.sample_statistics_direct(num_shots, rng);
        };

        let mut total_stats =
            SamplingStatistics::with_channels(num_shots, self.num_detectors, self.num_dem_outputs);
        let mut shot_offset = 0;

        while shot_offset < num_shots {
            let chunk_shots = (num_shots - shot_offset).min(chunk_size);
            let chunk_stats = self.sample_statistics_direct(chunk_shots, rng);

            total_stats.syndrome_count += chunk_stats.syndrome_count;
            total_stats.logical_error_count += chunk_stats.logical_error_count;
            total_stats.undetectable_count += chunk_stats.undetectable_count;
            for (total, chunk) in total_stats
                .per_detector
                .iter_mut()
                .zip(&chunk_stats.per_detector)
            {
                *total += chunk;
            }
            for (total, chunk) in total_stats
                .per_dem_output
                .iter_mut()
                .zip(&chunk_stats.per_dem_output)
            {
                *total += chunk;
            }

            shot_offset += chunk_shots;
        }

        total_stats
    }

    /// Original row-major statistics (for benchmarking comparison).
    #[must_use]
    #[doc(hidden)]
    pub fn sample_statistics_row_major<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> SamplingStatistics {
        let mut stats =
            SamplingStatistics::with_channels(num_shots, self.num_detectors, self.num_dem_outputs);

        let mut det_bits = PackedBits::new(self.num_detectors);
        let mut obs_bits = PackedBits::new(self.num_dem_outputs);

        for _ in 0..num_shots {
            self.sample_into_packed(&mut det_bits, &mut obs_bits, rng);

            let has_syndrome = det_bits.any();
            let has_observable_error = obs_bits.any();

            if has_observable_error {
                stats.logical_error_count += 1;
            }
            if has_syndrome {
                stats.syndrome_count += 1;
            }
            if has_observable_error && !has_syndrome {
                stats.undetectable_count += 1;
            }

            // Per-channel counts
            for (i, count) in stats.per_detector.iter_mut().enumerate() {
                if det_bits.get(i) {
                    *count += 1;
                }
            }
            for (i, count) in stats.per_dem_output.iter_mut().enumerate() {
                if obs_bits.get(i) {
                    *count += 1;
                }
            }
        }

        stats
    }

    // ========================================================================
    // Columnar/SIMD-optimized batch sampling
    // ========================================================================

    /// Sample multiple shots using columnar layout for better performance.
    ///
    /// This method processes all shots for each mechanism at once, enabling:
    /// - Bulk random number generation (64 shots per u64)
    /// - Better cache locality for threshold comparisons
    /// - Vectorized XOR operations on detector/`L<n>` target columns
    ///
    /// Returns columnar bit-packed results: (detector_columns, observable_columns)
    /// where each column is a Vec<u64> with bit i of word w = shot w*64 + i.
    #[must_use]
    #[doc(hidden)]
    pub fn sample_batch_columnar<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> (Vec<Vec<u64>>, Vec<Vec<u64>>) {
        if num_shots == 0 {
            return (
                vec![vec![]; self.num_detectors],
                vec![vec![]; self.num_dem_outputs],
            );
        }

        let num_words = num_shots.div_ceil(BITS_PER_WORD);

        // Initialize detector and `L<n>` target columns (all zeros)
        let mut det_columns: Vec<Vec<u64>> = (0..self.num_detectors)
            .map(|_| vec![0u64; num_words])
            .collect();
        let mut obs_columns: Vec<Vec<u64>> = (0..self.num_dem_outputs)
            .map(|_| vec![0u64; num_words])
            .collect();

        // Pre-allocate random number buffer for bulk generation
        let mut random_words = vec![0u64; num_words];

        // Process each mechanism
        for mech_idx in 0..self.thresholds.len() {
            let threshold = self.thresholds[mech_idx];

            // Skip mechanisms that never fire (threshold == 0)
            if threshold == 0 {
                continue;
            }

            // Generate bulk random numbers for this mechanism
            rng.fill_u64(&mut random_words);

            // For each word, check threshold and apply effects
            for word_idx in 0..num_words {
                let random = random_words[word_idx];

                // Check if this mechanism fires for any shot in this word
                // For low error rates, we can skip most words
                if random >= threshold {
                    continue;
                }

                // This mechanism fires - XOR its effects into detector columns
                let det_start = self.detector_offsets[mech_idx] as usize;
                let det_end = self.detector_offsets[mech_idx + 1] as usize;
                for &d in &self.detector_data[det_start..det_end] {
                    det_columns[d as usize][word_idx] ^= !0u64;
                }

                // XOR effects into `L<n>` target columns
                let obs_start = self.dem_output_offsets[mech_idx] as usize;
                let obs_end = self.dem_output_offsets[mech_idx + 1] as usize;
                for &o in &self.dem_output_data[obs_start..obs_end] {
                    obs_columns[o as usize][word_idx] ^= !0u64;
                }
            }
        }

        (det_columns, obs_columns)
    }

    /// Sample multiple shots using per-shot threshold checking with columnar output.
    ///
    /// This is the accurate columnar implementation where each shot has independent
    /// random draws for each mechanism (matching the row-major sampling semantics).
    #[must_use]
    #[doc(hidden)]
    pub fn sample_batch_columnar_accurate<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> (Vec<Vec<u64>>, Vec<Vec<u64>>) {
        if num_shots == 0 {
            return (
                vec![vec![]; self.num_detectors],
                vec![vec![]; self.num_dem_outputs],
            );
        }

        let num_words = num_shots.div_ceil(BITS_PER_WORD);

        // Initialize detector and `L<n>` target columns (all zeros)
        let mut det_columns: Vec<Vec<u64>> = (0..self.num_detectors)
            .map(|_| vec![0u64; num_words])
            .collect();
        let mut obs_columns: Vec<Vec<u64>> = (0..self.num_dem_outputs)
            .map(|_| vec![0u64; num_words])
            .collect();

        // Process each mechanism - generate one random per shot
        for mech_idx in 0..self.thresholds.len() {
            let threshold = self.thresholds[mech_idx];

            // Skip mechanisms that never fire
            if threshold == 0 {
                continue;
            }

            // Get detector/`L<n>` target indices for this mechanism
            let det_start = self.detector_offsets[mech_idx] as usize;
            let det_end = self.detector_offsets[mech_idx + 1] as usize;
            let obs_start = self.dem_output_offsets[mech_idx] as usize;
            let obs_end = self.dem_output_offsets[mech_idx + 1] as usize;

            // For each word (64 shots), generate random bits and check threshold
            for word_idx in 0..num_words {
                let mut fired_mask = 0u64;

                // Check threshold for each bit position in the word
                let shots_in_word = if word_idx == num_words - 1 {
                    let remaining = num_shots % BITS_PER_WORD;
                    if remaining == 0 {
                        BITS_PER_WORD
                    } else {
                        remaining
                    }
                } else {
                    BITS_PER_WORD
                };

                for bit in 0..shots_in_word {
                    if rng.next_u64() < threshold {
                        fired_mask |= 1u64 << bit;
                    }
                }

                // Skip if no shots fired
                if fired_mask == 0 {
                    continue;
                }

                // XOR the fired mask into affected detector columns
                for &d in &self.detector_data[det_start..det_end] {
                    det_columns[d as usize][word_idx] ^= fired_mask;
                }

                // XOR the fired mask into affected `L<n>` target columns
                for &o in &self.dem_output_data[obs_start..obs_end] {
                    obs_columns[o as usize][word_idx] ^= fired_mask;
                }
            }
        }

        (det_columns, obs_columns)
    }

    /// Compute statistics using columnar sampling (faster for large shot counts).
    ///
    /// This is more efficient than `sample_statistics` for large numbers of shots
    /// because it uses bulk random number generation and vectorized operations.
    #[must_use]
    #[doc(hidden)]
    pub fn sample_statistics_columnar<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> SamplingStatistics {
        let (det_columns, obs_columns) = self.sample_batch_columnar_accurate(num_shots, rng);

        let num_words = num_shots.div_ceil(BITS_PER_WORD);
        let mut stats = SamplingStatistics::new(num_shots);

        // OR all detector columns to get syndrome mask
        let mut syndrome_words = vec![0u64; num_words];
        for col in &det_columns {
            for (i, &word) in col.iter().enumerate() {
                syndrome_words[i] |= word;
            }
        }

        // OR all standard observable columns to get a logical-error mask.
        let mut observable_words = vec![0u64; num_words];
        for col in &obs_columns {
            for (i, &word) in col.iter().enumerate() {
                observable_words[i] |= word;
            }
        }

        // Count shots with syndrome, logical error, undetectable error
        for word_idx in 0..num_words {
            let syndrome = syndrome_words[word_idx];
            let observable = observable_words[word_idx];

            // Mask out unused bits in the last word
            let valid_bits = if word_idx == num_words - 1 {
                let remaining = num_shots % BITS_PER_WORD;
                if remaining == 0 {
                    !0u64
                } else {
                    (1u64 << remaining) - 1
                }
            } else {
                !0u64
            };

            let syndrome_masked = syndrome & valid_bits;
            let observable_masked = observable & valid_bits;

            stats.syndrome_count += syndrome_masked.count_ones() as usize;
            stats.logical_error_count += observable_masked.count_ones() as usize;
            stats.undetectable_count +=
                (observable_masked & !syndrome_masked).count_ones() as usize;
        }

        stats
    }

    // ========================================================================
    // Experimental optimizations for benchmarking
    // ========================================================================

    /// SIMD-optimized columnar sampling using u64x4 (256-bit vectors).
    ///
    /// Processes 4 u64 words (256 shots) at a time for better throughput.
    #[must_use]
    #[doc(hidden)]
    pub fn sample_batch_columnar_simd<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> (Vec<Vec<u64>>, Vec<Vec<u64>>) {
        if num_shots == 0 {
            return (
                vec![vec![]; self.num_detectors],
                vec![vec![]; self.num_dem_outputs],
            );
        }

        let num_words = num_shots.div_ceil(BITS_PER_WORD);
        let num_simd_words = num_words.div_ceil(4);

        // Initialize detector and `L<n>` target columns as SIMD vectors
        let mut det_columns: Vec<Vec<u64x4>> = (0..self.num_detectors)
            .map(|_| vec![u64x4::ZERO; num_simd_words])
            .collect();
        let mut obs_columns: Vec<Vec<u64x4>> = (0..self.num_dem_outputs)
            .map(|_| vec![u64x4::ZERO; num_simd_words])
            .collect();

        // Pre-allocate random buffer for bulk generation - need one random per shot
        let mut random_buffer = vec![0u64; num_shots];

        // Process each mechanism
        for mech_idx in 0..self.thresholds.len() {
            let threshold = self.thresholds[mech_idx];

            if threshold == 0 {
                continue;
            }

            // Get detector/`L<n>` target indices for this mechanism
            let det_start = self.detector_offsets[mech_idx] as usize;
            let det_end = self.detector_offsets[mech_idx + 1] as usize;
            let obs_start = self.dem_output_offsets[mech_idx] as usize;
            let obs_end = self.dem_output_offsets[mech_idx + 1] as usize;

            // Generate all random numbers for this mechanism at once
            // Use fill_u64 from RngProbabilityExt for potentially optimized bulk generation
            rng.fill_u64(&mut random_buffer);

            for simd_idx in 0..num_simd_words {
                let base = simd_idx * 4;

                // Load 4 random values and compare with threshold
                // For each of 4 u64 positions, we need to check 64 shots
                let mut fired_masks = [0u64; 4];

                for (lane, fired_mask) in fired_masks.iter_mut().enumerate() {
                    let word_idx = base + lane;
                    if word_idx >= num_words {
                        break;
                    }

                    // Determine shots in this word
                    let shots_in_word = if word_idx == num_words - 1 {
                        let remaining = num_shots % BITS_PER_WORD;
                        if remaining == 0 {
                            BITS_PER_WORD
                        } else {
                            remaining
                        }
                    } else {
                        BITS_PER_WORD
                    };

                    // Check each shot in this word
                    // Note: We still need per-shot RNG for accurate sampling
                    let word_base = word_idx * BITS_PER_WORD;
                    for bit in 0..shots_in_word {
                        let rand_idx = word_base + bit;
                        if rand_idx < random_buffer.len() && random_buffer[rand_idx] < threshold {
                            *fired_mask |= 1u64 << bit;
                        }
                    }
                }

                let fired_vec = u64x4::new(fired_masks);

                // Skip if no shots fired in this SIMD word
                if fired_vec == u64x4::ZERO {
                    continue;
                }

                // XOR into affected detector columns
                for &d in &self.detector_data[det_start..det_end] {
                    det_columns[d as usize][simd_idx] ^= fired_vec;
                }

                // XOR into affected `L<n>` target columns
                for &o in &self.dem_output_data[obs_start..obs_end] {
                    obs_columns[o as usize][simd_idx] ^= fired_vec;
                }
            }
        }

        // Convert SIMD columns back to Vec<u64>
        let det_result: Vec<Vec<u64>> = det_columns
            .into_iter()
            .map(|col| {
                let mut result = Vec::with_capacity(num_words);
                for simd_word in col {
                    let arr = simd_word.to_array();
                    for &val in &arr {
                        if result.len() < num_words {
                            result.push(val);
                        }
                        if result.len() >= num_words {
                            break;
                        }
                    }
                }
                result.truncate(num_words);
                result
            })
            .collect();

        let obs_result: Vec<Vec<u64>> = obs_columns
            .into_iter()
            .map(|col| {
                let mut result = Vec::with_capacity(num_words);
                for simd_word in col {
                    let arr = simd_word.to_array();
                    for &val in &arr {
                        if result.len() < num_words {
                            result.push(val);
                        }
                        if result.len() >= num_words {
                            break;
                        }
                    }
                }
                result.truncate(num_words);
                result
            })
            .collect();

        (det_result, obs_result)
    }

    /// Geometric skip optimized sampling for sparse events.
    ///
    /// Uses geometric distribution to skip directly to firing shots,
    /// which is much faster for low error rates (p << 1).
    #[must_use]
    #[doc(hidden)]
    pub fn sample_batch_columnar_geometric<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> (Vec<Vec<u64>>, Vec<Vec<u64>>) {
        if num_shots == 0 {
            return (
                vec![vec![]; self.num_detectors],
                vec![vec![]; self.num_dem_outputs],
            );
        }

        let num_words = num_shots.div_ceil(BITS_PER_WORD);

        // Initialize detector and `L<n>` target columns
        let mut det_columns: Vec<Vec<u64>> = (0..self.num_detectors)
            .map(|_| vec![0u64; num_words])
            .collect();
        let mut obs_columns: Vec<Vec<u64>> = (0..self.num_dem_outputs)
            .map(|_| vec![0u64; num_words])
            .collect();

        // Process each mechanism using geometric sampling
        for mech_idx in 0..self.thresholds.len() {
            let threshold = self.thresholds[mech_idx];

            if threshold == 0 {
                continue;
            }

            // Get detector/`L<n>` target indices
            let det_start = self.detector_offsets[mech_idx] as usize;
            let det_end = self.detector_offsets[mech_idx + 1] as usize;
            let obs_start = self.dem_output_offsets[mech_idx] as usize;
            let obs_end = self.dem_output_offsets[mech_idx + 1] as usize;

            // Use precomputed 1/ln(1-p) for geometric sampling
            let inv_log = self.inv_log_1_minus_p[mech_idx];

            let mut shot = 0usize;
            while shot < num_shots {
                // Sample geometric skip: skip = floor(ln(U) * inv_log)
                #[allow(clippy::cast_precision_loss)]
                let u = (rng.next_u64() as f64) / (u64::MAX as f64);
                // Avoid log(0)
                let u = if u == 0.0 { f64::MIN_POSITIVE } else { u };
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let skip = (u.ln() * inv_log).floor() as usize;

                shot += skip;
                if shot >= num_shots {
                    break;
                }

                // This shot fires - set the bit
                let word_idx = shot / BITS_PER_WORD;
                let bit_idx = shot % BITS_PER_WORD;
                let mask = 1u64 << bit_idx;

                for &d in &self.detector_data[det_start..det_end] {
                    det_columns[d as usize][word_idx] ^= mask;
                }

                for &o in &self.dem_output_data[obs_start..obs_end] {
                    obs_columns[o as usize][word_idx] ^= mask;
                }

                shot += 1; // Move to next shot after firing
            }
        }

        (det_columns, obs_columns)
    }

    /// Statistics using SIMD columnar sampling.
    #[must_use]
    #[doc(hidden)]
    pub fn sample_statistics_simd<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> SamplingStatistics {
        let (det_columns, obs_columns) = self.sample_batch_columnar_simd(num_shots, rng);
        Self::compute_statistics_from_columns(&det_columns, &obs_columns, num_shots)
    }

    /// Statistics using geometric skip sampling.
    #[must_use]
    #[doc(hidden)]
    pub fn sample_statistics_geometric<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> SamplingStatistics {
        let (det_columns, obs_columns) = self.sample_batch_columnar_geometric(num_shots, rng);
        Self::compute_statistics_from_columns(&det_columns, &obs_columns, num_shots)
    }

    // ========================================================================
    // Auto-selection and parallel methods
    // ========================================================================

    /// Compute the average error probability across all mechanisms.
    ///
    /// Used to decide between geometric (low p) and SIMD (high p) sampling.
    #[must_use]
    pub fn average_error_probability(&self) -> f64 {
        if self.thresholds.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0;
        let mut count = 0.0;
        for &threshold in &self.thresholds {
            sum += threshold_to_probability(threshold);
            count += 1.0;
        }
        sum / count
    }

    /// Maximum error probability across all mechanisms.
    #[must_use]
    pub fn max_error_probability(&self) -> f64 {
        self.thresholds
            .iter()
            .map(|&t| threshold_to_probability(t))
            .fold(0.0, f64::max)
    }

    /// Parallel statistics sampling using Rayon.
    ///
    /// For benchmarking. Production code should use `sample_statistics`.
    #[must_use]
    #[doc(hidden)]
    pub fn sample_statistics_parallel(&self, num_shots: usize, seed: u64) -> SamplingStatistics {
        if num_shots == 0 || self.thresholds.is_empty() {
            return SamplingStatistics::new(num_shots);
        }

        // Determine shot chunk size based on cache efficiency
        // Use optimal chunk size if available, otherwise use thread-based chunking
        let num_threads = rayon::current_num_threads();
        let cache_optimal = self.optimal_chunk_size(num_shots).unwrap_or(num_shots);
        let thread_based = (num_shots / num_threads).max(5_000);
        // Use smaller of cache-optimal and thread-based for best performance
        let shots_per_chunk = cache_optimal.min(thread_based).max(1_000);
        let num_chunks = num_shots.div_ceil(shots_per_chunk);

        // Chunk seeds are indexed from a root mixed from `seed`, not from `seed` itself:
        // `nth_derived_seed(s + increment, i)` equals `nth_derived_seed(s, i + 1)` for
        // the SplitMix64 increment, so runs seeded that far apart would share chunks.
        // The mix must be a bijection so distinct seeds keep distinct roots;
        // `PecosRng`'s first output is not one (it maps two seeds to each value).
        let chunk_root = nth_derived_seed(seed, 0);

        // Process shot chunks in parallel
        let partial_stats: Vec<SamplingStatistics> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                // Determine shot range for this chunk
                let start_shot = chunk_idx * shots_per_chunk;
                let end_shot = ((chunk_idx + 1) * shots_per_chunk).min(num_shots);
                let chunk_shots = end_shot - start_shot;

                if chunk_shots == 0 {
                    return SamplingStatistics::new(0);
                }

                // Create thread-local RNG with deterministic seed based on chunk. The
                // SplitMix64 mix leaves no systematic relation between chunk seeds;
                // stepping seeds by its increment made neighbouring chunks share
                // `PecosRng` lanes.
                let chunk_seed = nth_derived_seed(chunk_root, chunk_idx as u64);
                let mut rng = PecosRng::seed_from_u64(chunk_seed);

                // Use geometric sampling for this chunk
                self.sample_statistics_geometric_range(chunk_shots, &mut rng)
            })
            .collect();

        // Sum up partial statistics
        let mut total =
            SamplingStatistics::with_channels(num_shots, self.num_detectors, self.num_dem_outputs);
        for stats in partial_stats {
            total.syndrome_count += stats.syndrome_count;
            total.logical_error_count += stats.logical_error_count;
            total.undetectable_count += stats.undetectable_count;
            for (t, s) in total.per_detector.iter_mut().zip(&stats.per_detector) {
                *t += s;
            }
            for (t, s) in total.per_dem_output.iter_mut().zip(&stats.per_dem_output) {
                *t += s;
            }
        }

        total
    }

    /// Internal helper: geometric statistics for a range of shots.
    ///
    /// Uses direct accumulation for optimal performance (same approach as
    /// `sample_statistics_direct`).
    fn sample_statistics_geometric_range<R: Rng>(
        &self,
        num_shots: usize,
        rng: &mut R,
    ) -> SamplingStatistics {
        // Delegate to direct method - same algorithm, avoids code duplication
        self.sample_statistics_direct(num_shots, rng)
    }

    /// Helper to compute statistics from columnar data.
    fn compute_statistics_from_columns(
        det_columns: &[Vec<u64>],
        obs_columns: &[Vec<u64>],
        num_shots: usize,
    ) -> SamplingStatistics {
        let observable_indices: Vec<usize> = (0..obs_columns.len()).collect();
        Self::compute_statistics_from_columns_for_observables(
            det_columns,
            obs_columns,
            num_shots,
            &observable_indices,
        )
    }

    fn compute_statistics_from_columns_for_observables(
        det_columns: &[Vec<u64>],
        obs_columns: &[Vec<u64>],
        num_shots: usize,
        observable_indices: &[usize],
    ) -> SamplingStatistics {
        let num_words = num_shots.div_ceil(BITS_PER_WORD);
        let mut stats =
            SamplingStatistics::with_channels(num_shots, det_columns.len(), obs_columns.len());

        // Per-channel and aggregate syndrome
        let mut syndrome_words = vec![0u64; num_words];
        for (det_idx, col) in det_columns.iter().enumerate() {
            let mut count = 0usize;
            for (i, &word) in col.iter().enumerate() {
                syndrome_words[i] |= word;
                let valid = if i == num_words - 1 {
                    let r = num_shots % BITS_PER_WORD;
                    if r == 0 { !0u64 } else { (1u64 << r) - 1 }
                } else {
                    !0u64
                };
                count += (word & valid).count_ones() as usize;
            }
            stats.per_detector[det_idx] = count;
        }

        // Per-channel DEM-output counts.
        let mut dem_output_words = vec![vec![0u64; num_words]; obs_columns.len()];
        for (obs_idx, col) in obs_columns.iter().enumerate() {
            let mut count = 0usize;
            for (i, &word) in col.iter().enumerate() {
                dem_output_words[obs_idx][i] = word;
                let valid = if i == num_words - 1 {
                    let r = num_shots % BITS_PER_WORD;
                    if r == 0 { !0u64 } else { (1u64 << r) - 1 }
                } else {
                    !0u64
                };
                count += (word & valid).count_ones() as usize;
            }
            stats.per_dem_output[obs_idx] = count;
        }

        // Aggregate logical-error mask from observables only. Tracked Paulis
        // remain in per_dem_output but do not define decoder failures.
        let mut observable_words = vec![0u64; num_words];
        for &obs_idx in observable_indices {
            if let Some(col) = dem_output_words.get(obs_idx) {
                for (i, &word) in col.iter().enumerate() {
                    observable_words[i] |= word;
                }
            }
        }

        // Aggregate counts
        for word_idx in 0..num_words {
            let syndrome = syndrome_words[word_idx];
            let observable = observable_words[word_idx];

            let valid_bits = if word_idx == num_words - 1 {
                let remaining = num_shots % BITS_PER_WORD;
                if remaining == 0 {
                    !0u64
                } else {
                    (1u64 << remaining) - 1
                }
            } else {
                !0u64
            };

            let syndrome_masked = syndrome & valid_bits;
            let observable_masked = observable & valid_bits;

            stats.syndrome_count += syndrome_masked.count_ones() as usize;
            stats.logical_error_count += observable_masked.count_ones() as usize;
            stats.undetectable_count +=
                (observable_masked & !syndrome_masked).count_ones() as usize;
        }

        stats
    }
}

/// Statistics from sampling.
#[derive(Debug, Clone)]
pub struct SamplingStatistics {
    /// Total number of shots.
    pub total_shots: usize,
    /// Shots with at least one selected observable flip.
    pub logical_error_count: usize,
    /// Shots with at least one detector firing.
    pub syndrome_count: usize,
    /// Shots with an observable flip but no syndrome.
    pub undetectable_count: usize,
    /// Per-detector firing counts (shots where this detector fired).
    pub per_detector: Vec<usize>,
    /// Per-`L<n>` DEM-output flip counts (shots where this `L<n>` output flipped).
    pub per_dem_output: Vec<usize>,
}

impl SamplingStatistics {
    fn new(total_shots: usize) -> Self {
        Self {
            total_shots,
            logical_error_count: 0,
            syndrome_count: 0,
            undetectable_count: 0,
            per_detector: Vec::new(),
            per_dem_output: Vec::new(),
        }
    }

    fn with_channels(total_shots: usize, num_detectors: usize, num_dem_outputs: usize) -> Self {
        Self {
            total_shots,
            logical_error_count: 0,
            syndrome_count: 0,
            undetectable_count: 0,
            per_detector: vec![0; num_detectors],
            per_dem_output: vec![0; num_dem_outputs],
        }
    }

    /// Logical error rate.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn logical_error_rate(&self) -> f64 {
        self.logical_error_count as f64 / self.total_shots as f64
    }

    /// Syndrome rate (fraction of shots with non-trivial syndrome).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn syndrome_rate(&self) -> f64 {
        self.syndrome_count as f64 / self.total_shots as f64
    }

    /// Undetectable error rate.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn undetectable_rate(&self) -> f64 {
        self.undetectable_count as f64 / self.total_shots as f64
    }

    /// Per-detector firing rates.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn detector_rates(&self) -> Vec<f64> {
        let n = self.total_shots as f64;
        self.per_detector.iter().map(|&c| c as f64 / n).collect()
    }

    /// Per-`L<n>` DEM-output flip rates.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn dem_output_rates(&self) -> Vec<f64> {
        let n = self.total_shots as f64;
        self.per_dem_output.iter().map(|&c| c as f64 / n).collect()
    }

    /// Per-`L<n>` DEM-output flip counts.
    #[must_use]
    pub fn dem_output_counts(&self) -> &[usize] {
        &self.per_dem_output
    }

    /// Per-observable flip counts selected from standard `L<n>` observable columns.
    #[must_use]
    pub fn observable_counts(&self, observable_indices: &[usize]) -> Vec<usize> {
        observable_indices
            .iter()
            .filter_map(|&idx| self.per_dem_output.get(idx).copied())
            .collect()
    }

    /// Per-observable flip rates selected from standard `L<n>` observable columns.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn logical_rates(&self, observable_indices: &[usize]) -> Vec<f64> {
        let n = self.total_shots as f64;
        self.observable_counts(observable_indices)
            .into_iter()
            .map(|c| c as f64 / n)
            .collect()
    }
}

// ============================================================================
// DEM Sampler Builder
// ============================================================================

/// Builder for [`SamplingEngine`].
///
/// Constructs a [`SamplingEngine`] from a fault influence map, noise parameters,
/// and explicit detector/standard observable `L<n>` definitions.
pub(crate) struct SamplingEngineBuilder<'a> {
    /// Optional per-gate-type noise specification. If set, overrides the
    /// uniform scalar `p1, p2` for any gate type present in its maps.
    /// Measurement / prep errors come from the scalar `p_meas` / `p_prep`
    /// or the per-qubit overrides in the per-gate spec.
    per_gate: Option<PerGateTypeNoise>,
    influence_map: &'a DagFaultInfluenceMap,
    p1: f64,
    p1_gate_rates: BTreeMap<GateType, f64>,
    p2: f64,
    p2_gate_rates: BTreeMap<GateType, f64>,
    p_meas: f64,
    measurement_noise_kind: MeasurementNoiseKind,
    noise_kind_explicit: bool,
    p_prep: f64,
    p1_weights: Option<PauliWeights>,
    p2_weights: Option<PauliWeights>,
    p2_replacement_approximation: ReplacementBranchApproximation,
    idle_noise: Option<NoiseConfig>,
    detector_records: Vec<Vec<i32>>,
    observable_records: Vec<Vec<i32>>,
    detectors_json: Option<String>,
    observables_json: Option<String>,
}

struct FaultMechanismContext<'a> {
    influence_observable_ids: &'a BTreeSet<u32>,
    num_measurements: usize,
}

impl<'a> SamplingEngineBuilder<'a> {
    /// Create a new builder from an influence map.
    #[must_use]
    pub fn new(influence_map: &'a DagFaultInfluenceMap) -> Self {
        Self {
            influence_map,
            p1: 0.01,
            p1_gate_rates: BTreeMap::new(),
            p2: 0.01,
            p2_gate_rates: BTreeMap::new(),
            p_meas: 0.01,
            measurement_noise_kind: MeasurementNoiseKind::default(),
            noise_kind_explicit: false,
            p_prep: 0.01,
            p1_weights: None,
            p2_weights: None,
            p2_replacement_approximation: ReplacementBranchApproximation::default(),
            idle_noise: None,
            per_gate: None,
            detector_records: Vec::new(),
            observable_records: Vec::new(),
            detectors_json: None,
            observables_json: None,
        }
    }

    /// Set uniform-depolarizing noise parameters.
    ///
    /// Replaces the scalar configuration, including any explicit measurement-noise
    /// kind. An attached per-gate configuration supplies its base kind in either
    /// setter order; without one, the kind defaults to `StateFlip`.
    #[must_use]
    pub fn with_noise(mut self, p1: f64, p2: f64, p_meas: f64, p_prep: f64) -> Self {
        self.p1 = p1;
        self.p1_gate_rates.clear();
        self.p2 = p2;
        self.p2_gate_rates.clear();
        self.p_meas = p_meas;
        self.measurement_noise_kind = self
            .per_gate
            .as_ref()
            .map_or_else(MeasurementNoiseKind::default, |config| {
                config.base.measurement_noise_kind
            });
        self.noise_kind_explicit = false;
        self.p_prep = p_prep;
        self.p1_weights = None;
        self.p2_weights = None;
        self.p2_replacement_approximation = ReplacementBranchApproximation::default();
        self.idle_noise = None;
        self
    }

    /// Set the full noise model, including biased Pauli weights.
    ///
    /// When combined with `with_per_gate_noise`, both configurations must use
    /// the same `measurement_noise_kind`; build rejects a mismatch in either order.
    #[must_use]
    pub fn with_noise_config(mut self, noise: NoiseConfig) -> Self {
        self.p1 = noise.p1;
        self.p1_gate_rates = noise.p1_gate_rates.clone();
        self.p2 = noise.p2;
        self.p2_gate_rates = noise.p2_gate_rates.clone();
        self.p_meas = noise.p_meas;
        self.measurement_noise_kind = noise.measurement_noise_kind;
        self.noise_kind_explicit = true;
        self.p_prep = noise.p_prep;
        self.p1_weights.clone_from(&noise.p1_weights);
        self.p2_weights.clone_from(&noise.p2_weights);
        self.p2_replacement_approximation = noise.p2_replacement_approximation;
        self.idle_noise = noise.idle_noise_request().is_some().then_some(noise);
        self
    }

    /// Set idle gate noise rate.
    #[must_use]
    pub fn with_idle_noise(mut self, p_idle: f64) -> Self {
        self.idle_noise = Some(NoiseConfig::new(0.0, 0.0, 0.0, 0.0).set_idle(p_idle));
        self
    }

    /// Set the full idle-noise model for idle gates.
    #[must_use]
    pub fn with_idle_noise_config(mut self, noise: NoiseConfig) -> Self {
        self.idle_noise = Some(noise);
        self
    }

    /// Set per-gate-type per-Pauli noise specification. When provided,
    /// overrides the uniform `p1, p2` for any gate type present in the
    /// spec's maps. Measurement / prep fault rates come from
    /// `p_meas, p_init` on the [`PerGateTypeNoise`] struct.
    ///
    /// Intended consumer: `pecos-lindblad::PauliLindbladModel` via
    /// per-gate-type adapter helpers.
    ///
    /// When combined with `with_noise_config`, both configurations must use
    /// the same `measurement_noise_kind`; build rejects a mismatch in either order.
    #[must_use]
    pub fn with_per_gate_noise(mut self, cfg: PerGateTypeNoise) -> Self {
        self.p_meas = cfg.p_meas;
        if !self.noise_kind_explicit {
            self.measurement_noise_kind = cfg.base.measurement_noise_kind;
        }
        self.p_prep = cfg.p_init;
        self.per_gate = Some(cfg);
        self
    }

    /// Set detector definitions from JSON.
    ///
    /// Format: `[{"id": 0, "records": [-1, -5]}, ...]`
    ///
    /// # Errors
    /// Returns an error for malformed JSON, non-dense or duplicate ids, or invalid
    /// references. Agreement between records and ids is checked at build time
    /// using influence-map emission positions.
    pub fn with_detectors_json(mut self, json: &str) -> Result<Self, String> {
        super::builder::validate_sampler_json(json, self.influence_map, true)
            .map_err(|err| err.to_string())?;
        self.detectors_json = Some(json.to_string());
        Ok(self)
    }

    /// Set observable definitions from JSON.
    ///
    /// Format: `[{"id": 0, "records": [-1, -3, -5]}, ...]`
    ///
    /// # Errors
    /// Returns an error for malformed JSON, non-dense or duplicate ids, or invalid
    /// references. Agreement between records and ids is checked at build time
    /// using influence-map emission positions.
    pub fn with_observables_json(mut self, json: &str) -> Result<Self, String> {
        super::builder::validate_sampler_json(json, self.influence_map, false)
            .map_err(|err| err.to_string())?;
        self.observables_json = Some(json.to_string());
        Ok(self)
    }

    /// Set detector records directly.
    #[must_use]
    pub fn with_detector_records(mut self, records: Vec<Vec<i32>>) -> Self {
        self.detector_records = records;
        self.detectors_json = None;
        self
    }

    /// Set observable definitions directly.
    #[must_use]
    pub fn with_observable_records(mut self, records: Vec<Vec<i32>>) -> Self {
        self.observable_records = records;
        self.observables_json = None;
        self
    }

    /// Build the [`SamplingEngine`].
    ///
    /// # Errors
    ///
    /// Returns the structured unsupported-gate diagnostic retained by the
    /// influence map, or a configuration error for an invalid replacement mode
    /// or an invalid noise or signature channel, including repeated qubits at a gate location. Invalid record ranges
    /// are rejected for non-empty maps. On an
    /// empty map, records remain opaque coordinates and bounds are not checked.
    pub fn build(mut self) -> Result<SamplingEngine, super::DemBuilderError> {
        self.measurement_noise_kind
            .validate_per_gate_kind(self.per_gate.as_ref())?;
        self.measurement_noise_kind.reject_record_noise(
            self.p_meas,
            self.per_gate.as_ref(),
            "SamplingEngineBuilder",
        )?;
        super::builder::validate_sampler_measurements(self.influence_map)?;
        if let Some(json) = &self.detectors_json {
            self.detector_records =
                super::builder::parse_detector_record_vectors(json, self.influence_map)?;
        }
        if let Some(json) = &self.observables_json {
            self.observable_records =
                super::builder::parse_observable_record_vectors(json, self.influence_map)?;
        }
        let num_measurements = self.influence_map.measurements.len();
        super::builder::validate_sampler_records(
            "Detector",
            &self.detector_records,
            num_measurements,
        )?;
        super::builder::validate_sampler_records(
            "Observable",
            &self.observable_records,
            num_measurements,
        )?;

        if let Some(error) = self.influence_map.unsupported_gate() {
            return Err(super::DemBuilderError::UnsupportedGate(error.clone()));
        }
        // Validate exactly what this path consumes: per-gate noise or scalar tables.
        self.per_gate
            .as_ref()
            .map_or_else(
                || {
                    super::types::validate_scalar_gate_rate_tables(
                        &self.p1_gate_rates,
                        &self.p2_gate_rates,
                        &self.influence_map.locations,
                    )
                },
                |noise| noise.validate_gate_rate_keys(&self.influence_map.locations),
            )
            .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;
        if let Some(weights) = &self.p2_weights {
            weights
                .validate_replacement_locations(
                    &self.influence_map.locations,
                    self.p2_replacement_approximation,
                )
                .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;
        }
        if self.p2_replacement_approximation == ReplacementBranchApproximation::ExactBranchReplay
            && self
                .p2_weights
                .as_ref()
                .is_some_and(super::types::PauliWeights::has_replacement_entries)
        {
            return Err(super::DemBuilderError::ConfigurationError(
                super::types::EXACT_BRANCH_REPLAY_REQUIRES_PROVIDER.to_string(),
            ));
        }
        // Per-gate configuration owns idle resolution, as in idle_families.
        let idle_noise_request = self.per_gate.as_ref().map_or_else(
            || {
                self.idle_noise
                    .as_ref()
                    .and_then(NoiseConfig::idle_noise_request)
            },
            PerGateTypeNoise::idle_noise_request,
        );
        super::builder::validate_idle_noise_targets(self.influence_map, idle_noise_request)?;
        let num_detectors = self.detector_records.len();
        let influence_observable_ids = self.influence_map.observable_ids();
        let num_influence_observables = self.influence_map.num_observables();
        let num_dem_outputs = num_influence_observables.max(self.observable_records.len());

        let mechanism_context = FaultMechanismContext {
            influence_observable_ids: &influence_observable_ids,
            num_measurements,
        };

        // Aggregation map: mechanism -> probability
        let mut aggregated: BTreeMap<DemMechanism, ContributionProbabilities> = BTreeMap::new();
        let mut idle_noise_residuals = Vec::new();

        // Group two-qubit gate locations by node for paired processing
        let mut cx_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

        // Process each fault location
        for (loc_idx, loc) in self.influence_map.locations.iter().enumerate() {
            let mut discarded = (BTreeMap::new(), Vec::new());
            let (aggregated, idle_noise_residuals) = if loc.noiseless {
                (&mut discarded.0, &mut discarded.1)
            } else {
                (&mut aggregated, &mut idle_noise_residuals)
            };
            match loc.gate_type {
                GateType::PZ | GateType::QAlloc
                    // Prep errors: only "after" locations (X error for Z-basis prep)
                    if !loc.before =>
                {
                    let p = self.init_rate_for_location(loc);
                    if p > 0.0 {
                        self.process_single_pauli_fault(
                            loc_idx,
                            Pauli::X,
                            p,
                            &mechanism_context,
                            aggregated,
                        );
                    }
                }
                GateType::PX if !loc.before => {
                    let p = self.init_rate_for_location(loc);
                    if p > 0.0 {
                        self.process_single_pauli_fault(
                            loc_idx,
                            Pauli::Z,
                            p,
                            &mechanism_context,
                            aggregated,
                        );
                    }
                }
                gate_type
                    // Measurement errors: only "before" locations (X error = bit flip)
                    if gate_type != GateType::MX
                        && gate_type.consumes_measurement_record()
                        && loc.before =>
                {
                    let p = self.measurement_rate_for_location(loc);
                    if p > 0.0 {
                        self.process_single_pauli_fault(
                            loc_idx,
                            Pauli::X,
                            p,
                            &mechanism_context,
                            aggregated,
                        );
                    }
                }
                GateType::MX if loc.before => {
                    let p = self.measurement_rate_for_location(loc);
                    if p > 0.0 {
                        self.process_single_pauli_fault(
                            loc_idx,
                            Pauli::Z,
                            p,
                            &mechanism_context,
                            aggregated,
                        );
                    }
                }
                gate_type
                    // Two-qubit gate errors: only "after" locations, process as pairs
                    if is_two_qubit_noise_gate(gate_type) && !loc.before => {
                        cx_groups.entry(loc.node).or_default().push(loc_idx);
                    }
                GateType::H
                | GateType::F
                | GateType::Fdg
                | GateType::SZ
                | GateType::SZdg
                | GateType::SX
                | GateType::SXdg
                | GateType::SY
                | GateType::SYdg
                | GateType::X
                | GateType::Y
                | GateType::Z
                | GateType::T
                | GateType::Tdg
                | GateType::RX
                | GateType::RY
                | GateType::RZ
                | GateType::U
                | GateType::RXY1Q
                    // Single-qubit gate errors: only "after" locations, depolarizing
                    if !loc.before =>
                {
                    let rates = self.rates_1q(loc);
                    if rates.iter().any(|r| *r != 0.0) {
                        self.process_depolarizing_fault_rates(
                            loc_idx,
                            rates,
                            &mechanism_context,
                            aggregated,
                            idle_noise_residuals,
                        )?;
                    }
                }
                GateType::Idle
                    // Idle gate errors: only "after" locations. Idle is
                    // noiseless unless idle noise or per-gate Idle rates are
                    // explicitly configured.
                    if !loc.before =>
                {
                    let families = self.idle_families(loc)?;
                    if !families.exclusive.is_empty() || !families.independent.is_empty() {
                        self.process_idle_fault_families(
                            loc_idx,
                            families,
                            &mechanism_context,
                            aggregated,
                            idle_noise_residuals,
                        )?;
                    }
                }
                _ => {}
            }
        }

        // Process two-qubit gates as pairs
        let has_any_2q_noise = self.per_gate.is_some()
            || self.p2 != 0.0
            || self.p2_gate_rates.values().any(|rate| *rate != 0.0);
        if has_any_2q_noise {
            for loc_indices in cx_groups.values() {
                for pair in loc_indices.chunks(2) {
                    if pair.len() != 2 {
                        continue;
                    }
                    // For 2Q gates, each fault location covers exactly one
                    // qubit; combine the two locations' qubits into an
                    // ordered (control, target) pair.
                    let loc0 = &self.influence_map.locations[pair[0]];
                    let loc1 = &self.influence_map.locations[pair[1]];
                    debug_assert_eq!(loc0.node, loc1.node);
                    debug_assert_eq!(loc0.noiseless, loc1.noiseless);
                    let mut discarded = (BTreeMap::new(), Vec::new());
                    let (aggregated, idle_noise_residuals) = if loc0.noiseless {
                        (&mut discarded.0, &mut discarded.1)
                    } else {
                        (&mut aggregated, &mut idle_noise_residuals)
                    };
                    let gate_type = loc0.gate_type;
                    let pair_qubits: Vec<_> = loc0
                        .qubits
                        .iter()
                        .chain(loc1.qubits.iter())
                        .copied()
                        .collect();
                    let rates = self.rates_2q(gate_type, loc0.clifford, &pair_qubits);
                    if rates.iter().any(|r| *r != 0.0) {
                        self.process_two_qubit_fault_rates(
                            pair[0],
                            pair[1],
                            rates,
                            &mechanism_context,
                            aggregated,
                            idle_noise_residuals,
                        )?;
                    }
                }
            }
        }

        // Convert aggregated map to SoA layout with precomputed thresholds
        let num_mechanisms = aggregated.len();
        let mut thresholds = Vec::with_capacity(num_mechanisms);
        let mut detector_offsets = Vec::with_capacity(num_mechanisms + 1);
        let mut detector_data = Vec::new();
        let mut dem_output_offsets = Vec::with_capacity(num_mechanisms + 1);
        let mut dem_output_data = Vec::new();

        detector_offsets.push(0);
        dem_output_offsets.push(0);

        let mut inv_log_1_minus_p = Vec::with_capacity(num_mechanisms);

        for (mech, mut probabilities) in aggregated {
            let prob = combine_independent_prob_set(&mut probabilities);
            // Precompute u64 threshold: p * u64::MAX
            // This avoids f64 comparison during sampling
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let threshold = (prob * (u64::MAX as f64)) as u64;
            thresholds.push(threshold);

            // Precompute 1/ln(1-p) for geometric sampling
            // Use multiplication instead of division in hot loop
            let log_1_minus_p = (1.0 - prob).ln();
            let inv = if log_1_minus_p.abs() < f64::EPSILON {
                0.0 // p ≈ 0, mechanism never fires
            } else {
                1.0 / log_1_minus_p
            };
            inv_log_1_minus_p.push(inv);

            detector_data.extend_from_slice(&mech.detectors);
            #[allow(clippy::cast_possible_truncation)] // detector data length fits in u32
            detector_offsets.push(detector_data.len() as u32);

            dem_output_data.extend_from_slice(&mech.dem_outputs);
            #[allow(clippy::cast_possible_truncation)] // `L<n>` target data length fits in u32
            dem_output_offsets.push(dem_output_data.len() as u32);
        }

        Ok(SamplingEngine {
            thresholds,
            inv_log_1_minus_p,
            detector_offsets,
            detector_data,
            dem_output_offsets,
            dem_output_data,
            num_detectors,
            num_dem_outputs,
            idle_noise_residuals,
        })
    }

    /// Process a single Pauli fault (prep X error, measurement X error).
    fn process_single_pauli_fault(
        &self,
        loc_idx: usize,
        pauli: Pauli,
        prob: f64,
        context: &FaultMechanismContext<'_>,
        aggregated: &mut BTreeMap<DemMechanism, ContributionProbabilities>,
    ) {
        let mechanism = self.compute_mechanism(
            loc_idx,
            pauli,
            context.influence_observable_ids,
            context.num_measurements,
        );
        if !mechanism.is_empty() {
            aggregated.entry(mechanism).or_default().push(prob);
        }
    }

    /// Resolve the X-error rate for a prep location. Uses `per_gate`'s
    /// per-qubit `init_rates` if set, otherwise the scalar `self.p_prep`.
    fn init_rate_for_location(
        &self,
        loc: &super::super::propagator::dag::DagSpacetimeLocation,
    ) -> f64 {
        if let Some(pg) = &self.per_gate
            && let Some(q) = loc.qubits.first()
        {
            return pg.init_rate_on(*q);
        }
        self.p_prep
    }

    /// Resolve the measurement-noise rate for a measurement location. Uses
    /// `per_gate`'s per-qubit `measurement_rates` if set, otherwise the
    /// scalar `self.p_meas`.
    fn measurement_rate_for_location(
        &self,
        loc: &super::super::propagator::dag::DagSpacetimeLocation,
    ) -> f64 {
        if let Some(pg) = &self.per_gate
            && let Some(q) = loc.qubits.first()
        {
            return pg.measurement_rate_on(*q);
        }
        self.p_meas
    }

    /// Resolve per-Pauli rates for a 1Q gate on a specific qubit. Uses
    /// `per_gate`'s per-qubit map if set, falling back to per-gate-type,
    /// then uniform `p1 / 3`.
    fn rates_1q(
        &self,
        loc: &crate::fault_tolerance::propagator::dag::DagSpacetimeLocation,
    ) -> [f64; 3] {
        if let Some(pg) = &self.per_gate {
            return pg.rates_1q_for_operation(
                loc.gate_type,
                loc.noise_gate_type,
                loc.qubits.first().copied(),
            );
        }
        super::types::resolve_1q_rates(
            loc.gate_type,
            loc.noise_gate_type,
            self.p1,
            &self.p1_gate_rates,
            self.p1_weights.as_ref(),
        )
    }

    /// Resolve categorical and independent families for an explicit idle location.
    fn idle_families(
        &self,
        loc: &crate::fault_tolerance::propagator::dag::DagSpacetimeLocation,
    ) -> Result<IdleChannelFamilies, super::DemBuilderError> {
        if let Some(pg) = &self.per_gate {
            let explicit_rates = loc
                .qubits
                .first()
                .and_then(|q| pg.explicit_1q_rates_on(GateType::Idle, *q))
                .or_else(|| pg.explicit_1q_rates(GateType::Idle));
            if let Some(rates) = explicit_rates {
                let probabilities = PauliProbs {
                    px: rates[0],
                    py: rates[1],
                    pz: rates[2],
                };
                validate_idle_probabilities(probabilities, "per-gate").map_err(|error| {
                    super::DemBuilderError::ConfigurationError(error.to_string())
                })?;
                return Ok(IdleChannelFamilies {
                    exclusive: smallvec::smallvec![probabilities],
                    independent: SmallVec::new(),
                });
            }
            if pg.base.uses_dedicated_idle_noise() {
                return pg
                    .base
                    .try_idle_channel_families(loc.idle_duration)
                    .map_err(|error| {
                        super::DemBuilderError::ConfigurationError(error.to_string())
                    });
            }
            return Ok(IdleChannelFamilies::default());
        }

        if let Some(noise) = &self.idle_noise
            && noise.uses_dedicated_idle_noise()
        {
            return noise
                .try_idle_channel_families(loc.idle_duration)
                .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()));
        }
        Ok(IdleChannelFamilies::default())
    }

    /// Resolve per-Pauli-pair rates for a 2Q gate (15 non-II pairs) on a
    /// specific ordered qubit pair.
    fn rates_2q(
        &self,
        gate: GateType,
        clifford: pecos_core::CliffordLowering,
        qubits: &[pecos_core::QubitId],
    ) -> [f64; 15] {
        if let Some(pg) = &self.per_gate {
            if qubits.len() >= 2 {
                let (qc, qt) = (qubits[0], qubits[1]);
                std::array::from_fn(|i| pg.rate_2q_on(gate, qc, qt, i))
            } else {
                std::array::from_fn(|i| pg.rate_2q(gate, i))
            }
        } else {
            let p2_total = self.p2_gate_rates.get(&gate).copied().unwrap_or(self.p2);
            if let Some(weights) = &self.p2_weights {
                return std::array::from_fn(|idx| {
                    let flat = idx + 1;
                    let p1 = flat / 4;
                    let p2 = flat % 4;
                    p2_total
                        * weights.two_qubit_weight_for(
                            clifford,
                            &pauli_pair_for_weight(p1, p2),
                            self.p2_replacement_approximation,
                        )
                });
            }
            [p2_total / 15.0; 15]
        }
    }

    /// Process a 1Q depolarizing-family fault with explicit per-Pauli rates.
    fn process_depolarizing_fault_rates(
        &self,
        loc_idx: usize,
        rates: [f64; 3],
        context: &FaultMechanismContext<'_>,
        aggregated: &mut BTreeMap<DemMechanism, ContributionProbabilities>,
        residuals: &mut Vec<NoiseChannelResidual>,
    ) -> Result<(), super::DemBuilderError> {
        let gate_type = self.influence_map.locations[loc_idx].gate_type;
        let fit_context = format!("one-qubit {gate_type} gate at location {loc_idx}");
        validate_exclusive_probabilities(&rates, &fit_context)
            .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;
        let channel_weight = rates.iter().sum();
        let mut exclusive = BTreeMap::new();
        for (pauli, &per_pauli_prob) in [Pauli::X, Pauli::Y, Pauli::Z].iter().zip(rates.iter()) {
            let mechanism = self.compute_mechanism(
                loc_idx,
                *pauli,
                context.influence_observable_ids,
                context.num_measurements,
            );
            if mechanism.is_empty() || per_pauli_prob == 0.0 {
                continue;
            }
            *exclusive.entry(mechanism).or_insert(0.0) += per_pauli_prob;
        }
        let fit = fit_exclusive_signatures(exclusive, DemMechanism::xor, &fit_context)
            .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;
        for (mechanism, probability) in fit.mechanisms {
            aggregated.entry(mechanism).or_default().push(probability);
        }
        if let Some((mechanism, magnitude)) = fit.residual {
            residuals.push(NoiseChannelResidual {
                location_index: u32::try_from(loc_idx)
                    .expect("fault-location index must fit in residual metadata"),
                channel_kind: NoiseChannelKind::SingleQubitGate,
                effect: mechanism.as_fault_mechanism(),
                magnitude,
                channel_weight,
            });
        }
        Ok(())
    }

    fn process_idle_fault_families(
        &self,
        loc_idx: usize,
        families: IdleChannelFamilies,
        context: &FaultMechanismContext<'_>,
        aggregated: &mut BTreeMap<DemMechanism, ContributionProbabilities>,
        residuals: &mut Vec<NoiseChannelResidual>,
    ) -> Result<(), super::DemBuilderError> {
        let x_mechanism = self.compute_mechanism(
            loc_idx,
            Pauli::X,
            context.influence_observable_ids,
            context.num_measurements,
        );
        let y_mechanism = self.compute_mechanism(
            loc_idx,
            Pauli::Y,
            context.influence_observable_ids,
            context.num_measurements,
        );
        let z_mechanism = self.compute_mechanism(
            loc_idx,
            Pauli::Z,
            context.influence_observable_ids,
            context.num_measurements,
        );
        debug_assert_eq!(y_mechanism, x_mechanism.xor(&z_mechanism));

        let add =
            |mechanism: DemMechanism,
             probability: f64,
             aggregated: &mut BTreeMap<DemMechanism, ContributionProbabilities>| {
                if mechanism.is_empty() || probability == 0.0 {
                    return;
                }
                aggregated.entry(mechanism).or_default().push(probability);
            };

        for (family_index, probabilities) in families.exclusive.into_iter().enumerate() {
            let channel_weight = probabilities.total();
            let mut exclusive = BTreeMap::new();
            for (mechanism, probability) in [
                (x_mechanism.clone(), probabilities.px),
                (y_mechanism.clone(), probabilities.py),
                (z_mechanism.clone(), probabilities.pz),
            ] {
                if mechanism.is_empty() || probability == 0.0 {
                    continue;
                }
                *exclusive.entry(mechanism).or_insert(0.0) += probability;
            }
            let fit_context = format!("location {loc_idx} exclusive family {family_index}");
            let fit = fit_exclusive_signatures(exclusive, DemMechanism::xor, &fit_context)
                .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;
            for (mechanism, probability) in fit.mechanisms {
                add(mechanism, probability, aggregated);
            }
            if let Some((mechanism, magnitude)) = fit.residual {
                residuals.push(NoiseChannelResidual {
                    location_index: u32::try_from(loc_idx)
                        .expect("fault-location index must fit in residual metadata"),
                    channel_kind: NoiseChannelKind::Idle,
                    effect: mechanism.as_fault_mechanism(),
                    magnitude,
                    channel_weight,
                });
            }
        }
        for probabilities in families.independent {
            for (mechanism, probability) in [
                (x_mechanism.clone(), probabilities.px),
                (y_mechanism.clone(), probabilities.py),
                (z_mechanism.clone(), probabilities.pz),
            ] {
                add(mechanism, probability, aggregated);
            }
        }
        Ok(())
    }

    /// Process a two-qubit gate fault with explicit per-Pauli-pair rates.
    /// `rates[i]` corresponds to [`PAULI_2Q_ORDER[i]`] ordering.
    fn process_two_qubit_fault_rates(
        &self,
        loc1: usize,
        loc2: usize,
        rates: [f64; 15],
        context: &FaultMechanismContext<'_>,
        aggregated: &mut BTreeMap<DemMechanism, ContributionProbabilities>,
        residuals: &mut Vec<NoiseChannelResidual>,
    ) -> Result<(), super::DemBuilderError> {
        let gate_type = self.influence_map.locations[loc1].gate_type;
        let fit_context = format!("two-qubit {gate_type} gate at locations {loc1} and {loc2}");
        validate_exclusive_probabilities(&rates, &fit_context)
            .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;
        let channel_weight = rates.iter().sum();
        let paulis = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];

        let mut effects1: [Option<DemMechanism>; 4] = [None, None, None, None];
        let mut effects2: [Option<DemMechanism>; 4] = [None, None, None, None];

        for &p in &[Pauli::X, Pauli::Y, Pauli::Z] {
            effects1[p as usize] = Some(self.compute_mechanism(
                loc1,
                p,
                context.influence_observable_ids,
                context.num_measurements,
            ));
            effects2[p as usize] = Some(self.compute_mechanism(
                loc2,
                p,
                context.influence_observable_ids,
                context.num_measurements,
            ));
        }

        let mut exclusive = BTreeMap::new();
        for &p1 in &paulis {
            for &p2 in &paulis {
                if p1 == Pauli::I && p2 == Pauli::I {
                    continue;
                }
                let flat = 4 * (p1 as usize) + (p2 as usize);
                let prob = rates[flat - 1];
                if prob == 0.0 {
                    continue;
                }
                let mechanism = if p1 == Pauli::I {
                    effects2[p2 as usize]
                        .clone()
                        .unwrap_or_else(DemMechanism::empty)
                } else if p2 == Pauli::I {
                    effects1[p1 as usize]
                        .clone()
                        .unwrap_or_else(DemMechanism::empty)
                } else {
                    // Correlated: XOR the detector/standard observable effects
                    let e1 = effects1[p1 as usize].as_ref();
                    let e2 = effects2[p2 as usize].as_ref();
                    xor_mechanisms(e1, e2)
                };
                if !mechanism.is_empty() {
                    *exclusive.entry(mechanism).or_insert(0.0) += prob;
                }
            }
        }
        let fit = fit_exclusive_signatures(exclusive, DemMechanism::xor, &fit_context)
            .map_err(|error| super::DemBuilderError::ConfigurationError(error.to_string()))?;
        for (mechanism, probability) in fit.mechanisms {
            aggregated.entry(mechanism).or_default().push(probability);
        }
        if let Some((mechanism, magnitude)) = fit.residual {
            residuals.push(NoiseChannelResidual {
                location_index: u32::try_from(loc1)
                    .expect("fault-location index must fit in residual metadata"),
                channel_kind: NoiseChannelKind::TwoQubitGate,
                effect: mechanism.as_fault_mechanism(),
                magnitude,
                channel_weight,
            });
        }
        Ok(())
    }

    /// Compute the mechanism (detector/standard observable effects) for a fault.
    fn compute_mechanism(
        &self,
        loc_idx: usize,
        pauli: Pauli,
        influence_observable_ids: &BTreeSet<u32>,
        num_measurements: usize,
    ) -> DemMechanism {
        // Get measurement indices that flip (in IM order)
        let im_meas_flips = self
            .influence_map
            .get_detector_indices(loc_idx, pauli as u8);

        let mut dem_outputs: SmallVec<[u32; 2]> = SmallVec::new();
        for dem_output_idx in self
            .influence_map
            .get_observable_indices(loc_idx, pauli as u8)
        {
            xor_toggle_u32(&mut dem_outputs, dem_output_idx);
        }

        // Measurement outcomes use influence-map emission positions
        let mut outcomes = vec![false; num_measurements];
        for &im_idx in im_meas_flips {
            let measurement_idx = im_idx as usize;

            if measurement_idx < num_measurements {
                outcomes[measurement_idx] ^= true;
            }
        }

        // Apply detector definitions (XOR of measurement outcomes)
        let detectors: SmallVec<[u32; 4]> = self
            .detector_records
            .iter()
            .enumerate()
            .filter_map(|(det_id, records)| {
                let mut xor_result = false;
                for &offset in records {
                    #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)] // measurement count fits in i32
                    #[allow(clippy::cast_sign_loss)]
                    // negative offset + total count, or non-negative offset
                    let abs_idx = if offset < 0 {
                        (num_measurements as i32 + offset) as usize
                    } else {
                        offset as usize
                    };
                    if abs_idx < num_measurements && outcomes[abs_idx] {
                        xor_result = !xor_result;
                    }
                }
                if xor_result {
                    #[allow(clippy::cast_possible_truncation)] // detector ID fits in u32
                    Some(det_id as u32)
                } else {
                    None
                }
            })
            .collect();

        // Apply standard observable `L<n>` definitions (XOR of measurement outcomes)
        for (obs_id, records) in self.observable_records.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)] // observable ID fits in u32
            let obs_id_u32 = obs_id as u32;
            if influence_observable_ids.contains(&obs_id_u32) {
                continue;
            }
            let mut xor_result = false;
            for &offset in records {
                #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)] // measurement count fits in i32
                #[allow(clippy::cast_sign_loss)]
                // negative offset + total count, or non-negative offset
                let abs_idx = if offset < 0 {
                    (num_measurements as i32 + offset) as usize
                } else {
                    offset as usize
                };
                if abs_idx < num_measurements && outcomes[abs_idx] {
                    xor_result = !xor_result;
                }
            }
            if xor_result {
                #[allow(clippy::cast_possible_truncation)] // `L<n>` target ID fits in u32
                xor_toggle_u32(&mut dem_outputs, obs_id_u32);
            }
        }
        dem_outputs.sort_unstable();

        DemMechanism::new(detectors, dem_outputs)
    }
}

/// Toggles an element in a parity vector.
fn xor_toggle_u32<const N: usize>(values: &mut SmallVec<[u32; N]>, value: u32)
where
    [u32; N]: smallvec::Array<Item = u32>,
{
    if let Some(pos) = values.iter().position(|&v| v == value) {
        values.remove(pos);
    } else {
        values.push(value);
    }
}

fn pauli_pair_for_weight(p1: usize, p2: usize) -> pecos_core::PauliString {
    let mut paulis = Vec::new();
    let pauli_from_index = |idx| match idx {
        0 => pecos_core::Pauli::I,
        1 => pecos_core::Pauli::X,
        2 => pecos_core::Pauli::Y,
        3 => pecos_core::Pauli::Z,
        _ => unreachable!("Pauli index must be 0-3"),
    };
    let pa1 = pauli_from_index(p1);
    let pa2 = pauli_from_index(p2);
    if pa1 != pecos_core::Pauli::I {
        paulis.push((pa1, pecos_core::QubitId::from(0usize)));
    }
    if pa2 != pecos_core::Pauli::I {
        paulis.push((pa2, pecos_core::QubitId::from(1usize)));
    }
    pecos_core::PauliString::with_phase_and_paulis(pecos_core::QuarterPhase::PlusOne, paulis)
        .expect("pair weights use distinct fixed qubits 0 and 1")
}

/// XORs two [`DemMechanism`]s (symmetric difference of detectors and standard observables).
fn xor_mechanisms(a: Option<&DemMechanism>, b: Option<&DemMechanism>) -> DemMechanism {
    match (a, b) {
        (Some(m1), Some(m2)) => {
            let detectors = xor_u32_vecs::<4>(&m1.detectors, &m2.detectors);
            let dem_outputs = xor_u32_vecs::<2>(&m1.dem_outputs, &m2.dem_outputs);
            DemMechanism {
                detectors,
                dem_outputs,
            }
        }
        (Some(m), None) | (None, Some(m)) => m.clone(),
        (None, None) => DemMechanism::empty(),
    }
}

/// XORs two sorted u32 slices (symmetric difference), returning a `SmallVec`.
fn xor_u32_vecs<const N: usize>(a: &[u32], b: &[u32]) -> SmallVec<[u32; N]>
where
    [u32; N]: smallvec::Array<Item = u32>,
{
    let mut result: SmallVec<[u32; N]> = SmallVec::new();
    let mut i = 0;
    let mut j = 0;

    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                result.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                result.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                // Same element in both - XOR cancels
                i += 1;
                j += 1;
            }
        }
    }

    result.extend_from_slice(&a[i..]);
    result.extend_from_slice(&b[j..]);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_rate_sampling_engine_builder_scalar_tables() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        let mut circuit = pecos_quantum::DagCircuit::new();
        circuit.pz(&[0, 1]);
        circuit.add_gate_auto_wire(pecos_core::Gate::rzz(
            pecos_core::Angle64::QUARTER_TURN,
            &[(0, 1)],
        ));
        circuit.mz(&[0, 1]);
        let map = DagFaultAnalyzer::new(&circuit)
            .build_influence_map()
            .unwrap();
        let mut noise = NoiseConfig::uniform(0.001);
        noise.p2_gate_rates.insert(GateType::SZZ, 0.05);
        let error = SamplingEngineBuilder::new(&map)
            .with_noise_config(noise.clone())
            .build()
            .unwrap_err();
        assert!(
            matches!(error, super::super::DemBuilderError::ConfigurationError(message)
            if message.contains("p2_gate_rates key SZZ") && message.contains("RZZ"))
        );
        SamplingEngineBuilder::new(&map)
            .with_noise_config(noise)
            .with_per_gate_noise(PerGateTypeNoise::default())
            .build()
            .unwrap();
    }

    #[test]
    fn test_dem_mechanism_ordering() {
        let m1 = DemMechanism::new(smallvec::smallvec![1, 2], smallvec::smallvec![0]);
        let m2 = DemMechanism::new(smallvec::smallvec![2, 1], smallvec::smallvec![0]);
        assert_eq!(m1, m2); // Should be equal after sorting
    }

    #[test]
    fn test_empty_mechanism() {
        let m = DemMechanism::empty();
        assert!(m.is_empty());
    }

    #[test]
    fn test_packed_bits() {
        let mut bits = PackedBits::new(100);
        assert!(!bits.any());

        bits.flip(0);
        assert!(bits.any());
        assert!(bits.get(0));
        assert!(!bits.get(1));

        bits.flip(64); // Second word
        assert!(bits.get(64));

        bits.flip(0); // XOR back to false
        assert!(!bits.get(0));
        assert!(bits.any()); // bit 64 still set

        bits.clear();
        assert!(!bits.any());
    }

    #[test]
    fn test_packed_bits_to_vec() {
        let mut bits = PackedBits::new(5);
        bits.flip(1);
        bits.flip(3);
        let vec = bits.to_vec();
        assert_eq!(vec, vec![false, true, false, true, false]);
    }

    #[test]
    fn test_xor_mechanisms() {
        let m1 = DemMechanism::new(smallvec::smallvec![0, 1, 2], smallvec::smallvec![0]);
        let m2 = DemMechanism::new(smallvec::smallvec![1, 2, 3], smallvec::smallvec![0, 1]);

        let result = xor_mechanisms(Some(&m1), Some(&m2));

        // Detectors: {0,1,2} XOR {1,2,3} = {0,3}
        assert_eq!(result.detectors.as_slice(), &[0, 3]);
        // DEM outputs: {0} XOR {0,1} = {1}
        assert_eq!(result.dem_outputs.as_slice(), &[1]);
    }

    #[test]
    fn test_xor_mechanisms_single() {
        let m1 = DemMechanism::new(smallvec::smallvec![0, 1], smallvec::smallvec![]);

        let result1 = xor_mechanisms(Some(&m1), None);
        let result2 = xor_mechanisms(None, Some(&m1));

        assert_eq!(result1.detectors.as_slice(), &[0, 1]);
        assert_eq!(result2.detectors.as_slice(), &[0, 1]);
    }

    #[test]
    fn test_xor_mechanisms_both_none() {
        let result = xor_mechanisms(None, None);
        assert!(result.is_empty());
    }

    /// Build an influence map for a circuit with `n` independent measurements
    /// (no stable `MeasId`s, so `meas_ids` resolve positionally).
    fn im_with_n_measurements(
        n: usize,
    ) -> crate::fault_tolerance::propagator::DagFaultInfluenceMap {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;
        let mut dag = DagCircuit::new();
        for q in 0..n {
            dag.pz(&[q]);
            dag.mz(&[q]);
        }
        DagFaultAnalyzer::new(&dag).build_influence_map().unwrap()
    }

    #[test]
    fn test_record_vectors_empty() {
        use super::super::builder::parse_detector_record_vectors;
        let im = im_with_n_measurements(8);
        let records = parse_detector_record_vectors("[]", &im).unwrap();
        assert!(
            records.is_empty(),
            "expected no detector record vectors, got {records:?}"
        );
        let records = parse_detector_record_vectors("", &im).unwrap();
        assert!(
            records.is_empty(),
            "expected no detector record vectors, got {records:?}"
        );
    }

    #[test]
    fn test_record_vectors_valid() {
        use super::super::builder::parse_detector_record_vectors;
        let im = im_with_n_measurements(8);
        let json = r#"[{"id": 0, "records": [-1, -5]}, {"id": 1, "records": [-2, -3, -4]}]"#;
        let result = parse_detector_record_vectors(json, &im).unwrap();
        assert_eq!(result, vec![vec![-1, -5], vec![-2, -3, -4]]);
    }

    #[test]
    fn test_record_vectors_reject_malformed_metadata() {
        // The consolidated parser fails loud where the old hand-rolled scanner
        // silently produced empty / partial records.
        use super::super::builder::parse_detector_record_vectors;
        let im = im_with_n_measurements(8);
        // Non-list top level (previously -> empty, accepted).
        assert!(parse_detector_record_vectors("{}", &im).is_err());
        // Non-integer record value (previously dropped via filter_map(parse.ok)).
        assert!(parse_detector_record_vectors(r#"[{"id":0,"records":[-1,"bad"]}]"#, &im).is_err());
        // Entry referencing neither records nor meas_ids (previously -> empty vec).
        assert!(parse_detector_record_vectors(r#"[{"id":0}]"#, &im).is_err());
    }

    #[test]
    fn test_record_vectors_reject_out_of_range_and_nonredundant() {
        // Context-aware validation: out-of-range refs and non-redundant
        // records+meas_ids fail loud instead of being silently dropped
        // downstream (the M-E sampler-validation gap). meas_ids resolve
        // positionally here because these circuits carry no stable ids; the
        // stamped-MeasId semantic is exercised from Python (mz_with_ids).
        use super::super::builder::{
            parse_detector_record_vectors, parse_observable_record_vectors,
        };
        let im1 = im_with_n_measurements(1);
        let im3 = im_with_n_measurements(3);
        let im0 = im_with_n_measurements(0);
        // Out-of-range negative offset on a 1-measurement circuit.
        assert!(parse_detector_record_vectors(r#"[{"id":0,"records":[-1,-2]}]"#, &im1).is_err());
        // Out-of-range observable offset, too.
        assert!(parse_observable_record_vectors(r#"[{"id":0,"records":[-1,-2]}]"#, &im1).is_err());
        // Out-of-range (positional) meas_id.
        assert!(parse_detector_record_vectors(r#"[{"id":0,"meas_ids":[0,999]}]"#, &im1).is_err());
        // Non-redundant co-present records + meas_ids (3-measurement circuit:
        // records[-1] -> index 2, meas_ids[0] -> index 0).
        assert!(
            parse_detector_record_vectors(r#"[{"id":0,"records":[-1],"meas_ids":[0]}]"#, &im3)
                .is_err()
        );
        // Redundant co-presence is accepted (both -> index 0).
        assert!(
            parse_detector_record_vectors(r#"[{"id":0,"records":[-1],"meas_ids":[0]}]"#, &im1)
                .is_ok()
        );
        // Empty influence map keeps the opaque escape hatch (no range check).
        assert!(parse_detector_record_vectors(r#"[{"id":0,"records":[-1,-99]}]"#, &im0).is_ok());
    }

    #[test]
    fn test_sampling_statistics_zero_noise() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;

        // Simple circuit with prep, gate, measure
        let mut dag = DagCircuit::new();
        dag.pz(&[0]);
        dag.h(&[0]);
        dag.mz(&[0]);

        let analyzer = DagFaultAnalyzer::new(&dag);
        let influence_map = analyzer.build_influence_map().unwrap();

        // Zero noise should produce no errors
        let sampler = SamplingEngineBuilder::new(&influence_map)
            .with_noise(0.0, 0.0, 0.0, 0.0)
            .build()
            .unwrap();

        assert_eq!(sampler.num_mechanisms(), 0);
        assert_eq!(sampler.num_dem_outputs(), 0);
        assert_eq!(sampler.num_observables(), 0);

        let stats = sampler.sample_statistics(100, 42);
        assert_eq!(stats.logical_error_count, 0);
        assert_eq!(stats.syndrome_count, 0);
    }

    #[test]
    fn test_sampling_with_explicit_definitions() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;

        // Two-qubit parity check circuit
        let mut dag = DagCircuit::new();
        dag.pz(&[2]); // Ancilla
        dag.cx(&[(0, 2)]);
        dag.cx(&[(1, 2)]);
        dag.mz(&[2]);

        let analyzer = DagFaultAnalyzer::new(&dag);
        let influence_map = analyzer.build_influence_map().unwrap();

        // Define detector on the measurement
        let detectors_json = r#"[{"id": 0, "records": [-1]}]"#;
        let observables_json = r"[]";

        let sampler = SamplingEngineBuilder::new(&influence_map)
            .with_noise(0.1, 0.1, 0.1, 0.1)
            .with_detectors_json(detectors_json)
            .unwrap()
            .with_observables_json(observables_json)
            .unwrap()
            .build()
            .unwrap();

        assert_eq!(sampler.num_detectors(), 1);
        assert_eq!(sampler.num_observables(), 0);
        assert!(sampler.num_mechanisms() > 0);

        // Sample and verify we get detection events
        let stats = sampler.sample_statistics(1000, 42);
        assert!(stats.syndrome_count > 0);
    }

    #[test]
    fn test_sampling_engine_builder_accepts_observable_record_inputs() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;

        let mut dag = DagCircuit::new();
        dag.pz(&[0]);
        dag.h(&[0]);
        dag.mz(&[0]);

        let analyzer = DagFaultAnalyzer::new(&dag);
        let influence_map = analyzer.build_influence_map().unwrap();

        let json_sampler = SamplingEngineBuilder::new(&influence_map)
            .with_detectors_json(r#"[{"id": 0, "records": [-1]}]"#)
            .unwrap()
            .with_observables_json(r#"[{"id": 0, "records": [-1]}]"#)
            .unwrap()
            .build()
            .unwrap();
        assert_eq!(json_sampler.num_detectors(), 1);
        assert_eq!(json_sampler.num_dem_outputs(), 1);

        let record_sampler = SamplingEngineBuilder::new(&influence_map)
            .with_detector_records(vec![vec![-1]])
            .with_observable_records(vec![vec![-1]])
            .build()
            .unwrap();
        assert_eq!(record_sampler.num_detectors(), 1);
        assert_eq!(record_sampler.num_dem_outputs(), 1);
    }

    #[test]
    fn test_columnar_sampling_statistics() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;
        use rand::SeedableRng;
        use rand::rngs::SmallRng;

        // Create a simple circuit with noise
        let mut dag = DagCircuit::new();
        dag.pz(&[0]);
        dag.pz(&[1]);
        dag.h(&[0]);
        dag.cx(&[(0, 1)]);
        dag.mz(&[0]);
        dag.mz(&[1]);

        let analyzer = DagFaultAnalyzer::new(&dag);
        let influence_map = analyzer.build_influence_map().unwrap();

        let sampler = SamplingEngineBuilder::new(&influence_map)
            .with_noise(0.01, 0.01, 0.01, 0.01)
            .with_detector_records(vec![vec![-1], vec![-2]])
            .with_observable_records(vec![])
            .build()
            .unwrap();

        // Sample with row-major method
        let mut rng1 = SmallRng::seed_from_u64(12345);
        let stats1 = sampler.sample_statistics_row_major(10000, &mut rng1);

        // Sample with columnar method
        let mut rng2 = SmallRng::seed_from_u64(12345);
        let stats2 = sampler.sample_statistics_columnar(10000, &mut rng2);

        // Both should produce similar statistics (not identical due to different
        // RNG consumption order, but statistically similar)
        assert_eq!(stats1.total_shots, stats2.total_shots);

        // The syndrome rates should be similar within statistical variance
        let rate1 = stats1.syndrome_rate();
        let rate2 = stats2.syndrome_rate();
        // Allow 5% tolerance for statistical variance
        assert!(
            (rate1 - rate2).abs() < 0.05,
            "Syndrome rates differ too much: {rate1} vs {rate2}"
        );
    }

    #[test]
    fn test_columnar_batch_output_format() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;
        use rand::SeedableRng;
        use rand::rngs::SmallRng;

        // Simple circuit
        let mut dag = DagCircuit::new();
        dag.pz(&[0]);
        dag.h(&[0]);
        dag.mz(&[0]);

        let analyzer = DagFaultAnalyzer::new(&dag);
        let influence_map = analyzer.build_influence_map().unwrap();

        let sampler = SamplingEngineBuilder::new(&influence_map)
            .with_noise(0.5, 0.0, 0.0, 0.0) // High noise rate for testing
            .with_detector_records(vec![vec![-1]])
            .with_observable_records(vec![])
            .build()
            .unwrap();

        let num_shots = 100;
        let mut rng = SmallRng::seed_from_u64(42);
        let (det_cols, obs_cols) = sampler.sample_batch_columnar_accurate(num_shots, &mut rng);

        // Verify output dimensions
        assert_eq!(det_cols.len(), 1); // 1 detector
        assert_eq!(obs_cols.len(), 0); // 0 observables

        // Each column should have ceil(100/64) = 2 words
        assert_eq!(det_cols[0].len(), 2);
    }

    #[test]
    fn test_simd_statistics_correctness() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;
        use rand::SeedableRng;
        use rand::rngs::SmallRng;

        let mut dag = DagCircuit::new();
        dag.pz(&[0]);
        dag.pz(&[1]);
        dag.h(&[0]);
        dag.cx(&[(0, 1)]);
        dag.mz(&[0]);
        dag.mz(&[1]);

        let analyzer = DagFaultAnalyzer::new(&dag);
        let influence_map = analyzer.build_influence_map().unwrap();

        let sampler = SamplingEngineBuilder::new(&influence_map)
            .with_noise(0.01, 0.01, 0.01, 0.01)
            .with_detector_records(vec![vec![-1], vec![-2]])
            .with_observable_records(vec![])
            .build()
            .unwrap();

        // Compare SIMD to baseline
        let mut rng1 = SmallRng::seed_from_u64(42);
        let stats1 = sampler.sample_statistics_columnar(10000, &mut rng1);

        let mut rng2 = SmallRng::seed_from_u64(42);
        let stats2 = sampler.sample_statistics_simd(10000, &mut rng2);

        // Statistics should be similar (different RNG consumption but same distribution)
        let rate1 = stats1.syndrome_rate();
        let rate2 = stats2.syndrome_rate();
        assert!(
            (rate1 - rate2).abs() < 0.05,
            "SIMD syndrome rates differ too much: {rate1} vs {rate2}"
        );
    }

    #[test]
    fn test_geometric_statistics_correctness() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;
        use rand::SeedableRng;
        use rand::rngs::SmallRng;

        let mut dag = DagCircuit::new();
        dag.pz(&[0]);
        dag.pz(&[1]);
        dag.h(&[0]);
        dag.cx(&[(0, 1)]);
        dag.mz(&[0]);
        dag.mz(&[1]);

        let analyzer = DagFaultAnalyzer::new(&dag);
        let influence_map = analyzer.build_influence_map().unwrap();

        // Use low noise to exercise geometric sampling effectively
        let sampler = SamplingEngineBuilder::new(&influence_map)
            .with_noise(0.001, 0.001, 0.001, 0.001)
            .with_detector_records(vec![vec![-1], vec![-2]])
            .with_observable_records(vec![])
            .build()
            .unwrap();

        // Compare geometric to baseline with many shots for statistical significance
        let mut rng1 = SmallRng::seed_from_u64(42);
        let stats1 = sampler.sample_statistics_columnar(100_000, &mut rng1);

        let mut rng2 = SmallRng::seed_from_u64(42);
        let stats2 = sampler.sample_statistics_geometric(100_000, &mut rng2);

        // Statistics should be similar
        let rate1 = stats1.syndrome_rate();
        let rate2 = stats2.syndrome_rate();
        // Allow 20% relative tolerance for geometric (different RNG consumption pattern)
        let relative_diff = if rate1 > 0.0 {
            (rate1 - rate2).abs() / rate1
        } else {
            (rate1 - rate2).abs()
        };
        assert!(
            relative_diff < 0.2,
            "Geometric syndrome rates differ too much: {rate1} vs {rate2} (rel diff: {relative_diff})"
        );
    }

    #[test]
    fn test_auto_selection_low_p() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;
        use rand::SeedableRng;
        use rand::rngs::SmallRng;

        let mut dag = DagCircuit::new();
        dag.pz(&[0]);
        dag.h(&[0]);
        dag.mz(&[0]);

        let analyzer = DagFaultAnalyzer::new(&dag);
        let influence_map = analyzer.build_influence_map().unwrap();

        // Low error rate - should use geometric
        let sampler = SamplingEngineBuilder::new(&influence_map)
            .with_noise(0.001, 0.001, 0.001, 0.001)
            .with_detector_records(vec![vec![-1]])
            .with_observable_records(vec![])
            .build()
            .unwrap();

        assert!(sampler.average_error_probability() < 0.01);

        // sample_statistics_with_rng uses auto-selection internally
        let mut rng = SmallRng::seed_from_u64(42);
        let stats = sampler.sample_statistics_with_rng(10000, &mut rng);
        assert_eq!(stats.total_shots, 10000);
    }

    #[test]
    fn test_auto_selection_high_p() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;
        use rand::SeedableRng;
        use rand::rngs::SmallRng;

        let mut dag = DagCircuit::new();
        dag.pz(&[0]);
        dag.h(&[0]);
        dag.mz(&[0]);

        let analyzer = DagFaultAnalyzer::new(&dag);
        let influence_map = analyzer.build_influence_map().unwrap();

        // High error rate - should use SIMD
        let sampler = SamplingEngineBuilder::new(&influence_map)
            .with_noise(0.1, 0.1, 0.1, 0.1)
            .with_detector_records(vec![vec![-1]])
            .with_observable_records(vec![])
            .build()
            .unwrap();

        assert!(sampler.average_error_probability() >= 0.01);

        // sample_statistics_with_rng uses auto-selection internally
        let mut rng = SmallRng::seed_from_u64(42);
        let stats = sampler.sample_statistics_with_rng(10000, &mut rng);
        assert_eq!(stats.total_shots, 10000);
    }

    #[test]
    fn test_parallel_statistics_correctness() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;
        use rand::SeedableRng;
        use rand::rngs::SmallRng;

        let mut dag = DagCircuit::new();
        dag.pz(&[0]);
        dag.pz(&[1]);
        dag.h(&[0]);
        dag.cx(&[(0, 1)]);
        dag.mz(&[0]);
        dag.mz(&[1]);

        let analyzer = DagFaultAnalyzer::new(&dag);
        let influence_map = analyzer.build_influence_map().unwrap();

        let sampler = SamplingEngineBuilder::new(&influence_map)
            .with_noise(0.001, 0.001, 0.001, 0.001)
            .with_detector_records(vec![vec![-1], vec![-2]])
            .with_observable_records(vec![])
            .build()
            .unwrap();

        // Compare parallel to sequential
        let mut rng = SmallRng::seed_from_u64(42);
        let stats_seq = sampler.sample_statistics_geometric(100_000, &mut rng);

        // Parallel uses different RNG seeds per chunk, so results won't match exactly
        // but should be statistically similar
        let stats_par = sampler.sample_statistics_parallel(100_000, 42);

        let rate_seq = stats_seq.syndrome_rate();
        let rate_par = stats_par.syndrome_rate();

        // Allow 30% relative tolerance due to different RNG consumption
        let relative_diff = if rate_seq > 0.0 {
            (rate_seq - rate_par).abs() / rate_seq
        } else {
            (rate_seq - rate_par).abs()
        };
        assert!(
            relative_diff < 0.3,
            "Parallel syndrome rates differ too much: {rate_seq} vs {rate_par} (rel diff: {relative_diff})"
        );
    }

    /// Parallel chunks must draw independent shots: across seeds, each detector's
    /// count must vary like a binomial. Chunk seeds whose `PecosRng` lanes overlap
    /// inflate this variance (about 2.6x when chunk seeds stepped by the
    /// `SplitMix64` increment).
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_parallel_statistics_chunks_are_independent() {
        let (num_mechanisms, p, num_shots, num_seeds) = (100usize, 0.02, 100_000, 200u64);
        let engine = SamplingEngine::from_mechanisms(
            (0..num_mechanisms).map(|i| (p, vec![u32::try_from(i).unwrap()], vec![])),
            num_mechanisms,
            0,
        );
        // A fixed pool keeps the chunk count independent of the machine's core count.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        let counts: Vec<Vec<usize>> = pool.install(|| {
            (0..num_seeds)
                .map(|seed| {
                    engine
                        .sample_statistics_parallel(num_shots, seed)
                        .per_detector
                })
                .collect()
        });

        let binomial_variance = num_shots as f64 * p * (1.0 - p);
        let mean_variance_ratio = (0..num_mechanisms)
            .map(|d| {
                let samples: Vec<f64> = counts.iter().map(|c| c[d] as f64).collect();
                let mean = samples.iter().sum::<f64>() / samples.len() as f64;
                let variance = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
                    / (samples.len() - 1) as f64;
                variance / binomial_variance
            })
            .sum::<f64>()
            / num_mechanisms as f64;
        assert!(
            (0.8..1.25).contains(&mean_variance_ratio),
            "per-detector count variance is {mean_variance_ratio:.3}x the binomial variance; \
             parallel chunks are not drawing independent shots"
        );
    }

    /// Runs seeded `s` and `s` plus the `SplitMix64` increment must be unrelated.
    /// Indexing chunk seeds from `seed` itself made such runs share all but one
    /// chunk (per-detector counts correlated at about 7/8 with 8 chunks). Seeds 0
    /// and `7_018_560_142_476_457_556` must also differ: a chunk root taken from
    /// `PecosRng`'s first output gave both the same root, and identical results.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_parallel_statistics_related_seeds_are_independent() {
        const SPLITMIX64_INCREMENT: u64 = 0x9E37_79B9_7F4A_7C15;
        let (num_mechanisms, num_shots, num_seeds) = (100usize, 100_000, 200u64);
        let engine = SamplingEngine::from_mechanisms(
            (0..num_mechanisms).map(|i| (0.02, vec![u32::try_from(i).unwrap()], vec![])),
            num_mechanisms,
            0,
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        let (first, second): (Vec<Vec<usize>>, Vec<Vec<usize>>) = pool.install(|| {
            (0..num_seeds)
                .map(|seed| {
                    (
                        engine
                            .sample_statistics_parallel(num_shots, seed)
                            .per_detector,
                        engine
                            .sample_statistics_parallel(
                                num_shots,
                                seed.wrapping_add(SPLITMIX64_INCREMENT),
                            )
                            .per_detector,
                    )
                })
                .unzip()
        });

        let mean_correlation = (0..num_mechanisms)
            .map(|d| {
                let a: Vec<f64> = first.iter().map(|c| c[d] as f64).collect();
                let b: Vec<f64> = second.iter().map(|c| c[d] as f64).collect();
                let (mean_a, mean_b) = (
                    a.iter().sum::<f64>() / a.len() as f64,
                    b.iter().sum::<f64>() / b.len() as f64,
                );
                let covariance: f64 = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| (x - mean_a) * (y - mean_b))
                    .sum();
                let spread_a: f64 = a.iter().map(|x| (x - mean_a).powi(2)).sum();
                let spread_b: f64 = b.iter().map(|y| (y - mean_b).powi(2)).sum();
                covariance / (spread_a * spread_b).sqrt()
            })
            .sum::<f64>()
            / num_mechanisms as f64;
        assert!(
            mean_correlation.abs() < 0.1,
            "per-detector counts of runs seeded s and s + SplitMix64 increment correlate at \
             {mean_correlation:.3}; they should be independent"
        );

        let (zero, partner) = pool.install(|| {
            (
                engine.sample_statistics_parallel(num_shots, 0).per_detector,
                engine
                    .sample_statistics_parallel(num_shots, 7_018_560_142_476_457_556)
                    .per_detector,
            )
        });
        assert_ne!(
            zero, partner,
            "seeds 0 and 7018560142476457556 gave identical results"
        );
    }

    // ========================================================================
    // Tests for from_mechanisms constructor
    // ========================================================================

    #[test]
    fn test_from_mechanisms_empty() {
        let sampler = SamplingEngine::from_mechanisms(std::iter::empty(), 0, 0);
        assert_eq!(sampler.num_mechanisms(), 0);
        assert_eq!(sampler.num_detectors(), 0);
        assert_eq!(sampler.num_observables(), 0);

        let stats = sampler.sample_statistics(100, 42);
        assert_eq!(stats.syndrome_count, 0);
        assert_eq!(stats.logical_error_count, 0);
    }

    #[test]
    fn test_from_mechanisms_single_detector() {
        // Single mechanism that flips D0 with p=0.5
        let mechanisms = vec![(0.5, vec![0u32], vec![])];
        let sampler = SamplingEngine::from_mechanisms(mechanisms, 1, 0);

        assert_eq!(sampler.num_mechanisms(), 1);
        assert_eq!(sampler.num_detectors(), 1);

        // Sample and verify rate is approximately 0.5
        let stats = sampler.sample_statistics(10000, 42);
        let rate = stats.syndrome_rate();
        assert!(
            (rate - 0.5).abs() < 0.05,
            "Syndrome rate {rate} should be close to 0.5"
        );
    }

    #[test]
    fn test_from_mechanisms_multiple_detectors() {
        // Two mechanisms: D0 with p=0.1, D1 with p=0.2
        let mechanisms = vec![(0.1, vec![0u32], vec![]), (0.2, vec![1u32], vec![])];
        let sampler = SamplingEngine::from_mechanisms(mechanisms, 2, 0);

        assert_eq!(sampler.num_mechanisms(), 2);
        assert_eq!(sampler.num_detectors(), 2);

        // Syndrome rate should be approximately 1 - (1-0.1)*(1-0.2) = 0.28
        let stats = sampler.sample_statistics(10000, 42);
        let rate = stats.syndrome_rate();
        assert!(
            (rate - 0.28).abs() < 0.05,
            "Syndrome rate {rate} should be close to 0.28"
        );
    }

    #[test]
    fn test_from_mechanisms_correlated_detectors() {
        // Single mechanism that flips both D0 and D1 together with p=0.3
        let mechanisms = vec![(0.3, vec![0u32, 1u32], vec![])];
        let sampler = SamplingEngine::from_mechanisms(mechanisms, 2, 0);

        assert_eq!(sampler.num_mechanisms(), 1);
        assert_eq!(sampler.num_detectors(), 2);

        // Syndrome rate should be approximately 0.3 (when error fires, BOTH detectors fire)
        let stats = sampler.sample_statistics(10000, 42);
        let rate = stats.syndrome_rate();
        assert!(
            (rate - 0.3).abs() < 0.05,
            "Syndrome rate {rate} should be close to 0.3"
        );
    }

    #[test]
    fn test_from_mechanisms_xor_cancellation() {
        // Two mechanisms that both flip D0 with the same probability
        // When both fire, they XOR and cancel
        let mechanisms = vec![(0.5, vec![0u32], vec![]), (0.5, vec![0u32], vec![])];
        let sampler = SamplingEngine::from_mechanisms(mechanisms, 1, 0);

        // With two independent p=0.5 mechanisms that both flip D0:
        // P(D0 fires) = P(exactly one fires) = 2 * 0.5 * 0.5 = 0.5
        let stats = sampler.sample_statistics(10000, 42);
        let rate = stats.syndrome_rate();
        assert!(
            (rate - 0.5).abs() < 0.05,
            "Syndrome rate {rate} should be close to 0.5 due to XOR"
        );
    }

    #[test]
    fn test_from_mechanisms_with_tracked_paulis() {
        // Mechanism that flips D0 and L0
        let mechanisms = vec![(0.1, vec![0u32], vec![0u32])];
        let sampler = SamplingEngine::from_mechanisms(mechanisms, 1, 1);

        assert_eq!(sampler.num_dem_outputs(), 1);

        // Logical error rate should be approximately 0.1
        let stats = sampler.sample_statistics(10000, 42);
        assert_eq!(stats.dem_output_counts(), stats.per_dem_output.as_slice());
        assert_eq!(
            stats.observable_counts(&[0]).as_slice(),
            stats.per_dem_output.as_slice()
        );
        assert_eq!(stats.logical_rates(&[0]), stats.dem_output_rates());
        let logical_rate = stats.logical_error_rate();
        assert!(
            (logical_rate - 0.1).abs() < 0.03,
            "Logical error rate {logical_rate} should be close to 0.1"
        );
    }

    #[test]
    fn test_selected_observable_statistics_ignore_unselected_tracked_outputs() {
        // L0 is the measured observable column; L1 represents a tracked
        // operator column. The mechanism flips only L1, so observable-only
        // logical statistics for L0 must stay zero while per-output counts
        // still report the tracked-column flips.
        let mechanisms = vec![(1.0, vec![], vec![1u32])];
        let sampler = SamplingEngine::from_mechanisms(mechanisms, 0, 2);

        let stats = sampler.sample_statistics_for_observable_indices(32, 42, &[0]);

        assert_eq!(stats.total_shots, 32);
        assert_eq!(stats.per_dem_output, vec![0, 32]);
        assert_eq!(stats.logical_error_count, 0);
        assert_eq!(stats.undetectable_count, 0);
        assert_eq!(stats.observable_counts(&[0]), vec![0]);
        assert_eq!(stats.observable_counts(&[1]), vec![32]);
    }

    #[test]
    fn test_from_mechanisms_very_low_error_rate() {
        // Test geometric sampling efficiency with low error rate
        let mechanisms = vec![(0.0001, vec![0u32], vec![])];
        let sampler = SamplingEngine::from_mechanisms(mechanisms, 1, 0);

        // Should still work correctly
        let stats = sampler.sample_statistics(100_000, 42);
        let rate = stats.syndrome_rate();
        assert!(
            (rate - 0.0001).abs() < 0.001,
            "Syndrome rate {rate} should be close to 0.0001"
        );
    }

    #[test]
    fn test_from_mechanisms_sorting() {
        // Verify that detector indices are sorted regardless of input order
        let mechanisms = vec![(0.1, vec![2u32, 0u32, 1u32], vec![1u32, 0u32])];
        let sampler = SamplingEngine::from_mechanisms(mechanisms, 3, 2);

        // Verify internal storage is sorted (by checking that sampling works)
        assert_eq!(sampler.num_detectors(), 3);
        assert_eq!(sampler.num_observables(), 2);
        assert_eq!(sampler.num_dem_outputs(), 2);

        let stats = sampler.sample_statistics(1000, 42);
        // Just verify it runs without panicking
        assert_eq!(stats.total_shots, 1000);
    }
}

#[cfg(test)]
mod record_flip_tests {
    use super::*;
    use crate::fault_tolerance::propagator::DagFaultAnalyzer;
    use pecos_core::QubitId;
    use pecos_quantum::DagCircuit;

    fn noise(p: f64) -> NoiseConfig {
        NoiseConfig::new(0.0, 0.0, p, 0.0)
            .set_measurement_noise_kind(MeasurementNoiseKind::RecordFlip)
    }

    fn assert_rejected(
        result: Result<SamplingEngine, super::super::DemBuilderError>,
        consumer: &str,
    ) {
        let error = result.unwrap_err().to_string();
        assert!(error.contains(&format!("measurement_noise_kind = RecordFlip is not supported by {consumer}; use DemBuilder or StateFlip")), "{error}");
    }
    #[test]
    fn rejects_sampling_engine_builder() {
        let mut circuit = DagCircuit::new();
        circuit.pz(&[0]);
        circuit.mz(&[0]);
        circuit.mz(&[0]);
        let influence = DagFaultAnalyzer::new(&circuit)
            .build_influence_map()
            .unwrap();
        for config in [
            PerGateTypeNoise::from_base_noise(noise(0.1)),
            PerGateTypeNoise::from_base_noise(noise(0.0)).with_measurement_rate(QubitId(99), 0.2),
        ] {
            assert_rejected(
                SamplingEngineBuilder::new(&influence)
                    .with_per_gate_noise(config)
                    .build(),
                "SamplingEngineBuilder",
            );
        }
        assert_rejected(
            SamplingEngineBuilder::new(&influence)
                .with_noise_config(noise(0.1))
                .build(),
            "SamplingEngineBuilder",
        );
        SamplingEngineBuilder::new(&influence)
            .with_noise_config(noise(0.0))
            .build()
            .unwrap();
    }

    #[test]
    fn sampling_builder_rejects_conflicting_kinds_in_both_orders() {
        let mut circuit = DagCircuit::new();
        circuit.pz(&[0]);
        circuit.mz(&[0]);
        let influence = DagFaultAnalyzer::new(&circuit)
            .build_influence_map()
            .unwrap();
        for scalar_first in [false, true] {
            for (scalar, per_gate) in [
                (
                    noise(0.0),
                    PerGateTypeNoise::from_base_noise(NoiseConfig::uniform(0.0)),
                ),
                (
                    NoiseConfig::uniform(0.0),
                    PerGateTypeNoise::from_base_noise(noise(0.0)),
                ),
            ] {
                let builder = SamplingEngineBuilder::new(&influence);
                let builder = if scalar_first {
                    builder
                        .with_noise_config(scalar)
                        .with_per_gate_noise(per_gate)
                } else {
                    builder
                        .with_per_gate_noise(per_gate)
                        .with_noise_config(scalar)
                };
                let error = builder.build().unwrap_err().to_string();
                assert!(
                    error.contains("conflicting measurement_noise_kind"),
                    "{error}"
                );
                assert!(
                    error.contains("set the same measurement_noise_kind"),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn sampling_builder_scalar_noise_replaces_explicit_kind() {
        let mut circuit = DagCircuit::new();
        circuit.pz(&[0]);
        circuit.mz(&[0]);
        let influence = DagFaultAnalyzer::new(&circuit)
            .build_influence_map()
            .unwrap();
        for previous in [
            MeasurementNoiseKind::StateFlip,
            MeasurementNoiseKind::RecordFlip,
        ] {
            for kind in [
                MeasurementNoiseKind::StateFlip,
                MeasurementNoiseKind::RecordFlip,
            ] {
                for scalar_first in [false, true] {
                    for p in [0.0, 0.1] {
                        let config = PerGateTypeNoise::from_base_noise(
                            noise(p).set_measurement_noise_kind(kind),
                        );
                        let builder = SamplingEngineBuilder::new(&influence).with_noise_config(
                            NoiseConfig::uniform(0.5).set_measurement_noise_kind(previous),
                        );
                        let builder = if scalar_first {
                            builder
                                .with_noise(0.0, 0.0, p, 0.0)
                                .with_per_gate_noise(config)
                        } else {
                            builder
                                .with_per_gate_noise(config)
                                .with_noise(0.0, 0.0, p, 0.0)
                        };
                        let result = builder.build();
                        if p > 0.0 && kind == MeasurementNoiseKind::RecordFlip {
                            assert_rejected(result, "SamplingEngineBuilder");
                        } else {
                            result.unwrap();
                        }
                    }
                }
            }
        }
        for scalar_first in [false, true] {
            let builder = SamplingEngineBuilder::new(&influence);
            let builder = if scalar_first {
                builder
                    .with_noise(0.0, 0.0, 0.1, 0.0)
                    .with_noise_config(noise(0.1))
            } else {
                builder
                    .with_noise_config(noise(0.1))
                    .with_noise(0.0, 0.0, 0.1, 0.0)
            };
            let result = builder.build();
            if scalar_first {
                assert_rejected(result, "SamplingEngineBuilder");
            } else {
                result.unwrap();
            }
        }
    }
}
