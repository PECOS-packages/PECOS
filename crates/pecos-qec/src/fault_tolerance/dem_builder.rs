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

//! Detector Error Model (DEM) generation from fault influence maps.
//!
//! This module provides Rust-native DEM generation in standard DEM text format.
//! It uses the per-qubit fault model for accurate depolarizing noise analysis.
//!
//! # Architecture
//!
//! The DEM builder takes a [`DagFaultInfluenceMap`] (which maps fault locations
//! to their effects on measurements) and detector/DEM-output metadata to produce
//! a complete DEM.
//!
//! # Example
//!
//! ```
//! use pecos_qec::DemBuilder;
//! use pecos_qec::fault_tolerance::propagator::DagFaultInfluenceMap;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Normally `influence_map` comes from `DagFaultAnalyzer::build_influence_map()`;
//! // here we use an empty map to keep the doctest self-contained.
//! let influence_map = DagFaultInfluenceMap::with_capacity(0);
//!
//! let dem = DemBuilder::new(&influence_map)
//!     .with_noise(0.01, 0.01, 0.01, 0.01)
//!     .with_detectors_json("[]")?
//!     .with_observables_json("[]")?
//!     .build()?;
//!
//! // Output in standard DEM format (non-decomposed).
//! let _ = dem.to_string();
//! # Ok(())
//! # }
//! ```
//!
//! # Error Decomposition
//!
//! When using decomposed DEM output, PECOS decomposes only through component
//! structure carried by the original fault source (for example `Y = X ^ Z` or
//! recorded per-location components for multi-qubit sources). Residual
//! hyperedges remain hyperedges. Graphlike decoders should consume this output
//! only after checking that no residual hyperedge components remain; hypergraph
//! decoders can consume the faithful hypergraph model directly.
//!
//! # Comparison with Python Implementation
//!
//! This Rust implementation mirrors the Python `generate_dem_from_tick_circuit`
//! function but runs entirely in Rust for better performance. Key features:
//!
//! - **Per-qubit fault model**: Each fault location has exactly one qubit,
//!   enabling proper analysis of correlated two-qubit gate errors.
//!
//! - **15 Pauli combinations for 2Q gates**: All non-identity two-qubit
//!   Pauli combinations (IX, IY, IZ, XI, ..., ZZ) are considered.
//!
//! - **XOR effect combining**: Correlated errors are properly combined
//!   by XOR-ing detector/DEM-output effects.
//!
//! - **Independent probability combination**: When the same fault mechanism
//!   is triggered by multiple error sources, probabilities are combined
//!   using p1*(1-p2) + p2*(1-p1).
//!
//! # Measurement Noise Model (MNM)
//!
//! The [`DemSampler`] provides both raw measurement and detector-event
//! output from a single mechanism engine. It replaces the former `MemBuilder`
//! (measurement-level) and `DemSamplerBuilder` (detector-level) paths with a
//! unified interface that validates detector definitions at build time.

mod builder;
pub(crate) use builder::circuit_influence_map;
mod dem_sampler;
mod equivalence;
mod inline;
pub(crate) use inline::{ExactPauliConversion, exact_pauli_terms};
mod mem_builder;
pub(crate) mod sampler;
mod slice;
mod types;

pub(crate) use builder::validate_idle_noise_targets;
pub use builder::{
    DemBuilder, DemBuilderError, ParsedDetector, ParsedObservable, derive_detector_sectors,
    derive_detector_sectors_from_tick_circuit, parse_detectors_json, parse_observables_json,
    resolve_result_tags,
};
pub use dem_sampler::{SamplingEngine, SamplingStatistics};
pub use equivalence::{
    ComparisonDetails, ComparisonMethod, DemParseError, EffectKey, EquivalenceResult,
    MechanismComponent, ParsedDem, ParsedMechanism, ProbabilityMismatch, compare_dems_exact,
    compare_dems_statistical, verify_dem_equivalence,
};
pub use inline::{INLINE_NOISE_ATTRIBUTE, tick_uses_inline_noise, uses_inline_noise};
pub use mem_builder::MemBuilder;
/// The batch type [`DemSampler::sample_shots`] returns, so it can be named from
/// this crate without a separate `pecos-decoders` dependency.
pub use pecos_decoders::batch::SampleBatch;
pub use sampler::{
    DemSampler, DemSamplerBuilder, DetectorValidationError, DualSampleResult, OutputMode,
    SampleShotsError, SamplerLabels,
};
pub use slice::{
    ComposedDem, ComposedDetectorAddress, DEM_SLICE_ROUND_ATTRIBUTE, DemBoundaryKind,
    DemComposeDiagnostics, DemDetectorPlacement, DemSlice, DemSliceComposeError,
    DemSliceContribution, DemSliceDetector, DemSliceInstance, DemSliceRoundSchedule,
    DemTemporalHorizon, DemWindowSpec, RelativeDetectorTarget, SliceFaultMechanism,
};
pub use types::{
    ContributionEffectSummary, ContributionRenderRecord, ContributionRenderStrategy,
    ContributionRenderSummary, DecomposedFault, DemOutput, DetectorDef, DetectorErrorModel,
    DirectSourceFamily, FaultContribution, FaultMechanism, FaultSourceType, IdleNoiseFamily,
    MeasurementCrosstalkDemMode, MeasurementCrosstalkTransitionModel, MeasurementMechanism,
    MeasurementNoiseChannelResidual, MeasurementNoiseKind, MeasurementNoiseModel,
    NoiseChannelError, NoiseChannelKind, NoiseChannelResidual, NoiseConfig, PAULI_1Q_ORDER,
    PAULI_2Q_ORDER, PauliProbs, PauliWeights, PecosDemMetadataError, PerGateTypeNoise,
    ReplacementBranchApproximation, ReplacementBranchImpact, TerminalDecompositionError,
    TwoDetectorDirectRenderPolicy, combine_probabilities, omitted_two_qubit_gate_pauli_twirl,
    record_offset_to_absolute_index,
};
pub(crate) use types::{SourceMetadata, fit_exclusive_signatures};

#[cfg(test)]
mod map_only_tests;
