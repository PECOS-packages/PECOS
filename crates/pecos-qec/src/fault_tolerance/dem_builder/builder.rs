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

//! DEM (Detector Error Model) builder implementation.
//!
//! This module provides the main builder for constructing DEMs from fault
//! influence maps and detector/DEM-output metadata.

use super::types::{
    DemOutput, DetectorDef, DetectorErrorModel, DirectSourceComponents, DirectSourceFamily,
    FaultMechanism, IdleChannelFamilies, MeasurementCrosstalkDemMode, MeasurementNoiseKind,
    NoiseChannelKind, NoiseChannelResidual, NoiseConfig, PauliProbs, PerGateTypeNoise,
    ReplacementBranchApproximation, SourceMetadata, fit_exclusive_signatures,
    is_two_qubit_noise_gate, record_offset_to_absolute_index, validate_exclusive_probabilities,
    validate_idle_probabilities,
};
use crate::fault_tolerance::circuit_definitions::{
    CircuitDefinitions, DefinitionError, definitions_from_dag_circuit,
};
use crate::fault_tolerance::propagator::dag::DagSpacetimeLocation;
use crate::fault_tolerance::propagator::{
    DagFaultInfluenceMap, Direction, Pauli, is_supported_noop_or_metadata_gate,
    is_supported_prep_gate,
};
use pecos_core::BitSet;
use pecos_core::gate_type::GateType;
use pecos_quantum::{
    MeasurementClass, parse_fault_sector, parse_measurement_classes, resolve_detector_fault_sector,
    validate_measurement_classes_length,
};
use pecos_simulators::{
    PauliProp, SymbolicMeasurementResult, SymbolicSparseStab,
    symbolic_sparse_stab::MeasurementHistory,
};
use smallvec::SmallVec;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

// ============================================================================
// JSON Parsing Types
// ============================================================================

/// Parsed detector from JSON metadata.
#[derive(Debug, Clone)]
pub struct ParsedDetector {
    /// Declared identifier.
    pub id: u32,
    /// Optional detector annotation coordinates, with arbitrary dimension.
    pub coords: Option<Vec<f64>>,
    /// Measurement record offsets.
    pub records: Vec<i32>,
    /// Stable measurement identifiers.
    pub meas_ids: Vec<usize>,
    /// Human-readable name from the metadata JSON's `label` field.
    pub label: Option<String>,
    /// Optional detector fault sector.
    pub fault_sector: Option<String>,
}

/// Parsed observable from JSON metadata.
#[derive(Debug, Clone)]
pub struct ParsedObservable {
    /// Declared identifier.
    pub id: u32,
    /// Measurement record offsets.
    pub records: Vec<i32>,
    /// Stable measurement identifiers.
    pub meas_ids: Vec<usize>,
    /// Human-readable name from the metadata JSON's `label` field.
    ///
    /// The metadata format has always carried this and callers already write
    /// it, but it used to be parsed and dropped, leaving circuit annotations as
    /// the only way to get a label onto an observable.
    pub label: Option<String>,
    /// Noiseless observable value from metadata; fault effects do not apply it.
    pub reference: Option<u8>,
}

// ============================================================================
// DEM Builder
// ============================================================================

/// Builder for Detector Error Models (DEMs).
///
/// # Simple API (recommended)
///
/// For most use cases, use the one-liner:
///
/// ```
/// use pecos_qec::fault_tolerance::dem_builder::DemBuilder;
/// use pecos_quantum::DagCircuit;
///
/// // Build DEM from circuit + noise (reads detectors from circuit metadata)
/// let dag = DagCircuit::new();
/// let dem = DemBuilder::from_circuit(&dag, 0.001, 0.01, 0.001, 0.001).unwrap();
/// assert_eq!(dem.num_detectors(), 0);
/// ```
///
/// Also works with `TickCircuit`:
///
/// ```
/// use pecos_qec::fault_tolerance::dem_builder::DemBuilder;
/// use pecos_quantum::TickCircuit;
///
/// let tc = TickCircuit::new();
/// let dem = DemBuilder::from_tick_circuit(&tc, 0.001, 0.01, 0.001, 0.001).unwrap();
/// assert_eq!(dem.num_detectors(), 0);
/// ```
///
/// # Advanced API
///
/// For custom influence maps, non-standard noise, or manual detector
/// definitions, use the step-by-step builder:
///
/// ```no_run
/// # use pecos_qec::fault_tolerance::dem_builder::DemBuilder;
/// # use pecos_qec::fault_tolerance::propagator::DagFaultInfluenceMap;
/// # let influence_map = DagFaultInfluenceMap::with_capacity(0);
/// let dem = DemBuilder::new(&influence_map)
///     .with_noise(0.01, 0.01, 0.01, 0.01)
///     .with_detectors_json("[]").unwrap()
///     .build().unwrap();
/// ```
pub struct DemBuilder<'a> {
    /// Reference to the fault influence map.
    influence_map: &'a DagFaultInfluenceMap,
    /// Uniform-depolarizing noise configuration. When `per_gate` is also
    /// set, its per-qubit / per-Pauli overrides take precedence; this
    /// `NoiseConfig` still seeds measurement/prep scalars.
    noise: NoiseConfig,
    noise_kind_explicit: bool,
    /// Optional per-gate-type per-Pauli noise spec. Mirrors the
    /// `DemSamplerBuilder` path so DEM text export reflects the same
    /// asymmetric noise structure that the sampler does.
    per_gate: Option<PerGateTypeNoise>,
    /// Parsed detector definitions.
    detectors: Vec<ParsedDetector>,
    measurement_classes: Option<Vec<Option<MeasurementClass>>>,
    /// Parsed observable definitions.
    observables: Vec<ParsedObservable>,
    /// Total number of measurements in the circuit.
    num_measurements: usize,
    /// Optional circuit context for future exact replacement-branch replay.
    exact_branch_context: Option<ExactBranchReplayContext<'a>>,
    /// The immutable replay circuit is preflighted when its context is attached.
    exact_branch_unsupported_gate: Option<crate::fault_tolerance::UnsupportedGateError>,
    /// Ideal symbolic measurement history shared by exact branch replays.
    exact_ideal_history_cache: RefCell<Option<Rc<ExactIdealReplay>>>,
    /// Per-gate cache for exact replacement-branch replay effects.
    exact_branch_cache: RefCell<BTreeMap<usize, ExactBranchReplayAnalysis>>,
}

#[derive(Debug)]
struct ExactIdealReplay {
    history: MeasurementHistory,
    influence_to_history: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
struct ExactBranchReplayContext<'a> {
    circuit: &'a pecos_quantum::DagCircuit,
}

#[derive(Debug, Clone)]
struct ExactBranchReplayAnalysis {
    base_effect: FaultMechanism,
    branch_effects: [[FaultMechanism; 4]; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExactBranchReplayRequest {
    gate_node: usize,
    gate_type: GateType,
    loc_indices: [usize; 2],
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MeasurementParityExpression {
    dependencies: BitSet,
    flip: bool,
}

#[derive(Default)]
struct RecordFlipMappings {
    records: BTreeMap<(usize, usize), usize>,
    detectors: BTreeMap<usize, Vec<u32>>,
    observables: BTreeMap<usize, Vec<u32>>,
}

impl<'a> DemBuilder<'a> {
    /// Build a `DetectorErrorModel` directly from a circuit and noise.
    ///
    /// One-liner for the common case. Reads detector/DEM output definitions
    /// from circuit metadata (`"detectors"`, `"observables"` attributes) and annotations.
    ///
    /// ```
    /// use pecos_qec::fault_tolerance::dem_builder::DemBuilder;
    /// use pecos_quantum::DagCircuit;
    ///
    /// let dag = DagCircuit::new();
    /// let dem = DemBuilder::from_circuit(&dag, 0.001, 0.01, 0.001, 0.001).unwrap();
    /// assert_eq!(dem.num_detectors(), 0);
    /// ```
    /// Build a `DetectorErrorModel` directly from a `DagCircuit` and noise.
    ///
    /// One-liner for the common case. Reads detector/DEM output definitions
    /// from circuit metadata and annotations.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed metadata or an unsupported gate.
    pub fn from_circuit(
        circuit: &pecos_quantum::DagCircuit,
        p1: f64,
        p2: f64,
        p_meas: f64,
        p_prep: f64,
    ) -> Result<DetectorErrorModel, DemBuilderError> {
        Self::try_from_circuit(circuit, p1, p2, p_meas, p_prep)
    }

    /// Try to build a `DetectorErrorModel` directly from a `DagCircuit` and noise.
    ///
    /// Reads detector/DEM output definitions through the shared circuit reader.
    ///
    /// # Errors
    ///
    /// Returns an error if detector or observable metadata is malformed or if
    /// the circuit contains a gate Pauli propagation cannot represent.
    ///
    /// Returns [`DemBuilderError::Definition`] when metadata and annotations
    /// disagree, attributes have invalid types, measurement counts differ, or
    /// detector coordinates cannot be represented in the DEM.
    pub fn try_from_circuit(
        circuit: &pecos_quantum::DagCircuit,
        p1: f64,
        p2: f64,
        p_meas: f64,
        p_prep: f64,
    ) -> Result<DetectorErrorModel, DemBuilderError> {
        build_dem_from_circuit(circuit, NoiseConfig::new(p1, p2, p_meas, p_prep))
    }

    /// Try to build a `DetectorErrorModel` directly from a `DagCircuit` and
    /// full noise configuration.
    ///
    /// Reads detector/DEM output definitions through the shared circuit reader.
    ///
    /// # Errors
    ///
    /// Returns an error if detector or observable metadata is malformed or if
    /// the circuit contains a gate Pauli propagation cannot represent.
    ///
    /// Returns [`DemBuilderError::Definition`] when metadata and annotations
    /// disagree, attributes have invalid types, measurement counts differ, or
    /// detector coordinates cannot be represented in the DEM.
    pub fn try_from_circuit_with_noise_config(
        circuit: &pecos_quantum::DagCircuit,
        noise: NoiseConfig,
    ) -> Result<DetectorErrorModel, DemBuilderError> {
        build_dem_from_circuit(circuit, noise)
    }

    /// Build a `DetectorErrorModel` from a `TickCircuit` and noise.
    ///
    /// Converts to `DagCircuit` internally.
    ///
    /// # Errors
    ///
    /// Returns an error for conversion failure, malformed metadata, or an
    /// unsupported gate.
    pub fn from_tick_circuit(
        circuit: &pecos_quantum::TickCircuit,
        p1: f64,
        p2: f64,
        p_meas: f64,
        p_prep: f64,
    ) -> Result<DetectorErrorModel, DemBuilderError> {
        Self::try_from_tick_circuit(circuit, p1, p2, p_meas, p_prep)
    }

    /// Try to build a `DetectorErrorModel` from a `TickCircuit` and noise.
    ///
    /// Converts to `DagCircuit` internally and returns parser errors instead
    /// of dropping malformed metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if detector or observable metadata is malformed, the
    /// circuit contains a gate Pauli propagation cannot represent, or the
    /// `TickCircuit` cannot be converted to a `DagCircuit` (two measurements
    /// sharing a `MeasId`).
    ///
    /// Returns [`DemBuilderError::Definition`] when metadata and annotations
    /// disagree, attributes have invalid types, measurement counts differ, or
    /// detector coordinates cannot be represented in the DEM.
    pub fn try_from_tick_circuit(
        circuit: &pecos_quantum::TickCircuit,
        p1: f64,
        p2: f64,
        p_meas: f64,
        p_prep: f64,
    ) -> Result<DetectorErrorModel, DemBuilderError> {
        crate::fault_tolerance::noise_attributes::validate_tick_noise_attributes(circuit)
            .map_err(DemBuilderError::ConfigurationError)?;
        if super::inline::tick_uses_inline_noise(circuit) {
            let dag = pecos_quantum::DagCircuit::try_from(circuit)
                .map_err(|err| DemBuilderError::ConfigurationError(err.to_string()))?;
            return super::inline::build_inline_dem(
                &dag,
                &NoiseConfig::new(p1, p2, p_meas, p_prep),
            );
        }
        if let Some(error) =
            crate::fault_tolerance::propagator::first_unsupported_tick_gate(circuit)
        {
            return Err(DemBuilderError::UnsupportedGate(error));
        }
        let dag = pecos_quantum::DagCircuit::try_from(circuit)
            .map_err(|err| DemBuilderError::ConfigurationError(err.to_string()))?;
        build_dem_from_circuit(&dag, NoiseConfig::new(p1, p2, p_meas, p_prep))
    }

    /// Try to build a `DetectorErrorModel` from a `TickCircuit` and full noise
    /// configuration.
    ///
    /// Converts to `DagCircuit` internally and returns parser errors instead
    /// of dropping malformed metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if detector or observable metadata is malformed, the
    /// circuit contains a gate Pauli propagation cannot represent, or the
    /// `TickCircuit` cannot be converted to a `DagCircuit` (two measurements
    /// sharing a `MeasId`).
    ///
    /// Returns [`DemBuilderError::Definition`] when metadata and annotations
    /// disagree, attributes have invalid types, measurement counts differ, or
    /// detector coordinates cannot be represented in the DEM.
    pub fn try_from_tick_circuit_with_noise_config(
        circuit: &pecos_quantum::TickCircuit,
        noise: NoiseConfig,
    ) -> Result<DetectorErrorModel, DemBuilderError> {
        crate::fault_tolerance::noise_attributes::validate_tick_noise_attributes(circuit)
            .map_err(DemBuilderError::ConfigurationError)?;
        if super::inline::tick_uses_inline_noise(circuit) {
            let dag = pecos_quantum::DagCircuit::try_from(circuit)
                .map_err(|err| DemBuilderError::ConfigurationError(err.to_string()))?;
            return super::inline::build_inline_dem(&dag, &noise);
        }
        if let Some(error) =
            crate::fault_tolerance::propagator::first_unsupported_tick_gate(circuit)
        {
            return Err(DemBuilderError::UnsupportedGate(error));
        }
        let dag = pecos_quantum::DagCircuit::try_from(circuit)
            .map_err(|err| DemBuilderError::ConfigurationError(err.to_string()))?;
        build_dem_from_circuit(&dag, noise)
    }

    /// Creates a new DEM builder from a fault influence map.
    #[must_use]
    pub fn new(influence_map: &'a DagFaultInfluenceMap) -> Self {
        Self {
            influence_map,
            noise: NoiseConfig::default(),
            noise_kind_explicit: false,
            per_gate: None,
            detectors: Vec::new(),
            measurement_classes: None,
            observables: Vec::new(),
            num_measurements: influence_map.measurements.len(),
            exact_branch_context: None,
            exact_branch_unsupported_gate: None,
            exact_ideal_history_cache: RefCell::new(None),
            exact_branch_cache: RefCell::new(BTreeMap::new()),
        }
    }

    fn clear_exact_branch_cache(&mut self) {
        self.exact_branch_cache.get_mut().clear();
        self.exact_ideal_history_cache.get_mut().take();
    }

    /// Sets the noise configuration from individual parameters.
    ///
    /// Replaces the scalar configuration, including any explicit measurement-noise
    /// kind. An attached per-gate configuration supplies its base kind in either
    /// setter order; without one, the kind defaults to `StateFlip`.
    #[must_use]
    pub fn with_noise(mut self, p1: f64, p2: f64, p_meas: f64, p_prep: f64) -> Self {
        let kind = self
            .per_gate
            .as_ref()
            .map_or_else(MeasurementNoiseKind::default, |config| {
                config.base.measurement_noise_kind
            });
        self.noise = NoiseConfig::new(p1, p2, p_meas, p_prep).set_measurement_noise_kind(kind);
        self.noise_kind_explicit = false;
        self
    }

    /// Sets the full noise configuration (supports custom weights, T1/T2, idle).
    ///
    /// When combined with `with_per_gate_noise`, both configurations must use
    /// the same `measurement_noise_kind`; build rejects a mismatch in either order.
    #[must_use]
    pub fn with_noise_config(mut self, noise: NoiseConfig) -> Self {
        self.noise = noise;
        self.noise_kind_explicit = true;
        self
    }

    /// Attach the immutable circuit used for exact branch replay.
    ///
    /// Its gate eligibility is cached here; build methods report the diagnostic
    /// without repeating this preflight. Replacing the context refreshes the cache.
    #[must_use]
    pub fn with_exact_branch_replay_context(
        mut self,
        circuit: &'a pecos_quantum::DagCircuit,
    ) -> Self {
        self.exact_branch_unsupported_gate =
            crate::fault_tolerance::propagator::DagPropagator::new(circuit)
                .first_unsupported_gate()
                .cloned();
        self.exact_branch_context = Some(ExactBranchReplayContext { circuit });
        self.clear_exact_branch_cache();
        self
    }

    /// Attach per-gate-type per-Pauli noise. When present, overrides
    /// [`Self::with_noise`] scalars for gate types in the spec's maps.
    /// Mirrors
    /// [`crate::fault_tolerance::dem_builder::DemSamplerBuilder::with_per_gate_noise`]
    /// so the DEM text output reflects the same noise structure.
    ///
    /// When combined with `with_noise_config`, both configurations must use
    /// the same `measurement_noise_kind`; build rejects a mismatch in either order.
    #[must_use]
    pub fn with_per_gate_noise(mut self, cfg: PerGateTypeNoise) -> Self {
        self.noise.p_meas = cfg.p_meas;
        if !self.noise_kind_explicit {
            self.noise.measurement_noise_kind = cfg.base.measurement_noise_kind;
        }
        self.noise.p_prep = cfg.p_init;
        self.per_gate = Some(cfg);
        self
    }

    /// Resolve preparation X-error rate at a specific location.
    fn init_rate_for_loc(&self, loc: &DagSpacetimeLocation) -> f64 {
        if let Some(pg) = &self.per_gate
            && let Some(q) = loc.qubits.first()
        {
            return pg.init_rate_on(*q);
        }
        self.noise.p_prep
    }

    /// Resolve measurement-noise rate at a specific location.
    fn measurement_rate_for_loc(&self, loc: &DagSpacetimeLocation) -> f64 {
        if let Some(pg) = &self.per_gate
            && let Some(q) = loc.qubits.first()
        {
            return pg.measurement_rate_on(*q);
        }
        self.noise.p_meas
    }

    /// Resolve `[rate_X, rate_Y, rate_Z]` for a 1Q gate location.
    fn rates_1q_for_loc(&self, loc: &DagSpacetimeLocation) -> [f64; 3] {
        if let Some(pg) = &self.per_gate {
            return pg.rates_1q_for_operation(
                loc.gate_type,
                loc.noise_gate_type,
                loc.qubits.first().copied(),
            );
        }
        self.noise
            .rates_1q_for_operation(loc.gate_type, loc.noise_gate_type)
    }

    /// Resolve the categorical Pauli channel for an explicit idle location.
    fn idle_probabilities_for_loc(
        &self,
        loc: &DagSpacetimeLocation,
    ) -> Result<IdleChannelFamilies, DemBuilderError> {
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
                validate_idle_probabilities(probabilities, "per-gate")
                    .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
                return Ok(IdleChannelFamilies {
                    exclusive: smallvec::smallvec![probabilities],
                    independent: SmallVec::new(),
                });
            }
            if pg.base.uses_dedicated_idle_noise() {
                return pg
                    .base
                    .try_idle_channel_families(loc.idle_duration)
                    .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()));
            }
            return Ok(IdleChannelFamilies::default());
        }

        if self.noise.uses_dedicated_idle_noise() {
            return self
                .noise
                .try_idle_channel_families(loc.idle_duration)
                .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()));
        }
        Ok(IdleChannelFamilies::default())
    }

    /// Resolve the 15-entry 2Q per-Pauli-pair rate array for a gate
    /// spanning two fault locations.
    fn rates_2q_for_locs(
        &self,
        loc1: &DagSpacetimeLocation,
        loc2: &DagSpacetimeLocation,
    ) -> [f64; 15] {
        if let Some(pg) = &self.per_gate {
            let gate = loc1.gate_type;
            let mut qubits = loc1
                .qubits
                .iter()
                .copied()
                .chain(loc2.qubits.iter().copied());
            if let (Some(qc), Some(qt)) = (qubits.next(), qubits.next()) {
                return std::array::from_fn(|i| pg.rate_2q_on(gate, qc, qt, i));
            }
            return std::array::from_fn(|i| pg.rate_2q(gate, i));
        }
        self.noise
            .rates_2q_for_operation(loc1.gate_type, loc1.clifford)
    }

    /// Sets the number of measurements (used for record offset calculation).
    #[must_use]
    pub fn with_num_measurements(mut self, num: usize) -> Self {
        self.num_measurements = num;
        self.clear_exact_branch_cache();
        self
    }

    /// Parses and sets detector definitions from JSON.
    ///
    /// Each object accepts either `"id"` or `"detector_id"` as the identifier key.
    ///
    /// Expected format:
    /// ```json
    /// [
    ///   {"id": 0, "coords": [0.0, 0.0, 0.0], "records": [-1, -5]},
    ///   {"detector_id": 1, "coords": [1.0, 0.0, 0.0], "records": [-2]}
    /// ]
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the JSON is malformed.
    pub fn with_detectors_json(mut self, json: &str) -> Result<Self, DemBuilderError> {
        self.detectors = parse_detectors_json(json)?;
        self.clear_exact_branch_cache();
        Ok(self)
    }

    /// Sets per-measurement classes from JSON in the influence map's record order.
    ///
    /// Manual callers must supply classes in map record order, which need not
    /// match circuit emission order or stamped `MeasId` values. Length is checked
    /// at build time against the final measurement count.
    ///
    /// # Errors
    /// Rejects malformed class JSON, naming the record ordinal.
    pub fn with_measurement_classes_json(mut self, json: &str) -> Result<Self, DemBuilderError> {
        self.measurement_classes =
            Some(parse_measurement_classes(json).map_err(DemBuilderError::ParseError)?);
        Ok(self)
    }

    /// Parses and sets observable definitions from JSON.
    ///
    /// Tracked Paulis are carried by the influence map; this helper is only
    /// for observable metadata.
    ///
    /// Under `RecordFlip`, these record definitions determine readout effects. Gate
    /// faults still use an existing same-id influence output. A standalone influence
    /// map does not retain that output's original record set, so agreement with JSON
    /// cannot be checked here; supply definitions from the same circuit. Circuit
    /// entry points validate annotation/metadata agreement before building the map.
    ///
    /// Each object accepts either `"id"` or `"observable_id"` as the identifier key.
    ///
    /// # Errors
    ///
    /// Returns an error if the JSON is malformed.
    pub fn with_observables_json(mut self, json: &str) -> Result<Self, DemBuilderError> {
        self.observables = parse_observables_json(json)?;
        self.clear_exact_branch_cache();
        Ok(self)
    }

    /// Installs reader-resolved emission positions through the existing record path.
    pub(crate) fn with_circuit_definitions(
        mut self,
        definitions: CircuitDefinitions,
    ) -> Result<Self, DemBuilderError> {
        let records = |positions: Vec<usize>| {
            positions
                .into_iter()
                .map(|position| {
                    // Subtract one before conversion so i32::MIN remains representable.
                    i32::try_from(definitions.num_measurements - position - 1)
                        .map(|offset| -offset - 1)
                        .map_err(|_| DemBuilderError::ConfigurationError(
                            format!("measurement position {position} cannot fit a negative i32 record offset"),
                        ))
                })
                .collect::<Result<Vec<_>, _>>()
        };
        self.detectors = definitions
            .detectors
            .into_iter()
            .map(|detector| {
                Ok(ParsedDetector {
                    fault_sector: detector.fault_sector,
                    id: detector.id,
                    coords: detector.coords,
                    label: detector.label,
                    records: records(detector.measurements)?,
                    meas_ids: Vec::new(),
                })
            })
            .collect::<Result<_, DemBuilderError>>()?;
        self.observables = definitions
            .observables
            .into_iter()
            .map(|observable| {
                Ok(ParsedObservable {
                    id: observable.id,
                    label: observable.label,
                    reference: observable.reference,
                    records: records(observable.measurements)?,
                    meas_ids: Vec::new(),
                })
            })
            .collect::<Result<_, DemBuilderError>>()?;
        self.measurement_classes = definitions.measurement_classes;
        self.num_measurements = definitions.num_measurements;
        self.clear_exact_branch_cache();
        Ok(self)
    }

    /// Sets observable definitions from measurement-record offsets.
    #[must_use]
    pub fn with_observable_records(mut self, records: Vec<Vec<i32>>) -> Self {
        self.observables = records
            .into_iter()
            .enumerate()
            .map(|(id, records)| ParsedObservable {
                #[allow(clippy::cast_possible_truncation)] // observable count fits in u32
                id: id as u32,
                records,
                meas_ids: Vec::new(),
                label: None,
                reference: None,
            })
            .collect();
        self.clear_exact_branch_cache();
        self
    }

    /// Resolves a JSON `meas_id` to a circuit measurement-record index.
    ///
    /// When the circuit carries stable `MeasId`s (the traced
    /// `from_guppy`/`from_circuit` path), `meas_id` is interpreted as that
    /// **stable stamped id** and looked up in `influence_map.meas_ids` -- so a
    /// non-sequential traced id (e.g. the QIS result slot) resolves correctly
    /// regardless of compilation reordering. When no stable ids are present
    /// (the decoupled/raw builder with an empty influence map), `meas_id` is a
    /// positional measurement index (the legacy escape hatch). Returns the
    /// `0..num_measurements` record index, or `None` if the id is absent.
    fn resolve_meas_id_to_map_index(&self, meas_id: usize) -> Option<usize> {
        if self.influence_map.meas_ids.is_empty() {
            return (meas_id < self.num_measurements).then_some(meas_id);
        }
        self.influence_map
            .meas_ids
            .iter()
            .position(|mid| mid.index() == meas_id)
    }

    fn meas_id_to_record_offset(&self, meas_id: usize) -> Option<i32> {
        let index = self.resolve_meas_id_to_map_index(meas_id)?;
        let measurement = i64::try_from(index).ok()?;
        let total = i64::try_from(self.num_measurements).ok()?;
        i32::try_from(measurement - total).ok()
    }

    /// Fail loud if any detector/observable references a measurement that does
    /// not exist, instead of silently dropping it and weakening the DEM.
    ///
    /// `records` and `meas_ids` are alternative ways to name the *same*
    /// measurements (the parser allows neither both-empty). Each used
    /// reference must resolve in range. When an entry carries **both**, they
    /// must be redundant -- `meas_ids` must resolve to exactly the `records`
    /// set -- otherwise the DEM the builder produces (which consumes
    /// `records`) would silently differ from what `meas_ids` asked for. The
    /// surface `logical_circuit` path emits both redundantly; a non-redundant
    /// pair is a caller error and fails loud here.
    ///
    /// # Errors
    /// Returns [`DemBuilderError::ParseError`] if a used record offset is out
    /// of range, a used `meas_id` is absent, or a both-present entry's
    /// `records` and `meas_ids` disagree.
    fn validate_metadata_refs(&self) -> Result<(), DemBuilderError> {
        let check = |kind: &str, id: u32, records: &[i32], meas_ids: &[usize]| {
            for &rec in records {
                if record_offset_to_absolute_index(self.num_measurements, rec)
                    .filter(|&index| index < self.num_measurements)
                    .is_none()
                {
                    return Err(DemBuilderError::ParseError(format!(
                        "{kind} {id} references record offset {rec}, which \
                         is out of range for a circuit with {} \
                         measurement(s)",
                        self.num_measurements
                    )));
                }
            }
            for &mid in meas_ids {
                self.meas_id_to_record_offset(mid).ok_or_else(|| {
                    DemBuilderError::ParseError(format!(
                        "{kind} {id} references meas_id {mid}, which is not \
                         present in the circuit's {} measurement(s)",
                        self.num_measurements
                    ))
                })?;
            }
            if !records.is_empty() && !meas_ids.is_empty() {
                let mut a = self.measurement_indices_from_refs(records, &[])?;
                let mut b = self.measurement_indices_from_refs(&[], meas_ids)?;
                a.sort_unstable();
                b.sort_unstable();
                if a != b {
                    return Err(DemBuilderError::ParseError(format!(
                        "{kind} {id} has both 'records' and 'meas_ids' but \
                         they reference different measurements (records map \
                         to positions {a:?}, meas_ids resolve to {b:?}); they \
                         are alternatives, not additive -- the builder would \
                         consume only 'records' and silently drop the rest"
                    )));
                }
            }
            Ok(())
        };
        for d in &self.detectors {
            check("Detector", d.id, &d.records, &d.meas_ids)?;
        }
        for o in &self.observables {
            check("Observable", o.id, &o.records, &o.meas_ids)?;
        }
        Ok(())
    }

    fn effective_record_offsets(&self, records: &[i32], meas_ids: &[usize]) -> Vec<i32> {
        if !records.is_empty() {
            return records.to_vec();
        }
        meas_ids
            .iter()
            .filter_map(|&meas_id| self.meas_id_to_record_offset(meas_id))
            .collect()
    }

    /// Resolve references into influence-map positions. Records and legacy
    /// positional IDs name emission positions; stamped IDs resolve to map positions.
    fn measurement_indices_from_refs(
        &self,
        records: &[i32],
        meas_ids: &[usize],
    ) -> Result<Vec<usize>, DemBuilderError> {
        let translate = |record_index| {
            (record_index < self.num_measurements)
                .then_some(record_index)
                .ok_or_else(|| {
                    DemBuilderError::ConfigurationError(format!(
                        "record position {record_index} has no measurement in the influence map"
                    ))
                })
        };
        if !records.is_empty() {
            return records
                .iter()
                .map(|&rec| {
                    record_offset_to_absolute_index(self.num_measurements, rec).ok_or_else(|| {
                        DemBuilderError::ParseError(format!(
                            "record offset {rec} is out of range for a circuit with {} measurement(s)",
                            self.num_measurements
                        ))
                    })
                    .and_then(translate)
                })
                .collect();
        }

        meas_ids
            .iter()
            .map(|&meas_id| {
                self.resolve_meas_id_to_map_index(meas_id)
                    .ok_or_else(|| {
                        DemBuilderError::ParseError(format!(
                            "meas_id {meas_id} is not present in the circuit's {} measurement(s)",
                            self.num_measurements
                        ))
                    })
                    .and_then(|index| {
                        if self.influence_map.meas_ids.is_empty() {
                            translate(index)
                        } else {
                            Ok(index)
                        }
                    })
            })
            .collect()
    }

    /// Rejects a `num_measurements` that disagrees with a non-empty influence
    /// map.
    ///
    /// When the builder is fed a real circuit (the influence map has
    /// measurements), record offsets and `meas_id`s are defined against that
    /// circuit's actual measurement record. A caller-supplied
    /// `with_num_measurements` that differs would let out-of-range refs pass
    /// [`Self::validate_metadata_refs`] and silently misbind, so it is an
    /// error. An empty influence map keeps the escape hatch: the count is then
    /// purely declarative. `try_build` still checks every record and positional
    /// id against that count; `build` permits opaque record coordinates only when
    /// measurement classes are absent.
    fn validate_measurement_count(&self) -> Result<(), DemBuilderError> {
        let actual = self.influence_map.measurements.len();
        if actual != 0 && self.num_measurements != actual {
            return Err(DemBuilderError::ParseError(format!(
                "num_measurements={} disagrees with the {actual} measurement(s) \
                 the circuit performs; the declared count must match so \
                 detector/observable record offsets resolve correctly",
                self.num_measurements
            )));
        }
        reject_duplicate_stamped_meas_ids(self.influence_map)
    }

    /// Validates metadata refs, then builds the Detector Error Model.
    ///
    /// This is the fail-loud entry point. Every path that ingests
    /// detector/observable metadata derived from a circuit (the
    /// `from_circuit` family, [`DemSampler::from_circuit`], and the public
    /// Python `DemBuilder.build`) must go through here so an out-of-range
    /// record offset or `meas_id` is rejected rather than silently dropped.
    ///
    /// [`Self::build`] also returns a `Result`, but permits raw, decoupled
    /// construction with opaque record coordinates when classes are absent.
    /// With classes, both methods validate the count and metadata references.
    ///
    /// # Errors
    ///
    /// Returns [`DemBuilderError::ParseError`] if `num_measurements` disagrees
    /// with a non-empty influence map, a used record offset is out of range,
    /// a used `meas_id` is not present in the circuit (resolved against the
    /// stable stamped ids when available, else positionally), or a
    /// both-present entry's `records` and `meas_ids` are not redundant. Also
    /// rejects a measurement-class list length that differs from the count or
    /// an explicit fault sector that disagrees with the derived label. Returns
    /// [`DemBuilderError::ConfigurationError`] for an invalid noise input or a
    /// non-positive signature-channel character.
    pub fn try_build(&self) -> Result<DetectorErrorModel, DemBuilderError> {
        self.validate_supported_gates()?;
        self.validate_measurement_count()?;
        self.validate_metadata_refs()?;
        self.validate_measurement_classes_length()?;
        self.validate_noise_configuration()?;
        self.validate_measurement_crosstalk_dem_mode()?;
        self.validate_idle_noise()?;
        self.build_inner()
    }

    fn validate_supported_gates(&self) -> Result<(), DemBuilderError> {
        self.influence_map
            .validate_noise_attributes()
            .map_err(DemBuilderError::ConfigurationError)?;
        if let Some(error) = self.influence_map.unsupported_gate() {
            return Err(DemBuilderError::UnsupportedGate(error.clone()));
        }
        if let Some(error) = &self.exact_branch_unsupported_gate {
            return Err(DemBuilderError::UnsupportedGate(error.clone()));
        }
        Ok(())
    }

    /// Builds the Detector Error Model with source tracking.
    ///
    /// This performs fault propagation analysis and tracks error sources (X/Z vs Y)
    /// through the pipeline, enabling accurate direct/decomposed form splitting.
    ///
    /// Use `dem.to_string()` or `dem.to_string_decomposed()` for output.
    ///
    /// With measurement classes, this validates the count and all metadata refs.
    /// Active record-flip noise also validates all detector and observable references.
    /// Otherwise, without classes this does **not** validate metadata refs; callers
    /// ingesting circuit-derived metadata must use [`Self::try_build`] instead.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported circuit gate, invalid noise or
    /// replacement-branch configuration, or failed signature conversion.
    /// With classes, also rejects invalid counts or metadata references, a
    /// class-list length that differs from the count, or an explicit fault
    /// sector that disagrees with the derived label.
    pub fn build(&self) -> Result<DetectorErrorModel, DemBuilderError> {
        self.validate_supported_gates()?;
        if self.measurement_classes.is_some() {
            self.validate_measurement_count()?;
            self.validate_metadata_refs()?;
            self.validate_measurement_classes_length()?;
        }
        self.validate_noise_configuration()?;
        self.validate_measurement_crosstalk_dem_mode()?;
        self.validate_idle_noise()?;
        self.build_inner()
    }

    fn validate_measurement_classes_length(&self) -> Result<(), DemBuilderError> {
        match &self.measurement_classes {
            Some(classes) => validate_measurement_classes_length(classes, self.num_measurements)
                .map_err(DemBuilderError::ParseError),
            None => Ok(()),
        }
    }

    fn detector_fault_sector(
        &self,
        detector: &ParsedDetector,
    ) -> Result<Option<String>, DemBuilderError> {
        let Some(classes) = &self.measurement_classes else {
            return Ok(detector.fault_sector.clone());
        };
        resolve_detector_fault_sector(
            detector.id,
            detector.fault_sector.as_deref(),
            &self.measurement_indices_from_refs(&detector.records, &detector.meas_ids)?,
            classes,
        )
        .map_err(DemBuilderError::ParseError)
    }

    fn build_inner(&self) -> Result<DetectorErrorModel, DemBuilderError> {
        let num_influence_dem_outputs = self
            .num_influence_dem_outputs()
            .max(self.influence_map.dem_output_metadata.len());
        let mut dem =
            DetectorErrorModel::with_capacity(self.detectors.len(), self.observables.len());

        // Add detector definitions
        for det in &self.detectors {
            let mut def = DetectorDef::new(det.id);
            def.fault_sector = self.detector_fault_sector(det)?;
            if let Some(coords) = &det.coords {
                def = def.with_coords(coords.clone());
            }
            let records = self.effective_record_offsets(&det.records, &det.meas_ids);
            def = def.with_records(records.iter().copied());
            dem.add_detector(def);
        }

        // Add non-detector outputs carried directly by the influence map.
        // Metadata-bearing outputs use separate compact ID spaces for standard
        // observables and PECOS tracked Paulis.
        if self.influence_map.dem_output_metadata.is_empty() {
            for dem_output_idx in 0..num_influence_dem_outputs {
                #[allow(clippy::cast_possible_truncation)] // DEM output count fits in u32
                dem.add_observable(DemOutput::new(dem_output_idx as u32));
            }
        } else {
            for (internal_idx, metadata) in
                self.influence_map.dem_output_metadata.iter().enumerate()
            {
                #[allow(clippy::cast_possible_truncation)] // DEM output count fits in u32
                let internal_id = internal_idx as u32;
                if let Some(dem_output_id) = self
                    .influence_map
                    .tracked_pauli_id_for_internal_dem_output(internal_id)
                {
                    dem.add_tracked_pauli(DemOutput::from_metadata(dem_output_id, metadata));
                } else if let Some(dem_output_id) = self
                    .influence_map
                    .observable_id_for_internal_dem_output(internal_id)
                {
                    dem.add_observable(DemOutput::from_metadata(dem_output_id, metadata));
                }
            }
        }

        // Add observable definitions in the standard `L<n>` namespace.
        // Observable IDs are not shifted by tracked Paulis.
        for obs in &self.observables {
            let records = self.effective_record_offsets(&obs.records, &obs.meas_ids);
            let mut def = DemOutput::new(obs.id).with_records(records.iter().copied());
            if let Some(label) = &obs.label {
                def = def.with_label(label.clone());
            }
            dem.add_observable(def);
        }

        // Build measurement -> detector/DEM-output mappings
        let (meas_to_detectors, meas_to_observables) = self.build_measurement_mappings();

        // Process all fault locations with source tracking
        self.process_fault_locations_source_tracked(
            &mut dem,
            &meas_to_detectors,
            &meas_to_observables,
        )?;

        Ok(dem)
    }

    fn validate_noise_configuration(&self) -> Result<(), DemBuilderError> {
        self.noise
            .measurement_noise_kind
            .validate_per_gate_kind(self.per_gate.as_ref())?;
        // Validate exactly what this path consumes: per-gate noise or scalar tables.
        self.per_gate
            .as_ref()
            .map_or_else(
                || {
                    self.noise
                        .validate_gate_rate_keys(&self.influence_map.locations)
                },
                |noise| noise.validate_gate_rate_keys(&self.influence_map.locations),
            )
            .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
        if let Some(weights) = &self.noise.p2_weights {
            weights
                .validate_replacement_locations(
                    &self.influence_map.locations,
                    self.noise.p2_replacement_approximation,
                )
                .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
        }
        let has_replacement_branches = self
            .noise
            .p2_weights
            .as_ref()
            .is_some_and(super::types::PauliWeights::has_replacement_entries);
        if self.noise.p2_replacement_approximation
            == ReplacementBranchApproximation::ExactBranchReplay
            && has_replacement_branches
        {
            if let Some(context) = self.exact_branch_context {
                let requests =
                    context.replacement_branch_requests(&self.influence_map.locations)?;
                let weights = self
                    .noise
                    .p2_weights
                    .as_ref()
                    .expect("replacement entries exist");
                for request in &requests {
                    for (replacement_pauli, _weight) in weights.replacement_entries() {
                        let label = two_qubit_label_for_replay(replacement_pauli)?;
                        let _replacement_effect =
                            self.exact_replacement_branch_effect(context, *request, &label)?;
                    }
                }
                return Ok(());
            }
            return Err(DemBuilderError::ConfigurationError(
                super::types::EXACT_BRANCH_REPLAY_REQUIRES_PROVIDER.to_string(),
            ));
        }
        Ok(())
    }

    fn validate_measurement_crosstalk_dem_mode(&self) -> Result<(), DemBuilderError> {
        if self.noise.measurement_crosstalk_dem_mode == MeasurementCrosstalkDemMode::Omitted {
            return Ok(());
        }

        let has_local_payloads = self
            .influence_map
            .locations
            .iter()
            .any(|loc| !loc.before && loc.gate_type == GateType::MeasCrosstalkLocalPayload);
        let has_global_payloads = self
            .influence_map
            .locations
            .iter()
            .any(|loc| !loc.before && loc.gate_type == GateType::MeasCrosstalkGlobalPayload);

        if !self.noise.p_meas_crosstalk_model.is_valid() {
            return Err(DemBuilderError::ConfigurationError(
                "measurement crosstalk transition probabilities must be finite, non-negative, and have each hidden-outcome row sum <= 1"
                    .to_string(),
            ));
        }

        if self.noise.p_meas_crosstalk_global > 0.0 && !has_global_payloads {
            return Err(DemBuilderError::ConfigurationError(
                "exact deterministic measurement crosstalk DEM replay requested a positive global rate, but the influence map contains no MeasCrosstalkGlobalPayload locations"
                    .to_string(),
            ));
        }

        if self.noise.p_meas_crosstalk_local > 0.0 && !has_local_payloads {
            return Err(DemBuilderError::ConfigurationError(
                "exact deterministic measurement crosstalk DEM replay requested a positive local rate, but the influence map contains no MeasCrosstalkLocalPayload locations"
                    .to_string(),
            ));
        }

        if self.noise.p_meas_crosstalk_local <= 0.0 && self.noise.p_meas_crosstalk_global <= 0.0 {
            return Ok(());
        }

        if self.noise.p_meas_crosstalk_model.has_leakage()
            && !matches!(
                self.noise.measurement_crosstalk_dem_mode,
                MeasurementCrosstalkDemMode::ExactDeterministicLeakageAsDepolarizing
                    | MeasurementCrosstalkDemMode::AveragedHiddenLeakageAsDepolarizing
            )
        {
            return Err(DemBuilderError::ConfigurationError(
                "exact deterministic measurement crosstalk DEM replay does not yet support leakage transitions"
                    .to_string(),
            ));
        }

        let needs_circuit_context =
            self.noise.measurement_crosstalk_dem_mode != MeasurementCrosstalkDemMode::Omitted;
        let Some(context) = self.exact_branch_context else {
            if needs_circuit_context {
                return Err(DemBuilderError::ConfigurationError(
                    "measurement crosstalk DEM replay requires a circuit-aware builder context"
                        .to_string(),
                ));
            }
            return Ok(());
        };

        let requires_deterministic_hidden_measurements = matches!(
            self.noise.measurement_crosstalk_dem_mode,
            MeasurementCrosstalkDemMode::ExactDeterministic
                | MeasurementCrosstalkDemMode::ExactDeterministicLeakageAsDepolarizing
        );
        if !requires_deterministic_hidden_measurements {
            return Ok(());
        }

        for (loc_idx, loc) in self.influence_map.locations.iter().enumerate() {
            if loc.before
                || !matches!(
                    loc.gate_type,
                    GateType::MeasCrosstalkLocalPayload | GateType::MeasCrosstalkGlobalPayload
                )
            {
                continue;
            }
            let result = Self::hidden_mz_result_before_crosstalk_payload(context, loc)?;
            if !result.is_deterministic || !result.outcome.is_empty() {
                return Err(DemBuilderError::ConfigurationError(format!(
                    "exact deterministic measurement crosstalk DEM replay requires a state-independent hidden MZ result at location {loc_idx} (node {}, qubit {:?}); got deterministic={}, dependencies={:?}",
                    loc.node,
                    loc.qubits.first(),
                    result.is_deterministic,
                    result.outcome
                )));
            }
        }

        Ok(())
    }

    fn validate_idle_noise(&self) -> Result<(), DemBuilderError> {
        for loc in &self.influence_map.locations {
            if loc.gate_type == GateType::Idle && !loc.before {
                let _ = self.idle_probabilities_for_loc(loc)?;
            }
        }
        // Per-gate configuration owns idle resolution, just as it does in
        // idle_probabilities_for_loc. Do not inspect overridden scalar noise.
        let idle_noise_request = self.per_gate.as_ref().map_or_else(
            || self.noise.idle_noise_request(),
            PerGateTypeNoise::idle_noise_request,
        );
        validate_idle_noise_targets(self.influence_map, idle_noise_request)
    }

    fn hidden_mz_result_before_crosstalk_payload(
        context: ExactBranchReplayContext<'_>,
        loc: &DagSpacetimeLocation,
    ) -> Result<SymbolicMeasurementResult, DemBuilderError> {
        let qubit = loc.qubits.first().copied().ok_or_else(|| {
            DemBuilderError::ConfigurationError(format!(
                "measurement crosstalk payload at node {} has no victim qubit",
                loc.node
            ))
        })?;
        let qubit_index = qubit.index();
        let topo_order = context.circuit.topological_order();
        let max_qubit = topo_order
            .iter()
            .filter_map(|&node| context.circuit.gate(node))
            .flat_map(|gate| gate.qubits.iter())
            .map(pecos_core::QubitId::index)
            .max()
            .unwrap_or(qubit_index);
        let mut sim = SymbolicSparseStab::new(max_qubit.max(qubit_index) + 1);

        for node in topo_order {
            if node == loc.node {
                return sim.mz(&[qubit_index]).into_iter().next().ok_or_else(|| {
                    DemBuilderError::ConfigurationError(format!(
                        "failed to synthesize hidden MZ for measurement crosstalk payload at node {}",
                        loc.node
                    ))
                });
            }

            if let Some(gate) = context.circuit.gate(node) {
                Self::apply_symbolic_gate_for_crosstalk_hidden_mz(&mut sim, node, gate)?;
            }
        }

        Err(DemBuilderError::ConfigurationError(format!(
            "measurement crosstalk payload node {} was not found in the replay circuit",
            loc.node
        )))
    }

    fn exact_measurement_crosstalk_pauli_effect(
        &self,
        context: ExactBranchReplayContext<'_>,
        loc: &DagSpacetimeLocation,
        pauli: Pauli,
    ) -> Result<FaultMechanism, DemBuilderError> {
        let mut triggered_dets: SmallVec<[u32; 4]> = SmallVec::new();
        let mut triggered_obs: SmallVec<[u32; 2]> = SmallVec::new();

        for detector in &self.detectors {
            let indices =
                self.measurement_indices_from_refs(&detector.records, &detector.meas_ids)?;
            if self.measurement_parity_anticommutes_after_crosstalk_payload(
                context, loc, pauli, &indices,
            )? {
                xor_toggle_4(&mut triggered_dets, detector.id);
            }
        }

        for observable in &self.observables {
            let indices =
                self.measurement_indices_from_refs(&observable.records, &observable.meas_ids)?;
            if self.measurement_parity_anticommutes_after_crosstalk_payload(
                context, loc, pauli, &indices,
            )? {
                xor_toggle_2(&mut triggered_obs, observable.id);
            }
        }

        triggered_dets.sort_unstable();
        triggered_obs.sort_unstable();
        Ok(FaultMechanism::from_sorted_with_tracked_paulis(
            triggered_dets,
            triggered_obs,
            SmallVec::new(),
        ))
    }

    fn measurement_parity_anticommutes_after_crosstalk_payload(
        &self,
        context: ExactBranchReplayContext<'_>,
        loc: &DagSpacetimeLocation,
        pauli: Pauli,
        measurement_indices: &[usize],
    ) -> Result<bool, DemBuilderError> {
        let victim = loc.qubits.first().copied().ok_or_else(|| {
            DemBuilderError::ConfigurationError(format!(
                "measurement crosstalk payload at node {} has no victim qubit",
                loc.node
            ))
        })?;
        let victim_index = victim.index();
        let mut prop = PauliProp::new();
        for &measurement_idx in measurement_indices {
            let &(_, qubit, basis) = self
                .influence_map
                .measurements
                .get(measurement_idx)
                .ok_or_else(|| {
                    DemBuilderError::ConfigurationError(format!(
                        "measurement crosstalk exact replay has no measurement {measurement_idx}"
                    ))
                })?;
            match basis {
                0 => prop.track_z(&[qubit]),
                1 => prop.track_x(&[qubit]),
                other => {
                    return Err(DemBuilderError::ConfigurationError(format!(
                        "measurement crosstalk exact replay does not support measurement basis {other}"
                    )));
                }
            }
        }

        let topo_order = context.circuit.topological_order();
        let payload_pos = topo_order
            .iter()
            .position(|&node| node == loc.node)
            .ok_or_else(|| {
                DemBuilderError::ConfigurationError(format!(
                    "measurement crosstalk payload node {} was not found in the replay circuit",
                    loc.node
                ))
            })?;
        for &node in topo_order[payload_pos + 1..].iter().rev() {
            if let Some(gate) = context.circuit.gate(node) {
                super::super::propagator::apply_gate_at(
                    &mut prop,
                    gate,
                    Direction::Backward,
                    super::super::propagator::UnsupportedGateLocation::DagNode { node },
                )
                .map_err(DemBuilderError::UnsupportedGate)?;
            }
        }

        Ok(Self::pauli_anticommutes_with_prop_on_qubit(
            &prop,
            victim_index,
            pauli,
        ))
    }

    fn pauli_anticommutes_with_prop_on_qubit(prop: &PauliProp, qubit: usize, pauli: Pauli) -> bool {
        let has_x = prop.contains_x(qubit);
        let has_z = prop.contains_z(qubit);
        match pauli {
            Pauli::I => false,
            Pauli::X => has_z,
            Pauli::Z => has_x,
            Pauli::Y => has_x ^ has_z,
        }
    }

    fn apply_symbolic_gate_for_crosstalk_hidden_mz(
        sim: &mut SymbolicSparseStab,
        node: usize,
        gate: &pecos_core::Gate,
    ) -> Result<(), DemBuilderError> {
        use crate::fault_tolerance::symbolic_replay::{
            ArityError, Dispatch, apply_lowered_clifford, apply_unitary_clifford,
        };

        let gate_type = gate.gate_type;
        let targets: Vec<usize> = gate.qubits.iter().map(pecos_core::QubitId::index).collect();
        let qubits = targets.as_slice();
        let arity_error = |err: ArityError| match err {
            ArityError::TooFew { required, actual } => {
                DemBuilderError::ConfigurationError(format!(
                    "measurement crosstalk replay expected gate {gate_type:?} at node {node} to have at least {required} qubit(s), got {actual}"
                ))
            }
            ArityError::OddPairing { actual } => DemBuilderError::ConfigurationError(format!(
                "measurement crosstalk replay expected gate {gate_type:?} at node {node} to have an even number of qubits, got {actual}"
            )),
        };

        if let Some(lowering) = pecos_core::try_lower_rotation_to_clifford(gate) {
            return apply_lowered_clifford(sim, lowering, qubits).map_err(arity_error);
        }
        if apply_unitary_clifford(sim, gate_type, qubits).map_err(arity_error)? == Dispatch::Applied
        {
            return Ok(());
        }

        let require = |n: usize| -> Result<(), DemBuilderError> {
            if qubits.len() < n {
                return Err(arity_error(ArityError::TooFew {
                    required: n,
                    actual: qubits.len(),
                }));
            }
            Ok(())
        };

        match gate_type {
            GateType::MX => {
                require(1)?;
                sim.h(qubits);
                sim.mz(qubits);
                sim.h(qubits);
            }
            gate if gate.is_recordless_z_measurement() => {
                require(1)?;
                sim.mz_unrecorded(qubits);
            }
            GateType::MZ | GateType::MeasureFree => {
                require(1)?;
                sim.mz(qubits);
            }
            GateType::MPZ => {
                require(1)?;
                sim.mz(qubits);
                for &qubit in qubits {
                    sim.pz(qubit);
                }
            }
            gate_type if is_supported_prep_gate(gate_type) => {
                require(1)?;
                for &qubit in qubits {
                    sim.pz(qubit);
                    if gate_type == GateType::PX {
                        sim.h(&[qubit]);
                    }
                }
            }
            gate_type if is_supported_noop_or_metadata_gate(gate_type) => {}
            _ => {
                let error = crate::fault_tolerance::propagator::UnsupportedGateError {
                    gate_type,
                    angles: gate.angles.to_vec(),
                    location:
                        crate::fault_tolerance::propagator::UnsupportedGateLocation::DagNode {
                            node,
                        },
                    qubits: targets,
                };
                return Err(DemBuilderError::ConfigurationError(format!(
                    "measurement crosstalk exact deterministic replay: {error} before payload node {node}"
                )));
            }
        }

        Ok(())
    }

    #[cfg(test)]
    fn exact_omitted_branch_base_effect(
        &self,
        context: ExactBranchReplayContext<'_>,
        request: ExactBranchReplayRequest,
    ) -> Result<FaultMechanism, DemBuilderError> {
        let branch = circuit_with_omitted_two_qubit_gate(context.circuit, request.gate_node)?;
        self.exact_omitted_branch_base_effect_for_branch(context, request, &branch)
    }

    fn exact_omitted_branch_base_effect_for_branch(
        &self,
        context: ExactBranchReplayContext<'_>,
        request: ExactBranchReplayRequest,
        branch: &pecos_quantum::DagCircuit,
    ) -> Result<FaultMechanism, DemBuilderError> {
        use crate::fault_tolerance::influence_builder::InfluenceBuilder;

        let ideal_history = self.exact_ideal_measurement_history(context)?;
        let branch_info = InfluenceBuilder::new(branch)
            .map_err(DemBuilderError::UnsupportedGate)?
            .run_symbolic_simulation()
            .map_err(|err| DemBuilderError::ConfigurationError(err.to_string()))?;
        let mut triggered_dets: SmallVec<[u32; 4]> = SmallVec::new();
        let mut triggered_obs: SmallVec<[u32; 2]> = SmallVec::new();

        for detector in &self.detectors {
            let indices =
                self.measurement_indices_from_refs(&detector.records, &detector.meas_ids)?;
            if omitted_branch_flips_measurement_parity_from_histories(
                request,
                &ideal_history.history,
                &branch_info.history,
                &ideal_history.influence_to_history,
                &indices,
            )? {
                xor_toggle_4(&mut triggered_dets, detector.id);
            }
        }

        for observable in &self.observables {
            let indices =
                self.measurement_indices_from_refs(&observable.records, &observable.meas_ids)?;
            if omitted_branch_flips_measurement_parity_from_histories(
                request,
                &ideal_history.history,
                &branch_info.history,
                &ideal_history.influence_to_history,
                &indices,
            )? {
                xor_toggle_2(&mut triggered_obs, observable.id);
            }
        }

        triggered_dets.sort_unstable();
        triggered_obs.sort_unstable();
        Ok(FaultMechanism::from_sorted_with_tracked_paulis(
            triggered_dets,
            triggered_obs,
            SmallVec::new(),
        ))
    }

    fn exact_ideal_measurement_history(
        &self,
        context: ExactBranchReplayContext<'_>,
    ) -> Result<Rc<ExactIdealReplay>, DemBuilderError> {
        use crate::fault_tolerance::influence_builder::InfluenceBuilder;

        if let Some(cached) = self.exact_ideal_history_cache.borrow().as_ref().cloned() {
            return Ok(cached);
        }

        let info = InfluenceBuilder::new(context.circuit)
            .map_err(DemBuilderError::UnsupportedGate)?
            .run_symbolic_simulation()
            .map_err(|err| DemBuilderError::ConfigurationError(err.to_string()))?;
        let influence_to_history = self.influence_map.measurements
            .iter()
            .enumerate()
            .map(|(index, &(node, _, _))| {
                info.node_to_meas_idx.get(node).copied().flatten().ok_or_else(|| {
                    DemBuilderError::ConfigurationError(format!(
                        "exact_branch_replay influence measurement {index} at node {node} has no history entry"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // circuit_with_omitted_two_qubit_gate uses update_gate in place, preserving
        // node ids and edges. Every branch therefore shares this ideal node mapping.
        // Outcome dependency sets remain history indices and are never translated.
        let history = Rc::new(ExactIdealReplay {
            history: info.history,
            influence_to_history,
        });
        *self.exact_ideal_history_cache.borrow_mut() = Some(history.clone());
        Ok(history)
    }

    fn exact_branch_analysis(
        &self,
        context: ExactBranchReplayContext<'_>,
        request: ExactBranchReplayRequest,
    ) -> Result<ExactBranchReplayAnalysis, DemBuilderError> {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;

        if let Some(cached) = self
            .exact_branch_cache
            .borrow()
            .get(&request.gate_node)
            .cloned()
        {
            return Ok(cached);
        }

        let branch = circuit_with_omitted_two_qubit_gate(context.circuit, request.gate_node)?;
        let base_effect =
            self.exact_omitted_branch_base_effect_for_branch(context, request, &branch)?;
        let branch_map = DagFaultAnalyzer::new(&branch).build_influence_map_diagnostic();
        let branch_locs = identity_location_pair_for_request(
            request,
            &self.influence_map.locations,
            &branch_map.locations,
        )?;
        let (meas_to_detectors, meas_to_observables) = self.build_measurement_mappings();
        let branch_effects = Self::two_qubit_effect_table_for_map(
            &branch_map,
            branch_locs[0],
            branch_locs[1],
            &meas_to_detectors,
            &meas_to_observables,
        );
        let analysis = ExactBranchReplayAnalysis {
            base_effect,
            branch_effects,
        };
        self.exact_branch_cache
            .borrow_mut()
            .insert(request.gate_node, analysis.clone());
        Ok(analysis)
    }

    fn exact_replacement_branch_effect(
        &self,
        context: ExactBranchReplayContext<'_>,
        request: ExactBranchReplayRequest,
        replacement_pauli_label: &str,
    ) -> Result<FaultMechanism, DemBuilderError> {
        let (p1, p2) = two_qubit_label_to_pauli_indices(replacement_pauli_label).ok_or_else(|| {
            DemBuilderError::ConfigurationError(format!(
                "exact_branch_replay replacement Pauli label {replacement_pauli_label:?} is not a two-qubit Pauli label"
            ))
        })?;
        let analysis = self.exact_branch_analysis(context, request)?;
        if p1 == 0 && p2 == 0 {
            return Ok(analysis.base_effect);
        }

        Ok(analysis
            .base_effect
            .xor(&analysis.branch_effects[p1 as usize][p2 as usize]))
    }

    fn num_influence_dem_outputs(&self) -> usize {
        self.influence_map
            .influences
            .max_dem_output_index()
            .map_or(0, |idx| idx + 1)
    }

    /// Processes fault locations with source tracking.
    ///
    /// This version uses `add_direct_contribution` and `add_y_decomposed_contribution`
    /// to track error sources through the pipeline.
    fn process_fault_locations_source_tracked(
        &self,
        dem: &mut DetectorErrorModel,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) -> Result<(), DemBuilderError> {
        let locations = &self.influence_map.locations;
        let record_flips = if self.has_active_record_noise() {
            self.build_record_flip_mappings()?
        } else {
            RecordFlipMappings::default()
        };

        for (loc_idx, loc) in locations.iter().enumerate() {
            // Fitting and replay are independent of output accumulation.
            let mut discarded = DetectorErrorModel::new();
            let dem = if loc.noiseless {
                &mut discarded
            } else {
                &mut *dem
            };
            match loc.gate_type {
                gate_type
                    if is_supported_prep_gate(gate_type)
                        && !loc.before
                        && self.init_rate_for_loc(loc) > 0.0 =>
                {
                    self.process_prep_fault_source_tracked(
                        loc_idx,
                        dem,
                        meas_to_detectors,
                        meas_to_observables,
                    );
                }
                // MPZ takes its measurement-half fault here; the prepare-half
                // needs an after-location the location model does not yet give
                // measurements (tracked on the MP* issue).
                gate_type
                    if gate_type.consumes_measurement_record()
                        && loc.before
                        && self.measurement_rate_for_loc(loc) > 0.0 =>
                {
                    self.process_meas_fault_source_tracked(
                        loc_idx,
                        dem,
                        meas_to_detectors,
                        meas_to_observables,
                        &record_flips,
                    );
                }
                GateType::MeasCrosstalkLocalPayload
                    if !loc.before
                        && matches!(
                            self.noise.measurement_crosstalk_dem_mode,
                            MeasurementCrosstalkDemMode::ExactDeterministic
                                | MeasurementCrosstalkDemMode::ExactDeterministicLeakageAsDepolarizing
                                | MeasurementCrosstalkDemMode::AveragedHiddenLeakageAsDepolarizing
                        )
                        && self.noise.p_meas_crosstalk_local > 0.0 =>
                {
                    self.process_measurement_crosstalk_source_tracked(
                        loc_idx,
                        self.noise.p_meas_crosstalk_local,
                        dem,
                        meas_to_detectors,
                        meas_to_observables,
                    )?;
                }
                GateType::MeasCrosstalkGlobalPayload
                    if !loc.before
                        && matches!(
                            self.noise.measurement_crosstalk_dem_mode,
                            MeasurementCrosstalkDemMode::ExactDeterministic
                                | MeasurementCrosstalkDemMode::ExactDeterministicLeakageAsDepolarizing
                                | MeasurementCrosstalkDemMode::AveragedHiddenLeakageAsDepolarizing
                        )
                        && self.noise.p_meas_crosstalk_global > 0.0 =>
                {
                    self.process_measurement_crosstalk_source_tracked(
                        loc_idx,
                        self.noise.p_meas_crosstalk_global,
                        dem,
                        meas_to_detectors,
                        meas_to_observables,
                    )?;
                }
                gate_type if is_two_qubit_noise_gate(gate_type) && !loc.before => {}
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
                    if !loc.before =>
                {
                    let rates = self.rates_1q_for_loc(loc);
                    if rates.iter().any(|r| *r != 0.0) {
                        self.process_single_qubit_fault_source_tracked(
                            loc_idx,
                            rates,
                            dem,
                            meas_to_detectors,
                            meas_to_observables,
                        )?;
                    }
                }
                GateType::Idle if !loc.before => {
                    let families = self.idle_probabilities_for_loc(loc)?;
                    if !families.exclusive.is_empty() || !families.independent.is_empty() {
                        self.process_idle_fault_source_tracked(
                            loc_idx,
                            families,
                            dem,
                            meas_to_detectors,
                            meas_to_observables,
                        )?;
                    }
                }
                _ => {}
            }
        }

        // Process two-qubit gates.
        for [loc1_idx, loc2_idx] in two_qubit_after_location_pairs(locations) {
            let loc1 = &locations[loc1_idx];
            let loc2 = &locations[loc2_idx];
            debug_assert_eq!(loc1.node, loc2.node);
            debug_assert_eq!(loc1.noiseless, loc2.noiseless);
            let mut discarded = DetectorErrorModel::new();
            let dem = if loc1.noiseless {
                &mut discarded
            } else {
                &mut *dem
            };
            let rates = self.rates_2q_for_locs(loc1, loc2);
            if rates.iter().any(|r| *r != 0.0) {
                self.process_two_qubit_fault_source_tracked(
                    loc1_idx,
                    loc2_idx,
                    rates,
                    dem,
                    meas_to_detectors,
                    meas_to_observables,
                )?;
            }
            if self.noise.p2_replacement_approximation
                == ReplacementBranchApproximation::BranchImpact
            {
                self.process_two_qubit_replacement_branch_impacts_source_tracked(
                    loc1_idx,
                    loc2_idx,
                    dem,
                    meas_to_detectors,
                    meas_to_observables,
                );
            }
            if self.noise.p2_replacement_approximation
                == ReplacementBranchApproximation::ExactBranchReplay
            {
                self.process_two_qubit_exact_replacement_branches_source_tracked(
                    loc1_idx, loc2_idx, dem,
                );
            }
        }
        Ok(())
    }

    /// Processes a prep fault with source tracking.
    fn process_prep_fault_source_tracked(
        &self,
        loc_idx: usize,
        dem: &mut DetectorErrorModel,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) {
        let loc = &self.influence_map.locations[loc_idx];
        let p = self.init_rate_for_loc(loc);
        // A preparation fault anticommutes with the prepared basis.
        let pauli = if loc.gate_type == GateType::PX {
            Pauli::Z
        } else {
            Pauli::X
        };
        let mechanism =
            self.compute_mechanism(loc_idx, pauli, meas_to_detectors, meas_to_observables);
        if !mechanism.is_empty() {
            dem.add_direct_contribution_with_source(
                mechanism,
                p,
                SourceMetadata::new(&[loc_idx], &[pauli], &[loc.gate_type], &[loc.before]),
            );
        }
    }

    /// Processes two-qubit replacement branches as explicit branch impacts.
    fn process_two_qubit_replacement_branch_impacts_source_tracked(
        &self,
        loc1: usize,
        loc2: usize,
        dem: &mut DetectorErrorModel,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) {
        let Some(weights) = &self.noise.p2_weights else {
            return;
        };
        let loc1_meta = &self.influence_map.locations[loc1];
        let branch_impacts = weights.replacement_branch_impacts(loc1_meta.clifford);
        if branch_impacts.is_empty() {
            return;
        }

        let effects =
            self.two_qubit_effect_table(loc1, loc2, meas_to_detectors, meas_to_observables);
        let loc2_meta = &self.influence_map.locations[loc2];

        for impact in branch_impacts {
            let Some((p1, p2)) = two_qubit_label_to_pauli_indices(&impact.pauli_label) else {
                continue;
            };
            let prob = self.noise.p2 * impact.relative_probability;
            Self::add_two_qubit_pauli_contribution(
                loc1,
                loc2,
                p1,
                p2,
                prob,
                &effects,
                loc1_meta,
                loc2_meta,
                dem,
                DirectSourceFamily::TwoLocationReplacementBranchImpact,
            );
        }
    }

    /// Processes two-qubit replacement branches by replaying the exact
    /// omitted-gate branch against detector/observable metadata.
    fn process_two_qubit_exact_replacement_branches_source_tracked(
        &self,
        loc1: usize,
        loc2: usize,
        dem: &mut DetectorErrorModel,
    ) {
        let Some(weights) = &self.noise.p2_weights else {
            return;
        };
        if !weights.has_replacement_entries() {
            return;
        }

        let context = self
            .exact_branch_context
            .expect("exact_branch_replay was validated with circuit context");
        let loc1_meta = &self.influence_map.locations[loc1];
        let loc2_meta = &self.influence_map.locations[loc2];
        let request = ExactBranchReplayRequest {
            gate_node: loc1_meta.node,
            gate_type: loc1_meta.gate_type,
            loc_indices: [loc1, loc2],
        };

        for (replacement_pauli, relative_probability) in weights.replacement_entries() {
            if *relative_probability <= 0.0 {
                continue;
            }
            let label = two_qubit_label_for_replay(replacement_pauli)
                .expect("exact_branch_replay replacement Pauli was validated");
            let (p1, p2) = two_qubit_label_to_pauli_indices(&label)
                .expect("exact_branch_replay label must be a two-qubit Pauli");
            let analysis = self
                .exact_branch_analysis(context, request)
                .expect("exact_branch_replay effect was validated");
            let base_effect = analysis.base_effect.clone();
            let branch_pauli_effect = analysis.branch_effects[p1 as usize][p2 as usize].clone();
            let effect = base_effect.xor(&branch_pauli_effect);
            if effect.is_empty() {
                continue;
            }

            let source_locations = [loc1, loc2];
            let source_paulis = [Pauli::from_u8(p1), Pauli::from_u8(p2)];
            let source_gate_types = [loc1_meta.gate_type, loc2_meta.gate_type];
            let source_before_flags = [loc1_meta.before, loc2_meta.before];
            dem.add_direct_contribution_with_source_components(
                effect,
                self.noise.p2 * *relative_probability,
                SourceMetadata::new(
                    &source_locations,
                    &source_paulis,
                    &source_gate_types,
                    &source_before_flags,
                )
                .with_direct_source_family(DirectSourceFamily::TwoLocationExactReplacementBranch)
                .with_replacement_branch(),
                &DirectSourceComponents::new(&base_effect, &branch_pauli_effect),
            );
        }
    }

    /// Processes a measurement fault with source tracking.
    fn process_meas_fault_source_tracked(
        &self,
        loc_idx: usize,
        dem: &mut DetectorErrorModel,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
        record_flips: &RecordFlipMappings,
    ) {
        let loc = &self.influence_map.locations[loc_idx];
        let p = self.measurement_rate_for_loc(loc);
        if self.noise.measurement_noise_kind == MeasurementNoiseKind::RecordFlip {
            let qubit = loc
                .qubits
                .first()
                .expect("record-flip mappings validated every dispatched measurement qubit")
                .index();
            let record = record_flips
                .records
                .get(&(loc.node, qubit))
                .expect("record-flip mappings validated every dispatched measurement record");
            let mut detectors = SmallVec::new();
            let mut observables = SmallVec::new();
            if let Some(ids) = record_flips.detectors.get(record) {
                for &id in ids {
                    xor_toggle_4(&mut detectors, id);
                }
            }
            if let Some(ids) = record_flips.observables.get(record) {
                for &id in ids {
                    xor_toggle_2(&mut observables, id);
                }
            }
            detectors.sort_unstable();
            observables.sort_unstable();
            let mechanism = FaultMechanism::from_sorted_with_tracked_paulis(
                detectors,
                observables,
                SmallVec::new(),
            );
            if !mechanism.is_empty() {
                dem.add_direct_contribution_with_source(
                    mechanism,
                    p,
                    SourceMetadata::new(&[loc_idx], &[], &[loc.gate_type], &[loc.before])
                        .with_direct_source_family(DirectSourceFamily::MeasurementRecordFlip),
                );
            }
            return;
        }
        // A measurement fault anticommutes with the measured basis.
        let pauli = if loc.gate_type == GateType::MX {
            Pauli::Z
        } else {
            Pauli::X
        };
        let mechanism =
            self.compute_mechanism(loc_idx, pauli, meas_to_detectors, meas_to_observables);
        if !mechanism.is_empty() {
            dem.add_direct_contribution_with_source(
                mechanism,
                p,
                SourceMetadata::new(&[loc_idx], &[pauli], &[loc.gate_type], &[loc.before]),
            );
        }
    }

    /// Processes local measurement-crosstalk payloads when hidden outcomes are
    /// deterministic and state-independent.
    fn process_measurement_crosstalk_source_tracked(
        &self,
        loc_idx: usize,
        payload_rate: f64,
        dem: &mut DetectorErrorModel,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) -> Result<(), DemBuilderError> {
        let (bit_flip_probability, leak_probability) =
            match self.noise.measurement_crosstalk_dem_mode {
                MeasurementCrosstalkDemMode::AveragedHiddenLeakageAsDepolarizing => (
                    0.5 * (self.noise.p_meas_crosstalk_model.p_0_to_1
                        + self.noise.p_meas_crosstalk_model.p_1_to_0),
                    0.5 * (self.noise.p_meas_crosstalk_model.p_0_to_leak
                        + self.noise.p_meas_crosstalk_model.p_1_to_leak),
                ),
                MeasurementCrosstalkDemMode::ExactDeterministic
                | MeasurementCrosstalkDemMode::ExactDeterministicLeakageAsDepolarizing => {
                    let context = self.exact_branch_context.expect(
                        "measurement crosstalk exact deterministic mode was validated with context",
                    );
                    let loc = &self.influence_map.locations[loc_idx];
                    let hidden = Self::hidden_mz_result_before_crosstalk_payload(context, loc)?;
                    if hidden.flip {
                        (
                            self.noise.p_meas_crosstalk_model.p_1_to_0,
                            self.noise.p_meas_crosstalk_model.p_1_to_leak,
                        )
                    } else {
                        (
                            self.noise.p_meas_crosstalk_model.p_0_to_1,
                            self.noise.p_meas_crosstalk_model.p_0_to_leak,
                        )
                    }
                }
                MeasurementCrosstalkDemMode::Omitted => {
                    return Ok(());
                }
            };
        if matches!(
            self.noise.measurement_crosstalk_dem_mode,
            MeasurementCrosstalkDemMode::ExactDeterministicLeakageAsDepolarizing
                | MeasurementCrosstalkDemMode::AveragedHiddenLeakageAsDepolarizing
        ) {
            let leak_pauli_probability = leak_probability / 4.0;
            self.process_measurement_crosstalk_pauli_rates_source_tracked(
                loc_idx,
                [
                    payload_rate * (bit_flip_probability + leak_pauli_probability),
                    payload_rate * leak_pauli_probability,
                    payload_rate * leak_pauli_probability,
                ],
                dem,
                meas_to_detectors,
                meas_to_observables,
            )?;
        } else {
            self.process_measurement_crosstalk_pauli_rates_source_tracked(
                loc_idx,
                [payload_rate * bit_flip_probability, 0.0, 0.0],
                dem,
                meas_to_detectors,
                meas_to_observables,
            )?;
        }
        Ok(())
    }

    /// Processes local measurement-crosstalk payloads as single-location Pauli
    /// source channels while preserving crosstalk source metadata.
    fn process_measurement_crosstalk_pauli_rates_source_tracked(
        &self,
        loc_idx: usize,
        rates: [f64; 3],
        dem: &mut DetectorErrorModel,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) -> Result<(), DemBuilderError> {
        let loc = &self.influence_map.locations[loc_idx];
        let [rate_x, rate_y, rate_z] = rates;
        let effect = |pauli| -> Result<FaultMechanism, DemBuilderError> {
            if loc.gate_type == GateType::MeasCrosstalkGlobalPayload {
                let context = self.exact_branch_context.expect(
                    "measurement crosstalk exact deterministic mode was validated with context",
                );
                self.exact_measurement_crosstalk_pauli_effect(context, loc, pauli)
            } else {
                Ok(self.compute_mechanism(loc_idx, pauli, meas_to_detectors, meas_to_observables))
            }
        };
        let x_effect = effect(Pauli::X)?;
        let z_effect = effect(Pauli::Z)?;

        if rate_x > 0.0 && !x_effect.is_empty() {
            dem.add_direct_contribution_with_source(
                x_effect.clone(),
                rate_x,
                SourceMetadata::new(&[loc_idx], &[Pauli::X], &[loc.gate_type], &[loc.before])
                    .with_direct_source_family(DirectSourceFamily::MeasurementCrosstalk),
            );
        }
        if rate_z > 0.0 && !z_effect.is_empty() {
            dem.add_direct_contribution_with_source(
                z_effect.clone(),
                rate_z,
                SourceMetadata::new(&[loc_idx], &[Pauli::Z], &[loc.gate_type], &[loc.before])
                    .with_direct_source_family(DirectSourceFamily::MeasurementCrosstalk),
            );
        }

        let y_effect = x_effect.xor(&z_effect);
        if rate_y > 0.0 && !y_effect.is_empty() {
            if !x_effect.is_empty() && !z_effect.is_empty() {
                dem.add_y_decomposed_contribution_with_source(
                    &x_effect,
                    &z_effect,
                    rate_y,
                    SourceMetadata::new(&[loc_idx], &[Pauli::Y], &[loc.gate_type], &[loc.before])
                        .with_direct_source_family(DirectSourceFamily::MeasurementCrosstalk),
                );
            } else {
                dem.add_direct_contribution_with_source(
                    y_effect,
                    rate_y,
                    SourceMetadata::new(&[loc_idx], &[Pauli::Y], &[loc.gate_type], &[loc.before])
                        .with_direct_source_family(DirectSourceFamily::MeasurementCrosstalk),
                );
            }
        }
        Ok(())
    }

    /// Converts one categorical idle Pauli channel after propagation has
    /// produced its concrete detector/observable flip signatures.
    fn process_idle_fault_source_tracked(
        &self,
        loc_idx: usize,
        families: IdleChannelFamilies,
        dem: &mut DetectorErrorModel,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) -> Result<(), DemBuilderError> {
        let x_effect =
            self.compute_mechanism(loc_idx, Pauli::X, meas_to_detectors, meas_to_observables);
        let y_effect =
            self.compute_mechanism(loc_idx, Pauli::Y, meas_to_detectors, meas_to_observables);
        let z_effect =
            self.compute_mechanism(loc_idx, Pauli::Z, meas_to_detectors, meas_to_observables);
        debug_assert_eq!(y_effect, x_effect.xor(&z_effect));

        let loc = &self.influence_map.locations[loc_idx];
        for (family_index, probabilities) in families.exclusive.into_iter().enumerate() {
            let channel_weight = probabilities.total();
            let mut exclusive = BTreeMap::new();
            for (effect, probability) in [
                (x_effect.clone(), probabilities.px),
                (y_effect.clone(), probabilities.py),
                (z_effect.clone(), probabilities.pz),
            ] {
                if effect.is_empty() || probability == 0.0 {
                    continue;
                }
                *exclusive.entry(effect).or_insert(0.0) += probability;
            }

            let context = format!("location {loc_idx} exclusive family {family_index}");
            let fit = fit_exclusive_signatures(exclusive, FaultMechanism::xor, &context)
                .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
            for (effect, probability) in fit.mechanisms {
                Self::add_single_location_signature_contribution(
                    loc_idx,
                    loc,
                    effect,
                    probability,
                    dem,
                );
            }
            if let Some((effect, magnitude)) = fit.residual {
                dem.add_idle_noise_residual(NoiseChannelResidual {
                    location_index: u32::try_from(loc_idx)
                        .expect("fault-location index must fit in residual metadata"),
                    channel_kind: NoiseChannelKind::Idle,
                    effect,
                    magnitude,
                    channel_weight,
                });
            }
        }
        for probabilities in families.independent {
            for (effect, probability) in [
                (x_effect.clone(), probabilities.px),
                (y_effect.clone(), probabilities.py),
                (z_effect.clone(), probabilities.pz),
            ] {
                Self::add_single_location_signature_contribution(
                    loc_idx,
                    loc,
                    effect,
                    probability,
                    dem,
                );
            }
        }
        Ok(())
    }

    fn add_single_location_signature_contribution(
        loc_idx: usize,
        loc: &DagSpacetimeLocation,
        effect: FaultMechanism,
        probability: f64,
        dem: &mut DetectorErrorModel,
    ) {
        if effect.is_empty() || probability == 0.0 {
            return;
        }
        dem.add_direct_contribution_with_source(
            effect,
            probability,
            SourceMetadata::new(&[loc_idx], &[], &[loc.gate_type], &[loc.before])
                .with_direct_source_family(DirectSourceFamily::ExclusiveSignature),
        );
    }

    /// Converts a categorical single-qubit gate channel at the propagated-signature layer.
    fn process_single_qubit_fault_source_tracked(
        &self,
        loc_idx: usize,
        rates: [f64; 3],
        dem: &mut DetectorErrorModel,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) -> Result<(), DemBuilderError> {
        let loc = &self.influence_map.locations[loc_idx];
        let context = format!("one-qubit {} gate at location {loc_idx}", loc.gate_type);
        validate_exclusive_probabilities(&rates, &context)
            .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
        let channel_weight = rates.iter().sum();
        let x_effect =
            self.compute_mechanism(loc_idx, Pauli::X, meas_to_detectors, meas_to_observables);
        let y_effect =
            self.compute_mechanism(loc_idx, Pauli::Y, meas_to_detectors, meas_to_observables);
        let z_effect =
            self.compute_mechanism(loc_idx, Pauli::Z, meas_to_detectors, meas_to_observables);
        debug_assert_eq!(y_effect, x_effect.xor(&z_effect));

        let mut exclusive = BTreeMap::new();
        for (effect, probability) in [x_effect, y_effect, z_effect].into_iter().zip(rates) {
            if effect.is_empty() || probability == 0.0 {
                continue;
            }
            *exclusive.entry(effect).or_insert(0.0) += probability;
        }
        let fit = fit_exclusive_signatures(exclusive, FaultMechanism::xor, &context)
            .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
        for (effect, probability) in fit.mechanisms {
            Self::add_single_location_signature_contribution(
                loc_idx,
                loc,
                effect,
                probability,
                dem,
            );
        }
        if let Some((effect, magnitude)) = fit.residual {
            dem.add_idle_noise_residual(NoiseChannelResidual {
                location_index: u32::try_from(loc_idx)
                    .expect("fault-location index must fit in residual metadata"),
                channel_kind: NoiseChannelKind::SingleQubitGate,
                effect,
                magnitude,
                channel_weight,
            });
        }
        Ok(())
    }

    /// Converts a categorical two-qubit gate channel at the propagated-signature layer.
    fn process_two_qubit_fault_source_tracked(
        &self,
        loc1: usize,
        loc2: usize,
        rates: [f64; 15],
        dem: &mut DetectorErrorModel,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) -> Result<(), DemBuilderError> {
        let loc1_meta = &self.influence_map.locations[loc1];
        let loc2_meta = &self.influence_map.locations[loc2];
        let context = format!(
            "two-qubit {} gate at locations {loc1} and {loc2}",
            loc1_meta.gate_type
        );
        validate_exclusive_probabilities(&rates, &context)
            .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
        let channel_weight = rates.iter().sum();

        let effects =
            self.two_qubit_effect_table(loc1, loc2, meas_to_detectors, meas_to_observables);

        let mut exclusive = BTreeMap::new();
        for p1 in 0u8..4 {
            for p2 in 0u8..4 {
                if p1 == 0 && p2 == 0 {
                    continue;
                }
                let flat = 4 * (p1 as usize) + (p2 as usize);
                let probability = rates[flat - 1];
                let effect = effects[p1 as usize][p2 as usize].clone();
                if effect.is_empty() || probability == 0.0 {
                    continue;
                }
                *exclusive.entry(effect).or_insert(0.0) += probability;
            }
        }
        let fit = fit_exclusive_signatures(exclusive, FaultMechanism::xor, &context)
            .map_err(|error| DemBuilderError::ConfigurationError(error.to_string()))?;
        for (effect, probability) in fit.mechanisms {
            dem.add_direct_contribution_with_source(
                effect,
                probability,
                SourceMetadata::new(
                    &[loc1, loc2],
                    &[],
                    &[loc1_meta.gate_type, loc2_meta.gate_type],
                    &[loc1_meta.before, loc2_meta.before],
                )
                .with_direct_source_family(DirectSourceFamily::ExclusiveSignature),
            );
        }
        if let Some((effect, magnitude)) = fit.residual {
            dem.add_idle_noise_residual(NoiseChannelResidual {
                location_index: u32::try_from(loc1)
                    .expect("fault-location index must fit in residual metadata"),
                channel_kind: NoiseChannelKind::TwoQubitGate,
                effect,
                magnitude,
                channel_weight,
            });
        }
        Ok(())
    }

    fn two_qubit_effect_table(
        &self,
        loc1: usize,
        loc2: usize,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) -> [[FaultMechanism; 4]; 4] {
        let x1 = self.compute_mechanism(loc1, Pauli::X, meas_to_detectors, meas_to_observables);
        let z1 = self.compute_mechanism(loc1, Pauli::Z, meas_to_detectors, meas_to_observables);
        let x2 = self.compute_mechanism(loc2, Pauli::X, meas_to_detectors, meas_to_observables);
        let z2 = self.compute_mechanism(loc2, Pauli::Z, meas_to_detectors, meas_to_observables);

        let get_single_effect = |p: u8, x: &FaultMechanism, z: &FaultMechanism| -> FaultMechanism {
            match p {
                0 => FaultMechanism::new(),
                1 => x.clone(),
                2 => x.xor(z),
                3 => z.clone(),
                _ => unreachable!("Pauli index must be 0-3"),
            }
        };

        let mut effects: [[FaultMechanism; 4]; 4] = Default::default();
        for p1 in 0..4u8 {
            for p2 in 0..4u8 {
                let e1 = get_single_effect(p1, &x1, &z1);
                let e2 = get_single_effect(p2, &x2, &z2);
                effects[p1 as usize][p2 as usize] = e1.xor(&e2);
            }
        }
        effects
    }

    fn two_qubit_effect_table_for_map(
        influence_map: &DagFaultInfluenceMap,
        loc1: usize,
        loc2: usize,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) -> [[FaultMechanism; 4]; 4] {
        let x1 = Self::compute_mechanism_for_map(
            influence_map,
            loc1,
            Pauli::X,
            meas_to_detectors,
            meas_to_observables,
        );
        let z1 = Self::compute_mechanism_for_map(
            influence_map,
            loc1,
            Pauli::Z,
            meas_to_detectors,
            meas_to_observables,
        );
        let x2 = Self::compute_mechanism_for_map(
            influence_map,
            loc2,
            Pauli::X,
            meas_to_detectors,
            meas_to_observables,
        );
        let z2 = Self::compute_mechanism_for_map(
            influence_map,
            loc2,
            Pauli::Z,
            meas_to_detectors,
            meas_to_observables,
        );

        let get_single_effect = |p: u8, x: &FaultMechanism, z: &FaultMechanism| -> FaultMechanism {
            match p {
                0 => FaultMechanism::new(),
                1 => x.clone(),
                2 => x.xor(z),
                3 => z.clone(),
                _ => unreachable!("Pauli index must be 0-3"),
            }
        };

        let mut effects: [[FaultMechanism; 4]; 4] = Default::default();
        for p1 in 0..4u8 {
            for p2 in 0..4u8 {
                let e1 = get_single_effect(p1, &x1, &z1);
                let e2 = get_single_effect(p2, &x2, &z2);
                effects[p1 as usize][p2 as usize] = e1.xor(&e2);
            }
        }
        effects
    }

    #[allow(clippy::too_many_arguments)]
    fn add_two_qubit_pauli_contribution(
        loc1: usize,
        loc2: usize,
        p1: u8,
        p2: u8,
        prob: f64,
        effects: &[[FaultMechanism; 4]; 4],
        loc1_meta: &DagSpacetimeLocation,
        loc2_meta: &DagSpacetimeLocation,
        dem: &mut DetectorErrorModel,
        direct_source_family: DirectSourceFamily,
    ) {
        let effect = &effects[p1 as usize][p2 as usize];
        if effect.is_empty() {
            return;
        }

        let e1 = &effects[p1 as usize][0];
        let e2 = &effects[0][p2 as usize];

        let graphlike_decomposable = effect.num_detectors() == 2
            && effect.dem_outputs.is_empty()
            && !e1.is_empty()
            && !e2.is_empty()
            && e1.num_detectors() <= 2
            && e2.num_detectors() <= 2;
        if graphlike_decomposable {
            dem.mark_graphlike_decomposable(effect.detectors[0], effect.detectors[1]);
        }

        let source_locations = [loc1, loc2];
        let source_paulis = [Pauli::from_u8(p1), Pauli::from_u8(p2)];
        let source_gate_types = [loc1_meta.gate_type, loc2_meta.gate_type];
        let source_before_flags = [loc1_meta.before, loc2_meta.before];

        if let Some((a1, a2, b1, b2)) = get_y_decomposition(p1, p2) {
            let e_a = &effects[a1 as usize][a2 as usize];
            let e_b = &effects[b1 as usize][b2 as usize];
            let source = SourceMetadata::new(
                &source_locations,
                &source_paulis,
                &source_gate_types,
                &source_before_flags,
            )
            .with_replacement_branch();
            dem.add_y_decomposed_contribution_with_source(e_a, e_b, prob, source);
        } else {
            let source = SourceMetadata::new(
                &source_locations,
                &source_paulis,
                &source_gate_types,
                &source_before_flags,
            )
            .with_direct_source_family(direct_source_family)
            .with_replacement_branch();

            dem.add_direct_contribution_with_source_components(
                effect.clone(),
                prob,
                source,
                &DirectSourceComponents::new(e1, e2),
            );
        }
    }

    fn has_active_record_noise(&self) -> bool {
        self.noise
            .measurement_noise_kind
            .has_record_noise(self.noise.p_meas, self.per_gate.as_ref())
            && self.influence_map.locations.iter().any(|loc| {
                loc.before
                    && loc.gate_type.consumes_measurement_record()
                    && self.measurement_rate_for_loc(loc) > 0.0
            })
    }

    /// Index records once, retaining multiplicities until duplicate validation.
    fn build_record_flip_mappings(&self) -> Result<RecordFlipMappings, DemBuilderError> {
        let mut occurrences: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
        for (record, &(node, qubit, _)) in self.influence_map.measurements.iter().enumerate() {
            let entry = occurrences.entry((node, qubit)).or_insert((record, 0));
            entry.1 += 1;
        }
        let mut records = BTreeMap::new();
        for ((node, qubit), (record, count)) in occurrences {
            if count != 1 {
                let message = format!(
                    "ambiguous measurement record for node {node} qubit {qubit}: \
                     found {count}, expected exactly one; use StateFlip or a circuit-built map"
                );
                return Err(DemBuilderError::ConfigurationError(message));
            }
            records.insert((node, qubit), record);
        }
        // Validate locations first so malformed/empty record maps keep their
        // actionable missing-record diagnostic instead of an index-space error.
        for loc in &self.influence_map.locations {
            if loc.before
                && loc.gate_type.consumes_measurement_record()
                && self.measurement_rate_for_loc(loc) > 0.0
            {
                let qubit = loc
                    .qubits
                    .first()
                    .ok_or_else(|| {
                        let message = format!(
                            "no measurement qubit for node {}; \
                             use StateFlip or a circuit-built map",
                            loc.node
                        );
                        DemBuilderError::ConfigurationError(message)
                    })?
                    .index();
                if !records.contains_key(&(loc.node, qubit)) {
                    let message = format!(
                        "no measurement record for node {} qubit {qubit}: \
                         found 0, expected exactly one; use StateFlip or a circuit-built map",
                        loc.node
                    );
                    return Err(DemBuilderError::ConfigurationError(message));
                }
            }
        }
        if !self
            .influence_map
            .detector_indices_are_measurement_records()
        {
            let message = "measurement_noise_kind = RecordFlip requires measurement-record \
                           influence indices; this map's detector basis differs from its \
                           measurement records; use DagFaultAnalyzer or a circuit-built DemBuilder";
            return Err(DemBuilderError::ConfigurationError(message.into()));
        }
        // Match try_build's policy for both reference kinds, even through build().
        self.validate_measurement_count()?;
        self.validate_metadata_refs()?;
        let mut detectors: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for detector in &self.detectors {
            for record in
                self.measurement_indices_from_refs(&detector.records, &detector.meas_ids)?
            {
                detectors.entry(record).or_default().push(detector.id);
            }
        }
        Ok(RecordFlipMappings {
            records,
            detectors,
            observables: self.build_record_flip_observable_mapping()?,
        })
    }

    /// Record flips use every observable definition, including influence-map outputs.
    /// The map retains no original observable record sets: JSON controls readout
    /// effects, while gate faults use the influence output for a same-id observable.
    fn build_record_flip_observable_mapping(
        &self,
    ) -> Result<BTreeMap<usize, Vec<u32>>, DemBuilderError> {
        if self
            .influence_map
            .influences
            .max_dem_output_index()
            .is_some_and(|index| index >= self.influence_map.dem_output_metadata.len())
        {
            let message = "measurement_noise_kind = RecordFlip cannot interpret influence \
                           outputs with unknown kinds; supply dem_output_metadata identifying \
                           observables and tracked Paulis, use a circuit-built map, or use StateFlip";
            return Err(DemBuilderError::ConfigurationError(message.into()));
        }
        for id in self.influence_map.observable_ids() {
            if !self
                .observables
                .iter()
                .any(|observable| observable.id == id)
            {
                return Err(DemBuilderError::ConfigurationError(format!(
                    "observable {id} has no record definition for measurement_noise_kind = RecordFlip; supply observable definitions or use StateFlip"
                )));
            }
        }
        let mut mapping: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for observable in &self.observables {
            for record in
                self.measurement_indices_from_refs(&observable.records, &observable.meas_ids)?
            {
                mapping.entry(record).or_default().push(observable.id);
            }
        }
        Ok(mapping)
    }

    /// Builds mappings from measurement indices to detector/DEM-output IDs.
    pub(crate) fn build_measurement_mappings(
        &self,
    ) -> (BTreeMap<usize, Vec<u32>>, BTreeMap<usize, Vec<u32>>) {
        let mut meas_to_detectors: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        let mut meas_to_observables: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        let influence_observable_ids = self.influence_map.observable_ids();

        for det in &self.detectors {
            if det.records.is_empty() {
                for &meas_id in &det.meas_ids {
                    if let Some(influence_idx) = self.resolve_meas_id_to_map_index(meas_id) {
                        meas_to_detectors
                            .entry(influence_idx)
                            .or_default()
                            .push(det.id);
                    }
                }
            } else {
                for &rec in &det.records {
                    if let Some(influence_idx) =
                        record_offset_to_absolute_index(self.num_measurements, rec)
                            .filter(|&index| index < self.num_measurements)
                    {
                        meas_to_detectors
                            .entry(influence_idx)
                            .or_default()
                            .push(det.id);
                    }
                }
            }
        }

        for obs in &self.observables {
            if influence_observable_ids.contains(&obs.id) {
                // When both come from one circuit the reader enforced agreement, and
                // annotation propagation seeds the measurement basis, so this drops only
                // an identical duplicate of the propagated observable. Definitions from
                // another source are not compared with the map's outputs.
                continue;
            }
            if obs.records.is_empty() {
                for &meas_id in &obs.meas_ids {
                    if let Some(influence_idx) = self.resolve_meas_id_to_map_index(meas_id) {
                        meas_to_observables
                            .entry(influence_idx)
                            .or_default()
                            .push(obs.id);
                    }
                }
            } else {
                for &rec in &obs.records {
                    if let Some(influence_idx) =
                        record_offset_to_absolute_index(self.num_measurements, rec)
                            .filter(|&index| index < self.num_measurements)
                    {
                        meas_to_observables
                            .entry(influence_idx)
                            .or_default()
                            .push(obs.id);
                    }
                }
            }
        }

        (meas_to_detectors, meas_to_observables)
    }

    /// Computes the fault mechanism for a fault at the given location and Pauli type.
    pub(crate) fn compute_mechanism(
        &self,
        loc_idx: usize,
        pauli: Pauli,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) -> FaultMechanism {
        Self::compute_mechanism_for_map(
            self.influence_map,
            loc_idx,
            pauli,
            meas_to_detectors,
            meas_to_observables,
        )
    }

    fn compute_mechanism_for_map(
        influence_map: &DagFaultInfluenceMap,
        loc_idx: usize,
        pauli: Pauli,
        meas_to_detectors: &BTreeMap<usize, Vec<u32>>,
        meas_to_observables: &BTreeMap<usize, Vec<u32>>,
    ) -> FaultMechanism {
        // Get the measurement indices that this fault flips
        let rust_dets = influence_map.get_detector_indices(loc_idx, pauli.as_u8());

        // Convert to pre-defined detector IDs using XOR
        let mut triggered_dets: SmallVec<[u32; 4]> = SmallVec::new();
        let mut triggered_obs: SmallVec<[u32; 2]> = SmallVec::new();
        let mut triggered_tracked_paulis: SmallVec<[u32; 2]> = SmallVec::new();

        for dem_output_idx in influence_map.get_observable_indices(loc_idx, pauli.as_u8()) {
            xor_toggle_2(&mut triggered_obs, dem_output_idx);
        }
        for tracked_pauli_idx in influence_map.get_tracked_pauli_indices(loc_idx, pauli.as_u8()) {
            xor_toggle_2(&mut triggered_tracked_paulis, tracked_pauli_idx);
        }

        for &rust_det in rust_dets {
            let meas_idx = rust_det as usize;

            // Map to pre-defined detectors
            if let Some(det_ids) = meas_to_detectors.get(&meas_idx) {
                for &det_id in det_ids {
                    xor_toggle_4(&mut triggered_dets, det_id);
                }
            }

            // Map to observables
            if let Some(obs_ids) = meas_to_observables.get(&meas_idx) {
                for &obs_id in obs_ids {
                    xor_toggle_2(&mut triggered_obs, obs_id);
                }
            }
        }

        // Sort for canonical form
        triggered_dets.sort_unstable();
        triggered_obs.sort_unstable();
        triggered_tracked_paulis.sort_unstable();

        FaultMechanism::from_sorted_with_tracked_paulis(
            triggered_dets,
            triggered_obs,
            triggered_tracked_paulis,
        )
    }
}

/// Toggles an element in a vec (add if not present, remove if present).
fn xor_toggle_4(vec: &mut SmallVec<[u32; 4]>, value: u32) {
    if let Some(pos) = vec.iter().position(|&v| v == value) {
        vec.remove(pos);
    } else {
        vec.push(value);
    }
}

/// Toggles an element in a vec (add if not present, remove if present).
fn xor_toggle_2(vec: &mut SmallVec<[u32; 2]>, value: u32) {
    if let Some(pos) = vec.iter().position(|&v| v == value) {
        vec.remove(pos);
    } else {
        vec.push(value);
    }
}

fn two_qubit_label_to_pauli_indices(label: &str) -> Option<(u8, u8)> {
    let mut chars = label.chars();
    let p1 = pauli_label_to_index(chars.next()?)?;
    let p2 = pauli_label_to_index(chars.next()?)?;
    chars.next().is_none().then_some((p1, p2))
}

fn two_qubit_label_for_replay(pauli: &pecos_core::PauliString) -> Result<String, DemBuilderError> {
    super::types::two_qubit_pauli_label(pauli, [pecos_core::QubitId(0), pecos_core::QubitId(1)])
        .map_err(|_| DemBuilderError::ConfigurationError(format!(
            "exact_branch_replay replacement Pauli {} is not supported by the two-qubit replay path; use a Pauli supported on the gate operands",
            pauli.to_sparse_str()
        )))
}

fn pauli_label_to_index(label: char) -> Option<u8> {
    match label {
        'I' => Some(0),
        'X' => Some(1),
        'Y' => Some(2),
        'Z' => Some(3),
        _ => None,
    }
}

// ============================================================================
// Intra-Channel Decomposition
// ============================================================================

/// Returns the intra-channel decomposition for Y-containing Pauli cases.
///
/// For any two-qubit Pauli case (p1, p2) that contains Y, returns the
/// decomposition (a1, a2, b1, b2) such that:
///   effect(p1, p2) = effect(a1, a2) XOR effect(b1, b2)
///
/// This is based on the Pauli algebra identity Y = iXZ (phase ignored for effects):
/// - YI = XI * ZI  (tensor product: Y⊗I = (X⊗I)(Z⊗I))
/// - IY = IX * IZ
/// - XY = XX * IZ  (X⊗Y = X⊗(XZ) = (X⊗X)(I⊗Z))
/// - YX = XX * ZI
/// - YY = XX * ZZ
/// - YZ = XZ * ZI
/// - ZY = ZX * IZ
///
/// Pauli indices: I=0, X=1, Y=2, Z=3
///
/// Returns `None` if the case doesn't contain Y (no decomposition needed).
#[inline]
fn get_y_decomposition(p1: u8, p2: u8) -> Option<(u8, u8, u8, u8)> {
    // Only Y-containing cases can be decomposed
    match (p1, p2) {
        (2, 0) => Some((1, 0, 3, 0)), // YI -> XI ^ ZI
        (0, 2) => Some((0, 1, 0, 3)), // IY -> IX ^ IZ
        (1, 2) => Some((1, 1, 0, 3)), // XY -> XX ^ IZ
        (2, 1) => Some((1, 1, 3, 0)), // YX -> XX ^ ZI
        (2, 2) => Some((1, 1, 3, 3)), // YY -> XX ^ ZZ
        (2, 3) => Some((1, 3, 3, 0)), // YZ -> XZ ^ ZI
        (3, 2) => Some((3, 1, 0, 3)), // ZY -> ZX ^ IZ
        _ => None,                    // No Y involved
    }
}

// ============================================================================
// JSON Parsing
// ============================================================================

/// Parses detector definitions from JSON.
///
/// # Errors
/// Returns [`DemBuilderError`] when metadata fails schema or JSON validation.
pub fn parse_detectors_json(json: &str) -> Result<Vec<ParsedDetector>, DemBuilderError> {
    let json = json.trim();
    if json.is_empty() || json == "[]" {
        return Ok(Vec::new());
    }

    let parsed: serde_json::Value = serde_json::from_str(json).map_err(|err| {
        DemBuilderError::ParseError(format!("detectors JSON is malformed: {err}"))
    })?;
    let array = parsed
        .as_array()
        .ok_or_else(|| DemBuilderError::ParseError("detectors_json must be a JSON list".into()))?;
    array.iter().map(parse_single_detector).collect()
}

/// Parses a single detector object.
fn parse_single_detector(value: &serde_json::Value) -> Result<ParsedDetector, DemBuilderError> {
    let object = value
        .as_object()
        .ok_or_else(|| DemBuilderError::ParseError("detector entry must be an object".into()))?;
    reject_tracked_pauli(object, "detector")?;
    let id = extract_u32(
        object,
        &["id", "detector_id"],
        'D',
        "missing detector id",
        "detector id out of range",
    )?;

    let coords = extract_coords(object)?;
    let (records, meas_ids) = extract_measurement_refs(object, "detector")?;

    let label = extract_definition_label(object, "detector")?;

    Ok(ParsedDetector {
        fault_sector: parse_fault_sector(object.get("fault_sector"), id)
            .map_err(DemBuilderError::ParseError)?,
        id,
        coords,
        records,
        meas_ids,
        label,
    })
}

/// Parses observable definitions from JSON.
///
/// # Errors
/// Returns [`DemBuilderError`] when metadata fails schema or JSON validation.
pub fn parse_observables_json(json: &str) -> Result<Vec<ParsedObservable>, DemBuilderError> {
    let json = json.trim();
    if json.is_empty() || json == "[]" {
        return Ok(Vec::new());
    }

    let parsed: serde_json::Value = serde_json::from_str(json).map_err(|err| {
        DemBuilderError::ParseError(format!("observables JSON is malformed: {err}"))
    })?;
    let array = parsed.as_array().ok_or_else(|| {
        DemBuilderError::ParseError("observables_json must be a JSON list".into())
    })?;
    array.iter().map(parse_single_observable).collect()
}

/// Parses a single observable object.
fn parse_single_observable(value: &serde_json::Value) -> Result<ParsedObservable, DemBuilderError> {
    let object = value
        .as_object()
        .ok_or_else(|| DemBuilderError::ParseError("observable entry must be an object".into()))?;
    reject_tracked_pauli(object, "observable")?;
    let id = extract_u32(
        object,
        &["id", "observable_id"],
        'L',
        "missing observable id",
        "observable id out of range",
    )?;

    let (records, meas_ids) = extract_measurement_refs(object, "observable")?;
    let label = extract_definition_label(object, "observable")?;

    let reference = match object.get("reference") {
        None | Some(serde_json::Value::Null) => None,
        Some(value) => match value.as_u64() {
            Some(0) => Some(0),
            Some(1) => Some(1),
            _ => {
                return Err(DemBuilderError::ParseError(format!(
                    "observable {id} has invalid 'reference' {value}; expected integer 0 or 1 or null"
                )));
            }
        },
    };

    Ok(ParsedObservable {
        id,
        records,
        meas_ids,
        label,
        reference,
    })
}

/// A present-but-malformed label is rejected rather than silently treated as
/// absent; the richer DEM metadata parser already holds that line.
fn extract_definition_label(
    object: &serde_json::Map<String, serde_json::Value>,
    kind: &str,
) -> Result<Option<String>, DemBuilderError> {
    match object.get("label") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(label)) => Ok(Some(label.clone())),
        Some(other) => Err(DemBuilderError::ParseError(format!(
            "{kind} label must be a string or null, got {other}"
        ))),
    }
}

/// Validate gate noise metadata, measurement counts and unique stamped IDs at sampler
/// and MEM boundaries.
pub(crate) fn validate_sampler_measurements(
    map: &DagFaultInfluenceMap,
) -> Result<(), DemBuilderError> {
    map.validate_noise_attributes()
        .map_err(DemBuilderError::ConfigurationError)?;
    DemBuilder::new(map).validate_measurement_count()
}

/// Validate raw sampler records at the construction boundary. With no measurements,
/// records remain opaque coordinates; no circuit exists to bound them against.
pub(crate) fn validate_sampler_records(
    kind: &str,
    records: &[Vec<i32>],
    num_measurements: usize,
) -> Result<(), DemBuilderError> {
    if num_measurements == 0 {
        return Ok(());
    }
    for (id, records) in records.iter().enumerate() {
        for &record in records {
            if record_offset_to_absolute_index(num_measurements, record)
                .filter(|&index| index < num_measurements)
                .is_none()
            {
                return Err(DemBuilderError::ParseError(format!(
                    "{kind} {id} references record offset {record}, which is out of range \
                     for a circuit with {num_measurements} measurement(s)"
                )));
            }
        }
    }
    Ok(())
}

/// Reject requested idle noise when the map has no idle location to carry it;
/// otherwise every builder would silently drop it. `idle_noise_request` names
/// the requesting settings, as returned by `idle_noise_request()`.
pub(crate) fn validate_idle_noise_targets(
    map: &DagFaultInfluenceMap,
    idle_noise_request: Option<String>,
) -> Result<(), DemBuilderError> {
    let Some(request) = idle_noise_request else {
        return Ok(());
    };
    let has_idle = map
        .locations
        .iter()
        .any(|loc| loc.gate_type == GateType::Idle && !loc.before);
    if !has_idle {
        return Err(DemBuilderError::ConfigurationError(format!(
            "idle-noise parameters have no idle gates to attach to (requested: {request}); insert explicit Idle gates with durations, or use a runtime that emits scheduled idles"
        )));
    }
    Ok(())
}

fn validate_dense_sampler_ids(kind: &str, ids: &[u32]) -> Result<(), DemBuilderError> {
    for pair in ids.windows(2) {
        if pair[0] == pair[1] {
            return Err(DemBuilderError::ParseError(format!(
                "duplicate {kind} id {}",
                pair[0]
            )));
        }
    }
    if ids
        .iter()
        .enumerate()
        .any(|(index, &id)| usize::try_from(id) != Ok(index))
    {
        return Err(DemBuilderError::ParseError(format!(
            "{kind} ids {ids:?} must be dense from 0 to {} (exclusive)",
            ids.len()
        )));
    }
    Ok(())
}

/// Check schema, dense ids and each reference at the setter. Co-present record
/// and ID redundancy is checked when the sampler is built.
pub(crate) fn validate_sampler_json(
    json: &str,
    map: &DagFaultInfluenceMap,
    detectors: bool,
) -> Result<(), DemBuilderError> {
    reject_duplicate_stamped_meas_ids(map)?;
    let (kind, mut refs): (_, Vec<_>) = if detectors {
        (
            "Detector",
            parse_detectors_json(json)?
                .into_iter()
                .map(|d| (d.id, d.records, d.meas_ids))
                .collect(),
        )
    } else {
        (
            "Observable",
            parse_observables_json(json)?
                .into_iter()
                .map(|o| (o.id, o.records, o.meas_ids))
                .collect(),
        )
    };
    refs.sort_unstable_by_key(|entry| entry.0);
    validate_dense_sampler_ids(kind, &refs.iter().map(|entry| entry.0).collect::<Vec<_>>())?;
    for (id, records, meas_ids) in refs {
        if map.measurements.is_empty() {
            resolve_sampler_record_vector(kind, id, &records, &meas_ids, map)?;
        } else {
            resolve_sampler_record_vector(kind, id, &records, &[], map)?;
            resolve_sampler_record_vector(kind, id, &[], &meas_ids, map)?;
        }
    }
    Ok(())
}

/// Parse detector JSON into per-detector measurement-reference vectors for the
/// sampler builders, enforcing the **same** validation and resolution as
/// `DemBuilder`.
///
/// Schema/type validation (rejects malformed JSON, a non-list top level, a
/// non-object entry, non-integer values, `tracked_pauli` entries, and entries
/// referencing neither `records` nor `meas_ids`) comes from the shared serde
/// parser. On top of that, this resolves every reference against the
/// `influence_map` exactly as `DemBuilder::validate_metadata_refs` /
/// `resolve_meas_id_to_map_index` do, and rejects fail-loud:
///   - a `records` offset that is out of range,
///   - a `meas_ids` value that does not resolve (a stamped `MeasId` absent from
///     the circuit, or -- when the circuit carries no stable ids -- an
///     out-of-range positional index), and
///   - co-present `records` + `meas_ids` that reference different measurements.
///
/// `meas_ids` are stamped stable ids when `influence_map.meas_ids` is populated
/// (the traced `from_guppy`/`from_circuit` path), and positional indices only
/// when it is empty -- matching `DemBuilder`. The returned vector uses the
/// sampler's storage convention: negative `records` offsets are kept as-is
/// (preferred when present, like `DemBuilder`), while a `meas_ids`-only entry is
/// emitted as absolute map positions (positive ints). Legacy positional ids
/// already name map positions. Entries are
/// sorted by declared id, which must be unique and dense from zero.
///
/// An empty influence map (no measurements) keeps the escape hatch: refs are
/// opaque pass-through coordinates and resolution is skipped.
pub(crate) fn parse_detector_record_vectors(
    json: &str,
    influence_map: &DagFaultInfluenceMap,
) -> Result<Vec<Vec<i32>>, DemBuilderError> {
    reject_duplicate_stamped_meas_ids(influence_map)?;
    let mut definitions = parse_detectors_json(json)?;
    definitions.sort_unstable_by_key(|d| d.id);
    validate_dense_sampler_ids(
        "Detector",
        &definitions.iter().map(|d| d.id).collect::<Vec<_>>(),
    )?;
    definitions
        .iter()
        .map(|d| {
            resolve_sampler_record_vector("Detector", d.id, &d.records, &d.meas_ids, influence_map)
        })
        .collect()
}

/// Observable counterpart of [`parse_detector_record_vectors`].
pub(crate) fn parse_observable_record_vectors(
    json: &str,
    influence_map: &DagFaultInfluenceMap,
) -> Result<Vec<Vec<i32>>, DemBuilderError> {
    reject_duplicate_stamped_meas_ids(influence_map)?;
    let mut definitions = parse_observables_json(json)?;
    definitions.sort_unstable_by_key(|o| o.id);
    validate_dense_sampler_ids(
        "Observable",
        &definitions.iter().map(|o| o.id).collect::<Vec<_>>(),
    )?;
    definitions
        .iter()
        .map(|o| {
            resolve_sampler_record_vector(
                "Observable",
                o.id,
                &o.records,
                &o.meas_ids,
                influence_map,
            )
        })
        .collect()
}

/// Reject a circuit whose stable `MeasId`s are not unique, before resolving any
/// `meas_ids`. A duplicate would make stamped-id resolution bind to the first
/// occurrence (an ambiguous, silently-wrong bind); it indicates a trace/replay
/// bug, not bad caller input. Shared by `DemBuilder::validate_measurement_count`
/// and the sampler and MEM build paths, so they reject exactly the same inputs.
fn reject_duplicate_stamped_meas_ids(
    influence_map: &DagFaultInfluenceMap,
) -> Result<(), DemBuilderError> {
    let mut seen = std::collections::HashSet::with_capacity(influence_map.meas_ids.len());
    for mid in &influence_map.meas_ids {
        if !seen.insert(mid.index()) {
            return Err(DemBuilderError::ParseError(format!(
                "duplicate stable MeasId {} in the traced circuit; each \
                 measurement must have a unique stamped id",
                mid.index()
            )));
        }
    }
    Ok(())
}

/// Resolve a stamped/positional `meas_id` against the influence map, mirroring
/// `DemBuilder::resolve_meas_id_to_map_index`: a stamped stable id when the
/// circuit carries them, a positional index only when it does not.
fn resolve_sampler_meas_id(influence_map: &DagFaultInfluenceMap, meas_id: usize) -> Option<usize> {
    if influence_map.meas_ids.is_empty() {
        (meas_id < influence_map.measurements.len()).then_some(meas_id)
    } else {
        influence_map
            .meas_ids
            .iter()
            .position(|mid| mid.index() == meas_id)
            .filter(|&index| index < influence_map.measurements.len())
    }
}

/// Resolve a parsed `records`/`meas_ids` pair to the sampler's single-`Vec<i32>`
/// convention, with `DemBuilder`-equivalent validation. See
/// [`parse_detector_record_vectors`] for the contract.
fn resolve_sampler_record_vector(
    kind: &str,
    id: u32,
    records: &[i32],
    meas_ids: &[usize],
    influence_map: &DagFaultInfluenceMap,
) -> Result<Vec<i32>, DemBuilderError> {
    let num_measurements = influence_map.measurements.len();

    // Escape hatch: an empty influence map makes refs opaque pass-through
    // coordinates with no circuit to resolve against. Prefer records; emit
    // meas_ids verbatim as positional indices (there are no stable ids).
    if num_measurements == 0 {
        if !records.is_empty() {
            return Ok(records.to_vec());
        }
        return meas_ids
            .iter()
            .map(|&m| {
                i32::try_from(m).map_err(|_| {
                    DemBuilderError::ParseError(format!(
                        "{kind} {id} meas_id {m} is out of range for an i32 record vector"
                    ))
                })
            })
            .collect();
    }

    // Resolve each form to absolute measurement indices, fail-loud.
    let records_abs = records
        .iter()
        .map(|&offset| {
            record_offset_to_absolute_index(num_measurements, offset)
                .filter(|&index| index < num_measurements)
                .ok_or_else(|| {
                    DemBuilderError::ParseError(format!(
                        "{kind} {id} references record offset {offset}, which is out of \
                         range for a circuit with {num_measurements} measurement(s)"
                    ))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let meas_ids_abs = meas_ids
        .iter()
        .map(|&meas_id| {
            resolve_sampler_meas_id(influence_map, meas_id).ok_or_else(|| {
                DemBuilderError::ParseError(format!(
                    "{kind} {id} references meas_id {meas_id}, which is not present in \
                     the circuit's {num_measurements} measurement(s)"
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Co-present records and meas_ids must reference the same measurements
    // (mirrors `validate_metadata_refs`); they are alternatives, not additive.
    if !records.is_empty() && !meas_ids.is_empty() {
        let mut a = records_abs.clone();
        let mut b = meas_ids_abs.clone();
        a.sort_unstable();
        b.sort_unstable();
        if a != b {
            return Err(DemBuilderError::ParseError(format!(
                "{kind} {id} has both 'records' and 'meas_ids' but they reference \
                 different measurements (records -> {a:?}, meas_ids -> {b:?}); they \
                 are alternatives, not additive"
            )));
        }
    }

    // Prefer records (kept as Stim offsets, like `DemBuilder`); otherwise emit
    // the resolved absolute indices, which the sampler reads as positive
    // (absolute-index) record values.
    if !records.is_empty() {
        return Ok(records.to_vec());
    }
    meas_ids_abs
        .iter()
        .map(|&idx| {
            i32::try_from(idx).map_err(|_| {
                DemBuilderError::ParseError(format!(
                    "{kind} {id} resolved measurement index {idx} exceeds i32 range"
                ))
            })
        })
        .collect()
}

/// Rejects a JSON entry that declares `kind: "tracked_pauli"`.
///
/// Tracked Paulis reference qubits via `pauli`, not measurements, and are
/// only produced from circuit annotations -- never from `detectors_json` /
/// `observables_json`. The JSON parser reads only `id`/`records`, so a
/// tracked-Pauli entry here would be silently parsed as the wrong thing.
fn reject_tracked_pauli(
    object: &serde_json::Map<String, serde_json::Value>,
    kind: &str,
) -> Result<(), DemBuilderError> {
    if object.get("kind").and_then(serde_json::Value::as_str) == Some("tracked_pauli") {
        return Err(DemBuilderError::ParseError(format!(
            "{kind} entry uses kind=\"tracked_pauli\", which is not supported \
             in detectors_json/observables_json (tracked Paulis come only \
             from circuit annotations)"
        )));
    }
    Ok(())
}

/// Reads an entry id as either an unsigned integer or the DEM-label string
/// form (`prefix` is `'D'` for detectors, `'L'` for observables, e.g.
/// `"D0"`/`"L0"`); both normalize to the same integer. A string id with the
/// wrong prefix or a non-numeric body is a hard error -- silently
/// reinterpreting it would risk a mislabeled DEM.
fn extract_u32(
    object: &serde_json::Map<String, serde_json::Value>,
    keys: &[&str],
    prefix: char,
    missing_message: &str,
    range_message: &str,
) -> Result<u32, DemBuilderError> {
    let value = keys
        .iter()
        .find_map(|key| object.get(*key))
        .ok_or_else(|| DemBuilderError::ParseError(missing_message.into()))?;
    if let Some(raw) = value.as_u64() {
        return u32::try_from(raw).map_err(|_| DemBuilderError::ParseError(range_message.into()));
    }
    if let Some(s) = value.as_str() {
        let body = s.strip_prefix(prefix);
        if let Some(digits) = body
            && !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
        {
            return digits
                .parse::<u32>()
                .map_err(|_| DemBuilderError::ParseError(range_message.into()));
        }
        return Err(DemBuilderError::ParseError(format!(
            "id {s:?} is not a valid identifier; expected an integer or the \
             {prefix:?}-prefixed form like {prefix}0"
        )));
    }
    Err(DemBuilderError::ParseError(format!(
        "{missing_message}: expected an integer or {prefix:?}-prefixed string id"
    )))
}

/// Extracts an arbitrary-length numerical coordinate vector.
fn extract_coords(
    object: &serde_json::Map<String, serde_json::Value>,
) -> Result<Option<Vec<f64>>, DemBuilderError> {
    let Some(coords) = object.get("coords") else {
        return Ok(None);
    };
    let array = coords
        .as_array()
        .ok_or_else(|| DemBuilderError::ParseError("detector coords must be an array".into()))?;
    let values = array
        .iter()
        .map(|coord| {
            coord
                .as_f64()
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    DemBuilderError::ParseError("detector coords must be finite numbers".into())
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(values))
}

/// Extracts `records`/`meas_ids` arrays.
fn extract_measurement_refs(
    object: &serde_json::Map<String, serde_json::Value>,
    kind: &str,
) -> Result<(Vec<i32>, Vec<usize>), DemBuilderError> {
    let records = if let Some(records) = object.get("records") {
        let array = records.as_array().ok_or_else(|| {
            DemBuilderError::ParseError(format!("{kind} records must be an array"))
        })?;
        array
            .iter()
            .map(|record| {
                let raw = record.as_i64().ok_or_else(|| {
                    DemBuilderError::ParseError(format!("{kind} record offsets must be integers"))
                })?;
                i32::try_from(raw).map_err(|_| {
                    DemBuilderError::ParseError(format!("{kind} record offset out of range"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };

    let meas_ids = if let Some(meas_ids) = object.get("meas_ids") {
        let array = meas_ids.as_array().ok_or_else(|| {
            DemBuilderError::ParseError(format!("{kind} meas_ids must be an array"))
        })?;
        array
            .iter()
            .map(|meas_id| {
                let raw = meas_id.as_i64().ok_or_else(|| {
                    DemBuilderError::ParseError(format!("{kind} meas_ids must be integers"))
                })?;
                usize::try_from(raw).map_err(|_| {
                    DemBuilderError::ParseError(format!("{kind} meas_id out of range"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };

    if records.is_empty() && meas_ids.is_empty() {
        return Err(DemBuilderError::ParseError(format!(
            "{kind} entry has neither 'records' nor 'meas_ids'; it would \
             contribute nothing and silently weaken the DEM"
        )));
    }

    // `records` and `meas_ids` are alternative ways to reference the *same*
    // measurements, not additive. Co-presence is allowed but must be
    // redundant; that equality is enforced fail-loud in
    // `validate_metadata_refs` (which has the circuit context needed to
    // resolve `meas_ids`), not here at the pure-parse stage. The surface
    // `logical_circuit` path legitimately emits both (records = legacy Stim
    // offsets, meas_ids = the same measurements as stable ids).
    Ok((records, meas_ids))
}

fn two_qubit_after_location_pairs(locations: &[DagSpacetimeLocation]) -> Vec<[usize; 2]> {
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (loc_idx, loc) in locations.iter().enumerate() {
        if is_two_qubit_noise_gate(loc.gate_type) && !loc.before {
            groups.entry(loc.node).or_default().push(loc_idx);
        }
    }

    groups
        .into_values()
        .flat_map(|loc_indices| {
            loc_indices
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| [pair[0], pair[1]])
                .collect::<Vec<_>>()
        })
        .collect()
}

impl ExactBranchReplayContext<'_> {
    fn replacement_branch_requests(
        self,
        locations: &[DagSpacetimeLocation],
    ) -> Result<Vec<ExactBranchReplayRequest>, DemBuilderError> {
        let mut requests = Vec::new();
        for [loc1_idx, loc2_idx] in two_qubit_after_location_pairs(locations) {
            let loc1 = &locations[loc1_idx];
            let loc2 = &locations[loc2_idx];
            if loc1.node != loc2.node {
                return Err(DemBuilderError::ConfigurationError(format!(
                    "exact_branch_replay expected paired two-qubit locations to share a node, got {} and {}",
                    loc1.node, loc2.node
                )));
            }
            if loc1.gate_type != loc2.gate_type {
                return Err(DemBuilderError::ConfigurationError(format!(
                    "exact_branch_replay expected paired two-qubit locations at node {} to share a gate type, got {:?} and {:?}",
                    loc1.node, loc1.gate_type, loc2.gate_type
                )));
            }
            let replacement = self.circuit.gate(loc1.node).ok_or_else(|| {
                DemBuilderError::ConfigurationError(format!(
                    "exact_branch_replay expected an original gate at node {}",
                    loc1.node
                ))
            })?;
            if !loc1
                .qubits
                .iter()
                .chain(loc2.qubits.iter())
                .all(|qubit| replacement.qubits.contains(qubit))
            {
                return Err(DemBuilderError::ConfigurationError(format!(
                    "exact_branch_replay location qubits at node {} are not all present in the omitted branch gate",
                    loc1.node
                )));
            }
            requests.push(ExactBranchReplayRequest {
                gate_node: loc1.node,
                gate_type: loc1.gate_type,
                loc_indices: [loc1_idx, loc2_idx],
            });
        }
        Ok(requests)
    }

    #[cfg(test)]
    fn omitted_branch_location_pair(
        self,
        request: ExactBranchReplayRequest,
        original_locations: &[DagSpacetimeLocation],
    ) -> Result<[usize; 2], DemBuilderError> {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;

        let branch = circuit_with_omitted_two_qubit_gate(self.circuit, request.gate_node)?;
        let branch_map = DagFaultAnalyzer::new(&branch).build_influence_map_diagnostic();
        identity_location_pair_for_request(request, original_locations, &branch_map.locations)
    }
}

fn omitted_branch_flips_measurement_parity_from_histories(
    request: ExactBranchReplayRequest,
    ideal_history: &MeasurementHistory,
    branch_history: &MeasurementHistory,
    influence_to_history: &[usize],
    measurement_indices: &[usize],
) -> Result<bool, DemBuilderError> {
    measurement_parity_differs_from_histories(
        ideal_history,
        branch_history,
        influence_to_history,
        measurement_indices,
        &format!(
            "exact_branch_replay omitted gate at node {}",
            request.gate_node
        ),
    )
}

fn measurement_parity_differs_from_histories(
    ideal_history: &MeasurementHistory,
    branch_history: &MeasurementHistory,
    influence_to_history: &[usize],
    measurement_indices: &[usize],
    context: &str,
) -> Result<bool, DemBuilderError> {
    let ideal = measurement_parity_expression(
        ideal_history,
        influence_to_history,
        measurement_indices,
        "ideal",
    )?;
    let branch = measurement_parity_expression(
        branch_history,
        influence_to_history,
        measurement_indices,
        "branch",
    )?;
    if ideal.dependencies != branch.dependencies {
        return Err(DemBuilderError::ConfigurationError(format!(
            "{context} changes measurement dependencies for parity {measurement_indices:?}; this branch is not representable as a single deterministic DEM event"
        )));
    }
    Ok(ideal.flip ^ branch.flip)
}

fn measurement_parity_expression(
    history: &MeasurementHistory,
    influence_to_history: &[usize],
    measurement_indices: &[usize],
    history_label: &str,
) -> Result<MeasurementParityExpression, DemBuilderError> {
    let mut dependencies = BitSet::new();
    let mut flip = false;

    for &measurement_idx in measurement_indices {
        let history_idx = influence_to_history
            .get(measurement_idx)
            .copied()
            .ok_or_else(|| {
                DemBuilderError::ConfigurationError(format!(
                    "exact_branch_replay influence position {measurement_idx} has no measured node"
                ))
            })?;
        let result = history.get(history_idx).ok_or_else(|| {
            DemBuilderError::ConfigurationError(format!(
                    "exact_branch_replay {history_label} history has no entry {history_idx} for influence measurement {measurement_idx}"
            ))
        })?;
        dependencies.symmetric_difference_update(&result.outcome);
        flip ^= result.flip;
    }

    Ok(MeasurementParityExpression { dependencies, flip })
}

fn identity_location_pair_for_request(
    request: ExactBranchReplayRequest,
    original_locations: &[DagSpacetimeLocation],
    branch_locations: &[DagSpacetimeLocation],
) -> Result<[usize; 2], DemBuilderError> {
    let [orig_loc1, orig_loc2] = request.loc_indices;
    let expected_qubits = [
        *original_locations
            .get(orig_loc1)
            .and_then(|loc| loc.qubits.first())
            .ok_or_else(|| {
                DemBuilderError::ConfigurationError(format!(
                    "exact_branch_replay original location {orig_loc1} has no qubit"
                ))
            })?,
        *original_locations
            .get(orig_loc2)
            .and_then(|loc| loc.qubits.first())
            .ok_or_else(|| {
                DemBuilderError::ConfigurationError(format!(
                    "exact_branch_replay original location {orig_loc2} has no qubit"
                ))
            })?,
    ];

    let mut pair = [usize::MAX; 2];
    for (branch_idx, branch_loc) in branch_locations.iter().enumerate() {
        if branch_loc.node != request.gate_node
            || branch_loc.before
            || branch_loc.gate_type != GateType::I
        {
            continue;
        }
        if branch_loc.qubits.first() == Some(&expected_qubits[0]) {
            pair[0] = branch_idx;
        } else if branch_loc.qubits.first() == Some(&expected_qubits[1]) {
            pair[1] = branch_idx;
        }
    }

    if pair.contains(&usize::MAX) {
        return Err(DemBuilderError::ConfigurationError(format!(
            "exact_branch_replay could not find identity branch locations for omitted gate node {} on qubits {:?}",
            request.gate_node, expected_qubits
        )));
    }
    Ok(pair)
}

// ============================================================================
// Convenience: build DEM from circuit (free function to handle lifetimes)
// ============================================================================

/// Build the ordinary fault map with circuit annotation outputs merged once.
pub(crate) fn circuit_influence_map(
    circuit: &pecos_quantum::DagCircuit,
) -> Result<DagFaultInfluenceMap, DemBuilderError> {
    let mut influence_map = crate::fault_tolerance::propagator::DagFaultAnalyzer::new(circuit)
        .build_influence_map_diagnostic();
    influence_map
        .validate_noise_attributes()
        .map_err(DemBuilderError::ConfigurationError)?;
    if let Some(error) = influence_map.unsupported_gate() {
        return Err(DemBuilderError::UnsupportedGate(error.clone()));
    }
    let annotation_map = crate::fault_tolerance::influence_builder::InfluenceBuilder::new(circuit)
        .map_err(DemBuilderError::UnsupportedGate)?
        .with_circuit_annotations()
        .map_err(|err| DemBuilderError::ConfigurationError(err.to_string()))?
        .build()
        .map_err(|err| DemBuilderError::ConfigurationError(err.to_string()))?;
    influence_map.merge_dem_outputs_from(&annotation_map);

    Ok(influence_map)
}

/// Derive candidate detector sectors from single-location X and Z fault effects.
///
/// These candidates require the detector-sector reduction's exact closure check.
/// Noiseless locations are excluded; untouched detectors form singleton sectors.
///
/// # Errors
/// Returns circuit definition or propagation errors, or a configuration error for inline noise.
pub fn derive_detector_sectors(
    circuit: &pecos_quantum::DagCircuit,
) -> Result<Vec<Vec<u32>>, DemBuilderError> {
    if super::inline::uses_inline_noise(circuit) {
        return Err(inline_sector_error());
    }
    let definitions = definitions_from_dag_circuit(circuit)?;
    let influence_map = circuit_influence_map(circuit)?;
    let builder = DemBuilder::new(&influence_map).with_circuit_definitions(definitions)?;
    let (meas_to_detectors, meas_to_observables) = builder.build_measurement_mappings();
    let detector_indices: BTreeMap<_, _> = builder
        .detectors
        .iter()
        .map(|det| det.id)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .enumerate()
        .map(|(index, id)| (id, index))
        .collect();
    let mut components =
        pecos_num::graph::petgraph::unionfind::UnionFind::<usize>::new(detector_indices.len());
    for (loc_idx, location) in influence_map.locations.iter().enumerate() {
        if location.noiseless {
            continue;
        }
        for pauli in [Pauli::X, Pauli::Z] {
            let effect =
                builder.compute_mechanism(loc_idx, pauli, &meas_to_detectors, &meas_to_observables);
            if let Some((&first, rest)) = effect.detectors.split_first() {
                for &id in rest {
                    components.union(detector_indices[&first], detector_indices[&id]);
                }
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for (id, index) in detector_indices {
        groups.entry(components.find(index)).or_default().push(id);
    }
    let mut sectors: Vec<_> = groups.into_values().collect();
    sectors.sort_by_key(|sector| sector[0]);
    Ok(sectors)
}

/// Derive candidate detector sectors from a tick circuit's X and Z fault effects.
///
/// # Errors
/// Returns circuit validation, conversion, definition or propagation errors.
/// Inline-noise circuits are not supported.
pub fn derive_detector_sectors_from_tick_circuit(
    circuit: &pecos_quantum::TickCircuit,
) -> Result<Vec<Vec<u32>>, DemBuilderError> {
    if super::inline::tick_uses_inline_noise(circuit) {
        return Err(inline_sector_error());
    }
    crate::fault_tolerance::noise_attributes::validate_tick_noise_attributes(circuit)
        .map_err(DemBuilderError::ConfigurationError)?;
    if let Some(error) = crate::fault_tolerance::propagator::first_unsupported_tick_gate(circuit) {
        return Err(DemBuilderError::UnsupportedGate(error));
    }
    let dag = pecos_quantum::DagCircuit::try_from(circuit)
        .map_err(|err| DemBuilderError::ConfigurationError(err.to_string()))?;
    derive_detector_sectors(&dag)
}

fn inline_sector_error() -> DemBuilderError {
    DemBuilderError::ConfigurationError(
        "detector-sector derivation does not support inline-noise circuits; use with_detectors (keep_detectors in Python) instead".to_owned(),
    )
}

/// Build a `DetectorErrorModel` from a `DagCircuit` and noise parameters.
///
/// Reads detector/DEM output definitions from circuit metadata attributes.
fn build_dem_from_circuit(
    circuit: &pecos_quantum::DagCircuit,
    noise: NoiseConfig,
) -> Result<DetectorErrorModel, DemBuilderError> {
    if super::inline::uses_inline_noise(circuit) {
        return super::inline::build_inline_dem(circuit, &noise);
    }
    let definitions = definitions_from_dag_circuit(circuit)?;

    let influence_map = circuit_influence_map(circuit)?;

    let builder = DemBuilder::new(&influence_map)
        .with_noise_config(noise)
        .with_exact_branch_replay_context(circuit)
        .with_circuit_definitions(definitions)?;

    builder.try_build()
}

/// Return a branch circuit where one ideal two-qubit gate has been omitted.
///
/// Replacement-branch exact replay needs to evaluate "the hardware branch did
/// not apply this entangler" without disturbing the surrounding DAG wiring.
/// Replacing the selected node by batched identities preserves the node id,
/// qubit wires, and topological context while making the operation itself a
/// no-op on every qubit carried by the original gate.
fn circuit_with_omitted_two_qubit_gate(
    circuit: &pecos_quantum::DagCircuit,
    node: usize,
) -> Result<pecos_quantum::DagCircuit, DemBuilderError> {
    let original = circuit.gate(node).ok_or_else(|| {
        DemBuilderError::ConfigurationError(format!(
            "cannot omit gate at node {node}: no such gate node exists"
        ))
    })?;
    if !original.gate_type.is_two_qubit() {
        return Err(DemBuilderError::ConfigurationError(format!(
            "cannot omit gate at node {node}: {:?} is not a two-qubit gate",
            original.gate_type
        )));
    }

    let mut branch = circuit.clone();
    let replacement = pecos_core::Gate::simple(GateType::I, original.qubits.clone());
    branch
        .update_gate(node, |gate| *gate = replacement)
        .map_err(|err| DemBuilderError::ConfigurationError(err.to_string()))?;
    Ok(branch)
}

// ============================================================================
// Tag-referenced detector resolution
// ============================================================================

/// Resolve `result_tags` on detector/observable JSON into record offsets.
///
/// `tag_to_ords` is the **sound** Guppy `result(tag, ...)` -> measurement
/// ordinal binding recovered structurally by Python from the executed lowered QIS program.
/// Each referenced tag's ordinals are mapped through `source_meas_ids` to stable runtime measurement
/// identities. `result_tags` is an alternative to `records`/`meas_ids` (not
/// additive): any co-present form must resolve to the same measurements.
///
/// Fail-loud (returns `Err`), never silently misbinds:
/// - **Count guard**: if `static_meas_count != source_meas_ids.len()` the trace
///   disagrees with the certified lowered program, so per-occurrence tag binding is unavailable.
/// - An unknown tag, malformed `result_tags`, or invalid JSON is an error.
///
/// # Errors
/// Returns [`DemBuilderError::ParseError`] on the count guard, an unknown tag,
/// malformed `result_tags`, or invalid JSON.
pub fn resolve_result_tags(
    detectors_json: &str,
    observables_json: &str,
    tag_to_ords: &std::collections::BTreeMap<String, Vec<Option<usize>>>,
    static_meas_count: usize,
    source_meas_ids: &[usize],
    runtime_meas_ids: &[usize],
) -> Result<(String, String), DemBuilderError> {
    if static_meas_count != source_meas_ids.len() {
        return Err(DemBuilderError::ParseError(format!(
            "Cannot bind result_tags: the certified lowered program has \
             {static_meas_count} measurement(s) but the traced program emitted \
             {} measurement(s).",
            source_meas_ids.len()
        )));
    }
    let source_set = source_meas_ids
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let runtime_set = runtime_meas_ids
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    if source_set.len() != source_meas_ids.len()
        || runtime_set.len() != runtime_meas_ids.len()
        || source_set != runtime_set
    {
        return Err(DemBuilderError::ParseError(
            "source and runtime measurement identities must be unique and describe the same set"
                .to_string(),
        ));
    }

    let rewrite = |json: &str, kind: &str| -> Result<String, DemBuilderError> {
        if json.trim().is_empty() {
            return Ok(json.to_string());
        }
        let mut value: serde_json::Value = serde_json::from_str(json).map_err(|e| {
            DemBuilderError::ParseError(format!("invalid detector/observable JSON: {e}"))
        })?;
        let Some(entries) = value.as_array_mut() else {
            return Ok(json.to_string());
        };
        for entry in entries.iter_mut() {
            let Some(obj) = entry.as_object_mut() else {
                continue;
            };
            let Some(tags) = obj.remove("result_tags") else {
                continue;
            };

            // Resolve `result_tags` strictly into a list of record offsets.
            let tag_list = tags.as_array().ok_or_else(|| {
                DemBuilderError::ParseError(
                    "result_tags must be a JSON array of strings".to_string(),
                )
            })?;
            let mut tag_meas_ids: Vec<usize> = Vec::new();
            for tag in tag_list {
                let tag = tag.as_str().ok_or_else(|| {
                    DemBuilderError::ParseError("result_tags entries must be strings".to_string())
                })?;
                let ords = tag_to_ords.get(tag).ok_or_else(|| {
                    DemBuilderError::ParseError(format!(
                        "{kind} references result_tag {tag:?}, which the Guppy \
                         program never records via result(...)"
                    ))
                })?;
                for (occurrence, ord) in ords.iter().enumerate() {
                    let ord = ord.ok_or_else(|| {
                        DemBuilderError::ParseError(format!(
                            "{kind} references result_tag {tag:?}, but occurrence {occurrence} is not a direct scalar measurement result"
                        ))
                    })?;
                    let meas_id = source_meas_ids.get(ord).ok_or_else(|| {
                        DemBuilderError::ParseError(format!(
                            "compiler measurement ordinal {ord} is outside the traced source measurement stream"
                        ))
                    })?;
                    tag_meas_ids.push(*meas_id);
                }
            }

            // `result_tags` is an *alternative* to `records` (and `meas_ids`),
            // following the same redundancy discipline as records-vs-meas_ids:
            // co-presence is allowed only when the two forms reference the
            // *same* measurements (sorted-set equality). Additive merging
            // would either silently weaken the DEM (when callers expected
            // alternatives) or corrupt parity by double-referencing (when
            // they were actually redundant).
            let mut existing_meas_ids: Option<Vec<usize>> = None;
            if let Some(meas_ids_value) = obj.get("meas_ids") {
                let meas_ids_array = meas_ids_value.as_array().ok_or_else(|| {
                    DemBuilderError::ParseError(format!(
                        "{kind} meas_ids must be a JSON array of non-negative integers"
                    ))
                })?;
                let mut parsed = Vec::with_capacity(meas_ids_array.len());
                for meas_id in meas_ids_array {
                    let meas_id = meas_id
                        .as_u64()
                        .and_then(|value| usize::try_from(value).ok())
                        .ok_or_else(|| {
                            DemBuilderError::ParseError(format!(
                                "{kind} meas_ids entries must be non-negative integers"
                            ))
                        })?;
                    parsed.push(meas_id);
                }
                existing_meas_ids = Some(parsed);
            }
            if let Some(records_value) = obj.get("records") {
                let records_array = records_value.as_array().ok_or_else(|| {
                    DemBuilderError::ParseError(format!(
                        "{kind} records must be a JSON array of integers"
                    ))
                })?;
                let mut from_records: Vec<usize> = Vec::with_capacity(records_array.len());
                let runtime_len = i64::try_from(runtime_meas_ids.len()).map_err(|_| {
                    DemBuilderError::ParseError("traced measurement count too large".to_string())
                })?;
                for rec in records_array {
                    let r = rec.as_i64().ok_or_else(|| {
                        DemBuilderError::ParseError(format!(
                            "{kind} records entries must be integers"
                        ))
                    })?;
                    let index = runtime_len + r;
                    let index = usize::try_from(index)
                        .ok()
                        .filter(|&value| value < runtime_meas_ids.len())
                        .ok_or_else(|| {
                            DemBuilderError::ParseError(format!(
                                "{kind} record offset {r} is out of range for {} measurements",
                                runtime_meas_ids.len()
                            ))
                        })?;
                    from_records.push(runtime_meas_ids[index]);
                }
                if let Some(existing) = &existing_meas_ids {
                    let mut a = existing.clone();
                    let mut b = from_records.clone();
                    a.sort_unstable();
                    b.sort_unstable();
                    if a != b {
                        return Err(DemBuilderError::ParseError(format!(
                            "{kind} records and meas_ids reference different measurements"
                        )));
                    }
                }
                existing_meas_ids = Some(from_records);
            }

            if let Some(existing) = existing_meas_ids {
                let mut a = existing;
                let mut b = tag_meas_ids;
                a.sort_unstable();
                b.sort_unstable();
                if a != b {
                    return Err(DemBuilderError::ParseError(format!(
                        "{kind} entry has 'records'/'meas_ids' alongside 'result_tags' but \
                             they reference different measurements (existing meas_ids {a:?}, \
                             result_tags resolve to meas_ids {b:?}); they are alternatives, \
                             not additive -- provide one, or make them redundant"
                    )));
                }
            } else {
                obj.insert(
                    "meas_ids".to_string(),
                    serde_json::Value::Array(
                        tag_meas_ids
                            .into_iter()
                            .map(serde_json::Value::from)
                            .collect(),
                    ),
                );
            }
        }
        serde_json::to_string(&value)
            .map_err(|e| DemBuilderError::ParseError(format!("failed to re-serialize JSON: {e}")))
    };

    Ok((
        rewrite(detectors_json, "Detector")?,
        rewrite(observables_json, "Observable")?,
    ))
}

// ============================================================================
// Error Type
// ============================================================================

/// Errors that can occur during DEM building.
#[derive(Debug, Clone)]
pub enum DemBuilderError {
    /// Invalid circuit definitions from the shared reader or DEM conversion.
    Definition(Box<DefinitionError>),
    /// Circuit gate whose action Pauli propagation cannot represent.
    UnsupportedGate(crate::fault_tolerance::propagator::UnsupportedGateError),
    /// JSON parsing error.
    ParseError(String),
    /// Invalid DEM builder configuration.
    ConfigurationError(String),
}

impl std::fmt::Display for DemBuilderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Definition(error) => write!(f, "DEM builder definitions: {error}"),
            Self::UnsupportedGate(error) => write!(f, "DEM builder {error}"),
            Self::ParseError(msg) => write!(f, "DEM builder parse error: {msg}"),
            Self::ConfigurationError(msg) => write!(f, "DEM builder configuration error: {msg}"),
        }
    }
}

impl From<DefinitionError> for DemBuilderError {
    fn from(error: DefinitionError) -> Self {
        Self::Definition(Box::new(error))
    }
}

impl std::error::Error for DemBuilderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Definition(error) => Some(error.as_ref()),
            Self::UnsupportedGate(error) => Some(error),
            Self::ParseError(_) | Self::ConfigurationError(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedicated_idle_noise_requires_idle_locations() {
        use super::super::types::IdleNoiseFamily;

        let map = DagFaultInfluenceMap::with_capacity(0);
        let zero = NoiseConfig::new(0.0, 0.0, 0.0, 0.0);
        let family = IdleNoiseFamily::new(0.01, BTreeMap::from([("Z".into(), 1.0)]));
        let mut thermal = zero.clone();
        thermal.t1 = Some(100.0);
        thermal.t2 = Some(100.0);
        // set_idle_rz currently installs no channel at theta = pi (a known gap
        // in its T2 surrogate, #1445), so only the recorded angle
        // marks the request.
        let legacy_rz = zero.clone().set_idle_rz(std::f64::consts::PI);
        assert!(!legacy_rz.uses_dedicated_idle_noise());
        let builder = DemBuilder::new(&map).with_noise_config(zero.clone());
        assert!(builder.build().is_ok());
        assert!(builder.try_build().is_ok());
        for noise in [
            zero.clone().set_idle(0.01),
            legacy_rz,
            zero.clone().set_idle_linear(family.clone()),
            zero.clone().set_idle_quadratic(family.clone()),
            zero.clone().set_idle_quadratic_sine(family),
            thermal,
        ] {
            for builder in [
                DemBuilder::new(&map).with_noise_config(noise.clone()),
                DemBuilder::new(&map).with_per_gate_noise(PerGateTypeNoise::from_base_noise(noise)),
            ] {
                for result in [builder.build(), builder.try_build()] {
                    let error = result.unwrap_err().to_string();
                    assert!(
                        error.contains("idle-noise parameters have no idle gates"),
                        "{error}"
                    );
                }
            }
        }
        // Per-gate Idle entries follow idle resolution: a gate-type entry
        // shadows the base model, a per-qubit entry covers only its qubit.
        let q0 = pecos_core::QubitId(0);
        let base_idle = PerGateTypeNoise::from_base_noise(zero.clone().set_idle(0.01));
        let no_base_idle = PerGateTypeNoise::from_base_noise(zero.clone());
        for (per_gate, rejected) in [
            (
                no_base_idle
                    .clone()
                    .with_1q_rates(GateType::Idle, [0.01, 0.0, 0.0]),
                true,
            ),
            (
                no_base_idle
                    .clone()
                    .with_1q_rates_for_qubit(GateType::Idle, q0, [0.0, 0.0, 0.01]),
                true,
            ),
            (
                base_idle
                    .clone()
                    .with_1q_rates_for_qubit(GateType::Idle, q0, [0.0; 3]),
                true,
            ),
            (base_idle.with_1q_rates(GateType::Idle, [0.0; 3]), false),
            (
                no_base_idle.with_1q_rates_for_qubit(GateType::Idle, q0, [0.0; 3]),
                false,
            ),
        ] {
            let builder = DemBuilder::new(&map).with_per_gate_noise(per_gate);
            for result in [builder.build(), builder.try_build()] {
                match (result, rejected) {
                    (Ok(_), false) => {}
                    (Err(error), true) => assert!(
                        error
                            .to_string()
                            .contains("idle-noise parameters have no idle gates"),
                        "{error}"
                    ),
                    (result, _) => panic!(
                        "expected rejected = {rejected}, got error {:?}",
                        result.err().map(|error| error.to_string())
                    ),
                }
            }
        }
        // Zero noise is a valid sweep endpoint, and an overridden scalar
        // configuration must not reject an otherwise noiseless per-gate model.
        let builder = DemBuilder::new(&map)
            .with_noise_config(zero.clone().set_idle(0.01))
            .with_per_gate_noise(PerGateTypeNoise::from_base_noise(zero));
        assert!(builder.build().is_ok());
        assert!(builder.try_build().is_ok());
    }

    #[test]
    fn dedicated_idle_noise_validates_existing_locations() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_core::{Gate, QubitId};
        use pecos_quantum::DagCircuit;

        let mut circuit = DagCircuit::new();
        circuit.add_gate_auto_wire(Gate::pz(&[QubitId(0)]));
        circuit.add_gate_auto_wire(Gate::idle(2.0, vec![QubitId(0)]));
        circuit.add_gate_auto_wire(Gate::mz(&[QubitId(0)]));
        let map = DagFaultAnalyzer::new(&circuit)
            .build_influence_map()
            .unwrap();
        let zero = NoiseConfig::new(0.0, 0.0, 0.0, 0.0);
        let builder = DemBuilder::new(&map).with_noise_config(zero.clone().set_idle(0.1));
        assert!(builder.build().is_ok());
        assert!(builder.try_build().is_ok());
        // Having an Idle does not bypass the existing probability validation.
        let builder = DemBuilder::new(&map).with_noise_config(zero.set_idle(1.0));
        assert!(builder.build().is_err());
        assert!(builder.try_build().is_err());
    }

    #[test]
    fn mx_crosstalk_replay_restores_x_eigenstate() {
        for prepared in [false, true] {
            let mut sim = SymbolicSparseStab::new(1);
            if prepared {
                sim.h(&[0]);
            }
            let gate = pecos_core::Gate::mx(&[0]);
            DemBuilder::apply_symbolic_gate_for_crosstalk_hidden_mz(&mut sim, 0, &gate).unwrap();
            DemBuilder::apply_symbolic_gate_for_crosstalk_hidden_mz(&mut sim, 1, &gate).unwrap();
            let history = sim.measurement_history();
            let first = history.get(0).unwrap();
            let second = history.get(1).unwrap();
            assert_eq!(first.is_deterministic, prepared);
            assert!(second.is_deterministic);
            assert_eq!(second.outcome, first.outcome);
            assert_eq!(second.flip, first.flip);
            if prepared {
                assert!(second.outcome.is_empty());
            } else {
                assert_eq!(second.outcome.iter().collect::<Vec<_>>(), [0]);
            }
        }
    }

    #[test]
    fn empty_annotation_support_rejects_explicit_sector_with_classes() {
        let mut circuit = pecos_quantum::TickCircuit::new();
        circuit.detector(&[]).unwrap();
        circuit.set_meta(
            "measurement_classes",
            pecos_quantum::Attribute::String("[]".into()),
        );
        let mut definitions =
            crate::fault_tolerance::circuit_definitions::definitions_from_tick_circuit(&circuit)
                .unwrap();
        definitions.detectors[0].fault_sector = Some("X".into());
        let map = DagFaultInfluenceMap::with_capacity(0);
        let builder = DemBuilder::new(&map)
            .with_circuit_definitions(definitions)
            .unwrap();
        for result in [builder.build(), builder.try_build()] {
            let error = result.unwrap_err().to_string();
            assert!(
                error.contains("D0") && error.contains('X') && error.contains("no common family"),
                "{error}"
            );
        }
    }

    #[test]
    fn map_only_records_are_bounded() {
        let mut map = DagFaultInfluenceMap::with_capacity(0);
        map.measurements = vec![(0, 0, 0), (1, 1, 0)];
        assert!(DemBuilder::new(&map).try_build().is_ok());
        for record in [-3, 2, 5] {
            let json = format!(r#"[{{"id":0,"records":[{record}]}}]"#);
            for builder in [
                DemBuilder::new(&map).with_detectors_json(&json).unwrap(),
                DemBuilder::new(&map).with_observables_json(&json).unwrap(),
            ] {
                let error = builder.try_build().unwrap_err().to_string();
                assert!(
                    error.contains(&format!("record offset {record}")),
                    "{error}"
                );
                assert!(error.contains("out of range"), "{error}");
            }
        }
        for record in [-2, -1, 0, 1] {
            let json = format!(r#"[{{"id":0,"records":[{record}]}}]"#);
            assert!(
                DemBuilder::new(&map)
                    .with_detectors_json(&json)
                    .unwrap()
                    .try_build()
                    .is_ok()
            );
            assert!(
                DemBuilder::new(&map)
                    .with_observables_json(&json)
                    .unwrap()
                    .try_build()
                    .is_ok()
            );
        }
    }

    #[test]
    fn map_only_redundancy_compares_stamped_positions() {
        let mut map = DagFaultInfluenceMap::with_capacity(0);
        map.measurements = vec![(0, 0, 0), (1, 1, 0)];
        map.meas_ids = vec![
            pecos_core::MeasId::from_raw(17),
            pecos_core::MeasId::from_raw(9),
        ];
        for json in [
            r#"[{"id":0,"records":[0],"meas_ids":[17]}]"#,
            r#"[{"id":0,"records":[-2],"meas_ids":[17]}]"#,
            r#"[{"id":0,"meas_ids":[17]}]"#,
            r#"[{"id":0,"records":[0,1,0],"meas_ids":[17,17,9]}]"#,
        ] {
            assert!(
                DemBuilder::new(&map)
                    .with_detectors_json(json)
                    .unwrap()
                    .try_build()
                    .is_ok(),
                "{json}"
            );
            assert!(
                DemBuilder::new(&map)
                    .with_observables_json(json)
                    .unwrap()
                    .try_build()
                    .is_ok(),
                "{json}"
            );
        }
        for json in [
            r#"[{"id":0,"records":[0],"meas_ids":[9]}]"#,
            r#"[{"id":0,"records":[0,0,1],"meas_ids":[17,9,9]}]"#,
        ] {
            for builder in [
                DemBuilder::new(&map).with_detectors_json(json).unwrap(),
                DemBuilder::new(&map).with_observables_json(json).unwrap(),
            ] {
                let error = builder.try_build().unwrap_err().to_string();
                assert!(error.contains("has both 'records' and 'meas_ids' but they reference different measurements"), "{error}");
            }
        }
        let error = DemBuilder::new(&map)
            .with_detectors_json(r#"[{"id":0,"meas_ids":[0]}]"#)
            .unwrap()
            .try_build()
            .unwrap_err()
            .to_string();
        assert!(error.contains("meas_id 0, which is not present"), "{error}");
    }

    #[test]
    fn map_only_redundancy_uses_map_positions() {
        let mut map = DagFaultInfluenceMap::with_capacity(0);
        map.measurements = vec![(0, 0, 0), (1, 1, 0)];
        // Record 1 names q1. Legacy id 1 names that position; stamp 9 names
        // it independently of the numeric record position.
        for stamped in [false, true] {
            if stamped {
                map.meas_ids = vec![
                    pecos_core::MeasId::from_raw(4),
                    pecos_core::MeasId::from_raw(9),
                ];
            }
            for (id, accepted) in [
                (if stamped { 9 } else { 1 }, true),
                (if stamped { 4 } else { 0 }, false),
            ] {
                let json = format!(r#"[{{"id":0,"records":[1],"meas_ids":[{id}]}}]"#);
                for builder in [
                    DemBuilder::new(&map).with_detectors_json(&json).unwrap(),
                    DemBuilder::new(&map).with_observables_json(&json).unwrap(),
                ] {
                    let result = builder.try_build();
                    if accepted {
                        assert!(result.is_ok(), "{json}, stamped={stamped}");
                    } else {
                        let error = result.unwrap_err().to_string();
                        assert!(error.contains("has both 'records' and 'meas_ids' but they reference different measurements"), "{error}");
                    }
                    if accepted {
                        assert_eq!(
                            builder.measurement_indices_from_refs(&[1], &[]).unwrap(),
                            [1]
                        );
                        assert_eq!(
                            builder.measurement_indices_from_refs(&[], &[id]).unwrap(),
                            [1]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sampler_json_records_are_bounded() {
        use super::super::{dem_sampler::SamplingEngineBuilder, sampler::DemSamplerBuilder};

        let mut map = DagFaultInfluenceMap::with_capacity(0);
        map.measurements = vec![(0, 0, 0), (1, 1, 0)];
        for record in [-3, -2, -1, 0, 1, 2, 5] {
            let json = format!(r#"[{{"id":0,"records":[{record}]}}]"#);
            let accepted = (-2..2).contains(&record);
            assert_eq!(
                DemSamplerBuilder::new(&map)
                    .with_detectors_json(&json)
                    .is_ok(),
                accepted
            );
            assert_eq!(
                DemSamplerBuilder::new(&map)
                    .with_observables_json(&json)
                    .is_ok(),
                accepted
            );
            assert_eq!(
                SamplingEngineBuilder::new(&map)
                    .with_detectors_json(&json)
                    .is_ok(),
                accepted
            );
            assert_eq!(
                SamplingEngineBuilder::new(&map)
                    .with_observables_json(&json)
                    .is_ok(),
                accepted
            );
        }
        // The sampler's empty-map escape hatch still treats records as opaque.
        let empty = DagFaultInfluenceMap::with_capacity(0);
        for json in ["[]", "", r#"[{"id":0,"records":[5,-99]}]"#] {
            assert!(
                DemSamplerBuilder::new(&empty)
                    .with_detectors_json(json)
                    .is_ok()
            );
            assert!(
                DemSamplerBuilder::new(&empty)
                    .with_observables_json(json)
                    .is_ok()
            );
            assert!(
                SamplingEngineBuilder::new(&empty)
                    .with_detectors_json(json)
                    .is_ok()
            );
            assert!(
                SamplingEngineBuilder::new(&empty)
                    .with_observables_json(json)
                    .is_ok()
            );
        }
        assert!(DemBuilder::new(&empty).try_build().is_ok());
        // try_build has no empty-map bypass; build remains the lax raw API.
        let builder = DemBuilder::new(&empty)
            .with_detectors_json(r#"[{"id":0,"records":[5]}]"#)
            .unwrap();
        assert!(builder.try_build().is_err());
        assert!(builder.build().is_ok());
    }

    #[test]
    fn exact_parity_rejects_missing_positions_and_history_entries() {
        use crate::fault_tolerance::influence_builder::InfluenceBuilder;

        let mut circuit = pecos_quantum::DagCircuit::new();
        circuit.pz(&[0]);
        circuit.mz(&[0]);
        let info = InfluenceBuilder::new(&circuit)
            .expect("supported circuit")
            .run_symbolic_simulation()
            .unwrap();
        // The first mapping has no node for position 0; the second names a
        // history entry beyond the sole measurement. Both must report errors.
        for mapping in [vec![], vec![1]] {
            assert!(matches!(
                measurement_parity_expression(&info.history, &mapping, &[0], "ideal"),
                Err(DemBuilderError::ConfigurationError(_))
            ));
        }
    }

    #[test]
    fn exact_reference_resolution_preserves_legacy_ids_and_multiplicity() {
        let mut map = DagFaultInfluenceMap::with_capacity(0);
        map.measurements = vec![(2, 0, 0), (3, 1, 0), (4, 0, 0)];
        let builder = DemBuilder::new(&map);
        // Records and legacy ids name map positions directly: q1, then the first
        // and second q0 measurements. Duplicate references remain duplicate
        // terms, for XOR cancellation downstream.
        assert_eq!(
            builder
                .measurement_indices_from_refs(&[1, 0, 2, 0], &[])
                .unwrap(),
            [1, 0, 2, 0]
        );
        assert_eq!(
            builder
                .measurement_indices_from_refs(&[], &[1, 0, 2, 0])
                .unwrap(),
            [1, 0, 2, 0]
        );
        // Positive record positions must retain the old identity mapping's bound.
        assert!(builder.measurement_indices_from_refs(&[3], &[]).is_err());
    }

    #[test]
    fn z_error_before_mx_produces_a_detector_mechanism() {
        use pecos_num::graph::Attribute;

        let mut circuit = pecos_quantum::TickCircuit::new();
        circuit.tick().px(&[0]);
        let measurement = circuit.tick().mx(&[0]);
        circuit
            .detector(&measurement)
            .expect("the MX reference belongs to the circuit");
        circuit.set_meta("num_measurements", Attribute::String("1".to_string()));
        circuit.set_meta(
            "detectors",
            Attribute::String(r#"[{"id":0,"meas_ids":[0]}]"#.to_string()),
        );
        circuit.set_meta("observables", Attribute::String("[]".to_string()));

        let dem = DemBuilder::try_from_tick_circuit(&circuit, 0.0, 0.0, 1.0, 0.0)
            .expect("a native MX circuit is supported by DEM construction");
        let (mechanisms, _) = dem.to_mechanisms();
        assert_eq!(mechanisms.len(), 1);
        assert_eq!(mechanisms[0].1, vec![0]);
        let observables = &mechanisms[0].2;
        assert!(
            observables.is_empty(),
            "expected no observables, got {observables:?}"
        );
    }

    #[test]
    fn test_from_circuit_tracks_tracked_pauli() {
        use pecos_core::pauli::X;
        use pecos_quantum::DagCircuit;

        let mut circuit = DagCircuit::new();
        circuit.pz(&[0]);
        circuit.h(&[0]);
        circuit.tracked_pauli_labeled("x_check", X(0));

        let dem = DemBuilder::from_circuit(&circuit, 0.03, 0.0, 0.0, 0.0).unwrap();

        assert_eq!(dem.num_dem_outputs(), 0);
        assert_eq!(dem.num_tracked_paulis(), 1);
        assert_eq!(dem.num_observables(), 0);
        assert_eq!(
            dem.tracked_paulis()[0].kind,
            Some(crate::fault_tolerance::DemOutputKind::TrackedPauli)
        );
        assert_eq!(dem.tracked_paulis()[0].label.as_deref(), Some("x_check"));
        assert_eq!(
            dem.tracked_paulis()[0]
                .pauli
                .as_ref()
                .unwrap()
                .to_sparse_str(),
            "+X0"
        );
        assert!(!dem.to_string().contains("logical_observable"));
        assert!(!dem.to_string().contains("TP0"));
        let pecos_text = dem.to_pecos_string();
        assert!(pecos_text.contains("TP0"));
        assert!(pecos_text.contains("pecos_tracked_pauli"));
    }

    #[test]
    fn test_tracked_pauli_and_observable_use_distinct_tracked_paulis() {
        use pecos_core::pauli::Z;
        use pecos_quantum::{Attribute, DagCircuit};

        let mut circuit = DagCircuit::new();
        circuit.pz(&[0]);
        circuit.tracked_pauli_labeled("z_check", Z(0));
        circuit.mz(&[0]);
        circuit.set_attr("num_measurements", Attribute::String("1".to_string()));
        circuit.set_attr(
            "observables",
            Attribute::String(r#"[{"id":0,"records":[-1]}]"#.to_string()),
        );

        let dem = DemBuilder::from_circuit(&circuit, 0.0, 0.0, 0.02, 0.03).unwrap();

        assert_eq!(dem.num_dem_outputs(), 1);
        assert_eq!(dem.num_tracked_paulis(), 1);
        assert_eq!(dem.num_observables(), 1);
        assert_eq!(
            dem.dem_outputs()[0].kind,
            Some(crate::fault_tolerance::DemOutputKind::Observable)
        );
        assert_eq!(dem.tracked_paulis()[0].label.as_deref(), Some("z_check"));
        let dem_str = dem.to_string();
        assert!(dem_str.contains("logical_observable L0"));
        assert!(!dem_str.contains("logical_observable L1"));
        assert!(!dem_str.contains("TP0"));
        let pecos_text = dem.to_pecos_string();
        assert!(pecos_text.contains("TP0"));
        assert!(pecos_text.contains("pecos_tracked_pauli"));
        let summaries = dem.contribution_effect_summaries();
        assert!(
            summaries
                .iter()
                .any(|summary| summary.effect.dem_outputs.as_slice() == [0]),
            "observable should remain L0"
        );
        assert!(
            summaries
                .iter()
                .any(|summary| summary.effect.tracked_paulis.as_slice() == [0]),
            "tracked Pauli should remain TP0"
        );
    }

    #[test]
    fn test_tick_dag_tick_dem_keeps_detector_observable_and_tracked_pauli_distinct() {
        use pecos_core::pauli::X;
        use pecos_quantum::{DagCircuit, TickCircuit};

        let mut circuit = TickCircuit::new();
        circuit.tick().pz(&[0, 1]);
        circuit.tick().h(&[0]);
        circuit.tracked_pauli_labeled("tracked_x0", X(0));
        circuit.tick().mz(&[0, 1]);
        circuit.set_meta(
            "num_measurements",
            pecos_quantum::Attribute::String(circuit.num_measurements().to_string()),
        );
        circuit
            .add_detector_metadata(&[-2], None, Some("D0"), Some(0), None)
            .unwrap();
        circuit
            .add_observable_metadata(&[-1], Some(0), Some("L0"), None)
            .unwrap();
        let round_tripped =
            TickCircuit::from(&DagCircuit::try_from(&circuit).expect("valid circuit"));
        let dem = DemBuilder::from_tick_circuit(&round_tripped, 0.03, 0.0, 0.02, 0.0).unwrap();

        assert_eq!(dem.num_detectors(), 1);
        assert_eq!(dem.num_observables(), 1);
        assert_eq!(dem.num_dem_outputs(), 1);
        assert_eq!(dem.dem_outputs()[0].id, 0);
        assert_eq!(dem.num_tracked_paulis(), 1);
        assert_eq!(dem.tracked_paulis()[0].id, 0);
        assert_eq!(dem.tracked_paulis()[0].label.as_deref(), Some("tracked_x0"));
        assert_eq!(
            dem.tracked_paulis()[0]
                .pauli
                .as_ref()
                .unwrap()
                .to_sparse_str(),
            "+X0"
        );

        let standard_text = dem.to_string();
        assert!(standard_text.contains("logical_observable L0"));
        assert!(!standard_text.contains("logical_observable L1"));
        assert!(!standard_text.contains("pecos_tracked_pauli"));

        let pecos_text = dem.to_pecos_string();
        assert!(pecos_text.contains("pecos_observable"));
        assert!(pecos_text.contains("pecos_tracked_pauli"));

        let summaries = dem.contribution_effect_summaries();
        assert!(
            summaries
                .iter()
                .any(|summary| summary.effect.detectors.as_slice() == [0]),
            "detector effects should survive Tick -> DAG -> Tick"
        );
        assert!(
            summaries
                .iter()
                .any(|summary| summary.effect.dem_outputs.as_slice() == [0]),
            "observable effects should remain in L0"
        );
    }

    #[test]
    fn test_circuit_observable_annotation_is_not_double_counted() {
        use pecos_quantum::DagCircuit;

        let mut circuit = DagCircuit::new();
        circuit.pz(&[0]);
        let meas = circuit.mz(&[0]);
        circuit
            .observable_labeled("obs0", &[meas[0]])
            .expect("refs are from this circuit");

        let dem = DemBuilder::from_circuit(&circuit, 0.0, 0.0, 1.0, 0.0).unwrap();

        assert_eq!(dem.num_dem_outputs(), 1);
        assert_eq!(dem.num_observables(), 1);
        assert_eq!(dem.dem_outputs().len(), 1);
        assert_eq!(dem.dem_outputs()[0].id, 0);
        assert_eq!(dem.dem_outputs()[0].records.as_slice(), &[-1]);
        assert_eq!(dem.dem_outputs()[0].label.as_deref(), Some("obs0"));

        let logical_observable_lines = dem
            .to_string()
            .lines()
            .filter(|line| *line == "logical_observable L0")
            .count();
        assert_eq!(logical_observable_lines, 1);

        let summaries = dem.contribution_effect_summaries();
        assert!(
            summaries
                .iter()
                .any(|summary| summary.effect.dem_outputs.as_slice() == [0]),
            "measurement fault should flip observable L0 once, not cancel"
        );
    }

    #[test]
    fn test_from_tick_circuit_tracks_face_gate_fault_sources() {
        use pecos_core::QubitId;
        use pecos_quantum::{Attribute, TickCircuit};

        for gate_type in [GateType::F, GateType::Fdg] {
            let mut circuit = TickCircuit::new();
            circuit.tick().pz(&[QubitId(0)]);
            match gate_type {
                GateType::F => {
                    circuit.tick().f(&[QubitId(0)]);
                }
                GateType::Fdg => {
                    circuit.tick().fdg(&[QubitId(0)]);
                }
                _ => unreachable!(),
            }
            circuit.tick().mz(&[QubitId(0)]);
            circuit.set_meta("num_measurements", Attribute::String("1".to_string()));
            circuit.set_meta(
                "detectors",
                Attribute::String(r#"[{"id":0,"records":[-1]}]"#.to_string()),
            );
            circuit.set_meta("observables", Attribute::String("[]".to_string()));

            let dem = DemBuilder::from_tick_circuit(&circuit, 0.03, 0.0, 0.0, 0.0).unwrap();
            let contributions = dem.contributions_for_effect(&[0], &[]);

            assert!(
                contributions
                    .iter()
                    .any(|contribution| contribution.source_gate_types.contains(&gate_type)),
                "DEM should include a tracked {gate_type:?} fault source"
            );
        }
    }

    #[test]
    fn test_fault_catalog_and_dem_cover_standard_clifford_gate_sources() {
        use crate::fault_tolerance::fault_sampler::{
            FaultCatalog, StochasticNoiseParams, build_fault_catalog,
        };
        use pecos_core::QubitId;
        use pecos_quantum::{Attribute, TickCircuit};
        use std::collections::BTreeMap;

        fn set_meta(circuit: &mut TickCircuit, num_measurements: usize, detectors: &str) {
            circuit.set_meta(
                "num_measurements",
                Attribute::String(num_measurements.to_string()),
            );
            circuit.set_meta("detectors", Attribute::String(detectors.to_string()));
            circuit.set_meta("observables", Attribute::String("[]".to_string()));
        }

        fn add_1q_gate(circuit: &mut TickCircuit, gate_type: GateType) {
            match gate_type {
                GateType::X => {
                    circuit.tick().x(&[QubitId(0)]);
                }
                GateType::Y => {
                    circuit.tick().y(&[QubitId(0)]);
                }
                GateType::Z => {
                    circuit.tick().z(&[QubitId(0)]);
                }
                GateType::H => {
                    circuit.tick().h(&[QubitId(0)]);
                }
                GateType::F => {
                    circuit.tick().f(&[QubitId(0)]);
                }
                GateType::Fdg => {
                    circuit.tick().fdg(&[QubitId(0)]);
                }
                GateType::SX => {
                    circuit.tick().sx(&[QubitId(0)]);
                }
                GateType::SXdg => {
                    circuit.tick().sxdg(&[QubitId(0)]);
                }
                GateType::SY => {
                    circuit.tick().sy(&[QubitId(0)]);
                }
                GateType::SYdg => {
                    circuit.tick().sydg(&[QubitId(0)]);
                }
                GateType::SZ => {
                    circuit.tick().sz(&[QubitId(0)]);
                }
                GateType::SZdg => {
                    circuit.tick().szdg(&[QubitId(0)]);
                }
                _ => panic!("not a 1q standard Clifford gate: {gate_type:?}"),
            }
        }

        fn add_2q_gate(circuit: &mut TickCircuit, gate_type: GateType) {
            let pair = &[(QubitId(0), QubitId(1))];
            match gate_type {
                GateType::CX => {
                    circuit.tick().cx(pair);
                }
                GateType::CY => {
                    circuit.tick().cy(pair);
                }
                GateType::CZ => {
                    circuit.tick().cz(pair);
                }
                GateType::SXX => {
                    circuit.tick().sxx(pair);
                }
                GateType::SXXdg => {
                    circuit.tick().sxxdg(pair);
                }
                GateType::SYY => {
                    circuit.tick().syy(pair);
                }
                GateType::SYYdg => {
                    circuit.tick().syydg(pair);
                }
                GateType::SZZ => {
                    circuit.tick().szz(pair);
                }
                GateType::SZZdg => {
                    circuit.tick().szzdg(pair);
                }
                GateType::SWAP => {
                    circuit.tick().swap(pair);
                }
                _ => panic!("not a 2q standard Clifford gate: {gate_type:?}"),
            }
        }

        fn dem_has_source(dem: &DetectorErrorModel, gate_type: GateType) -> bool {
            dem.contribution_render_records()
                .iter()
                .any(|record| record.contribution.source_gate_types.contains(&gate_type))
        }

        fn catalog_dem_channel_effect_probabilities(
            catalog: &FaultCatalog,
        ) -> BTreeMap<(Vec<u32>, Vec<u32>), f64> {
            let mut by_effect = BTreeMap::new();
            for location in &catalog.locations {
                if location.num_alternatives == 0 {
                    continue;
                }
                for fault in &location.faults {
                    if fault.affected_detectors.is_empty() && fault.affected_observables.is_empty()
                    {
                        continue;
                    }
                    let detectors: Vec<u32> = fault
                        .affected_detectors
                        .iter()
                        .map(|&det| u32::try_from(det).unwrap())
                        .collect();
                    let observables: Vec<u32> = fault
                        .affected_observables
                        .iter()
                        .map(|&obs| u32::try_from(obs).unwrap())
                        .collect();
                    *by_effect.entry((detectors, observables)).or_insert(0.0) +=
                        fault.absolute_probability;
                }
            }
            by_effect
        }

        fn dem_effect_probabilities(
            dem: &DetectorErrorModel,
        ) -> BTreeMap<(Vec<u32>, Vec<u32>), f64> {
            dem.contribution_effect_summaries()
                .into_iter()
                .filter(|summary| {
                    !summary.effect.detectors.is_empty() || !summary.effect.dem_outputs.is_empty()
                })
                .map(|summary| {
                    (
                        (
                            summary.effect.detectors.into_iter().collect(),
                            summary.effect.dem_outputs.into_iter().collect(),
                        ),
                        summary.total_probability,
                    )
                })
                .collect()
        }

        fn assert_catalog_dem_effects_match(
            catalog: &FaultCatalog,
            dem: &DetectorErrorModel,
            gate_type: GateType,
        ) {
            let catalog_probs = catalog_dem_channel_effect_probabilities(catalog);
            let dem_probs = dem_effect_probabilities(dem);
            assert_eq!(
                catalog_probs.keys().collect::<Vec<_>>(),
                dem_probs.keys().collect::<Vec<_>>(),
                "{gate_type:?} should produce the same non-empty effects in the fault catalog and DEM"
            );
        }

        for gate_type in [
            GateType::X,
            GateType::Y,
            GateType::Z,
            GateType::H,
            GateType::F,
            GateType::Fdg,
            GateType::SX,
            GateType::SXdg,
            GateType::SY,
            GateType::SYdg,
            GateType::SZ,
            GateType::SZdg,
        ] {
            let mut circuit = TickCircuit::new();
            circuit.tick().pz(&[QubitId(0)]);
            add_1q_gate(&mut circuit, gate_type);
            circuit.tick().mz(&[QubitId(0)]);
            set_meta(&mut circuit, 1, r#"[{"id":0,"records":[-1]}]"#);

            let catalog = build_fault_catalog(
                &circuit,
                &StochasticNoiseParams {
                    p1: 0.03,
                    p2: 0.0,
                    p_meas: 0.0,
                    p_prep: 0.0,
                },
            )
            .unwrap();
            let locations: Vec<_> = catalog
                .locations
                .iter()
                .filter(|location| location.gate_type == gate_type)
                .collect();
            assert_eq!(locations.len(), 1, "{gate_type:?}");
            assert_eq!(locations[0].faults.len(), 3, "{gate_type:?}");

            let dem = DemBuilder::from_tick_circuit(&circuit, 0.03, 0.0, 0.0, 0.0).unwrap();
            assert!(
                dem_has_source(&dem, gate_type),
                "DEM should track a source contribution for {gate_type:?}"
            );
            assert_catalog_dem_effects_match(&catalog, &dem, gate_type);
        }

        for gate_type in [
            GateType::CX,
            GateType::CY,
            GateType::CZ,
            GateType::SXX,
            GateType::SXXdg,
            GateType::SYY,
            GateType::SYYdg,
            GateType::SZZ,
            GateType::SZZdg,
            GateType::SWAP,
        ] {
            let mut circuit = TickCircuit::new();
            circuit.tick().pz(&[QubitId(0), QubitId(1)]);
            add_2q_gate(&mut circuit, gate_type);
            circuit.tick().mz(&[QubitId(0), QubitId(1)]);
            set_meta(
                &mut circuit,
                2,
                r#"[{"id":0,"records":[-2]},{"id":1,"records":[-1]}]"#,
            );

            let catalog = build_fault_catalog(
                &circuit,
                &StochasticNoiseParams {
                    p1: 0.0,
                    p2: 0.15,
                    p_meas: 0.0,
                    p_prep: 0.0,
                },
            )
            .unwrap();
            let locations: Vec<_> = catalog
                .locations
                .iter()
                .filter(|location| location.gate_type == gate_type)
                .collect();
            assert_eq!(locations.len(), 1, "{gate_type:?}");
            assert_eq!(locations[0].faults.len(), 15, "{gate_type:?}");

            let dem = DemBuilder::from_tick_circuit(&circuit, 0.0, 0.15, 0.0, 0.0).unwrap();
            assert!(
                dem_has_source(&dem, gate_type),
                "DEM should track a source contribution for {gate_type:?}"
            );
            assert_catalog_dem_effects_match(&catalog, &dem, gate_type);
        }
    }

    #[test]
    fn fault_sector_parser_and_sampler_validation() {
        use super::super::{dem_sampler::SamplingEngineBuilder, sampler::DemSamplerBuilder};
        let map = DagFaultInfluenceMap::with_capacity(0);
        for (field, expected) in [
            ("", None),
            (r#", "fault_sector": null"#, None),
            (r#", "fault_sector": "X""#, Some("X".to_string())),
            (r#", "fault_sector": "Z""#, Some("Z".to_string())),
            (r#", "fault_sector": "XX""#, Some("XX".to_string())),
            (r#", "fault_sector": "x""#, Some("x".to_string())),
            (
                r#", "fault_sector": "sector-3""#,
                Some("sector-3".to_string()),
            ),
        ] {
            let json = format!(r#"[{{"id":0,"records":[-1]{field}}}]"#);
            assert_eq!(
                parse_detectors_json(&json).unwrap()[0].fault_sector,
                expected
            );
            assert!(
                DemSamplerBuilder::new(&map)
                    .with_detectors_json(&json)
                    .is_ok()
            );
            assert!(
                SamplingEngineBuilder::new(&map)
                    .with_detectors_json(&json)
                    .is_ok()
            );
            assert!(parse_detector_record_vectors(&json, &map).is_ok());
        }
        for value in [r#""""#, "1", "[]", "{}", "true"] {
            let json = format!(r#"[{{"id":37,"records":[-1],"fault_sector":{value}}}]"#);
            let errors = [
                parse_detectors_json(&json).unwrap_err().to_string(),
                validate_sampler_json(&json, &map, true)
                    .unwrap_err()
                    .to_string(),
                parse_detector_record_vectors(&json, &map)
                    .unwrap_err()
                    .to_string(),
            ];
            for error in errors {
                assert!(error.contains("detector 37 fault_sector"), "{error}");
            }
            assert!(parse_observables_json(&json).is_ok());
        }
    }

    #[test]
    fn fault_sector_survives_guppy_result_tag_resolution() {
        let tags = std::collections::BTreeMap::from([("syndrome".into(), vec![Some(0)])]);
        let (detectors, _) = resolve_result_tags(
            r#"[{"id":0,"result_tags":["syndrome"],"fault_sector":"Z"}]"#,
            "[]",
            &tags,
            1,
            &[17],
            &[17],
        )
        .unwrap();
        let detector = &parse_detectors_json(&detectors).unwrap()[0];
        assert_eq!(detector.fault_sector, Some("Z".to_string()));
        assert_eq!(detector.meas_ids, vec![17]);
    }

    #[test]
    fn resolve_result_tags_rejects_measurement_count_mismatch() {
        let tags = std::collections::BTreeMap::from([("syndrome".into(), vec![Some(0)])]);
        for static_count in [0, 2] {
            let error = resolve_result_tags(
                r#"[{"id":0,"result_tags":["syndrome"]}]"#,
                "[]",
                &tags,
                static_count,
                &[17],
                &[17],
            )
            .unwrap_err();
            let expected = format!(
                "Cannot bind result_tags: the certified lowered program has \
                 {static_count} measurement(s) but the traced program emitted 1 measurement(s)."
            );
            assert!(
                matches!(error, DemBuilderError::ParseError(ref message) if *message == expected),
                "{error}"
            );
        }
    }

    #[test]
    fn test_parse_detectors_json() {
        let json = r#"[
            {"id": 0, "coords": [0.0, 0.0, 0.0], "records": [-1, -5]},
            {"detector_id": 1, "coords": [1.0, 0.0, 0.0], "records": [-2]}
        ]"#;

        let detectors = parse_detectors_json(json).unwrap();

        assert_eq!(detectors.len(), 2);
        assert_eq!(detectors[0].id, 0);
        assert_eq!(detectors[0].coords, Some(vec![0.0, 0.0, 0.0]));
        assert_eq!(detectors[0].records, vec![-1, -5]);
        let meas_ids = &detectors[0].meas_ids;
        assert!(
            meas_ids.is_empty(),
            "expected no measurement IDs, got {meas_ids:?}"
        );
        assert_eq!(detectors[1].id, 1);
        assert_eq!(detectors[1].records, vec![-2]);
    }

    #[test]
    fn parse_arbitrary_detector_coordinate_vectors() {
        for coords in [vec![], vec![1.0], vec![1.0, 2.0], vec![1.0, 2.0, 3.0, -1.0]] {
            let json = serde_json::json!([{"id": "D0", "records": [-1], "coords": coords}]);
            assert_eq!(
                parse_detectors_json(&json.to_string()).unwrap()[0].coords,
                Some(coords)
            );
        }
        for coords in [
            serde_json::json!(null),
            serde_json::json!("1,2"),
            serde_json::json!([true]),
            serde_json::json!(["1"]),
        ] {
            let json = serde_json::json!([{"id": 0, "records": [-1], "coords": coords}]);
            assert!(parse_detectors_json(&json.to_string()).is_err());
        }
    }

    #[test]
    fn test_parse_observables_json() {
        let json = r#"[{"observable_id": 0, "records": [-1, -3, -5]}]"#;

        let observables = parse_observables_json(json).unwrap();

        assert_eq!(observables.len(), 1);
        assert_eq!(observables[0].id, 0);
        assert_eq!(observables[0].records, vec![-1, -3, -5]);
        let meas_ids = &observables[0].meas_ids;
        assert!(
            meas_ids.is_empty(),
            "expected no measurement IDs, got {meas_ids:?}"
        );
    }

    #[test]
    fn test_parse_json_accepts_meas_ids() {
        let detectors = parse_detectors_json(r#"[{"id": 0, "meas_ids": [0, 2]}]"#).unwrap();
        assert_eq!(detectors[0].records, Vec::<i32>::new());
        assert_eq!(detectors[0].meas_ids, vec![0, 2]);

        let observables =
            parse_observables_json(r#"[{"observable_id": 1, "meas_ids": [3]}]"#).unwrap();
        assert_eq!(observables[0].records, Vec::<i32>::new());
        assert_eq!(observables[0].meas_ids, vec![3]);
    }

    #[test]
    fn test_dem_builder_accepts_observables_json_alias() {
        let influence_map = DagFaultInfluenceMap::with_capacity(0);
        let dem = DemBuilder::new(&influence_map)
            .with_observables_json(r#"[{"id": 0, "records": [-1, -3]}]"#)
            .unwrap()
            .build()
            .unwrap();

        assert_eq!(dem.num_dem_outputs(), 1);
        assert_eq!(dem.num_observables(), 1);
        assert_eq!(dem.num_tracked_paulis(), 0);
        assert_eq!(dem.dem_outputs()[0].records.as_slice(), &[-1, -3]);
    }

    #[test]
    fn test_dem_builder_resolves_meas_ids_when_records_are_absent() {
        let influence_map = DagFaultInfluenceMap::with_capacity(0);
        let dem = DemBuilder::new(&influence_map)
            .with_detectors_json(r#"[{"id": 0, "meas_ids": [0, 2]}]"#)
            .unwrap()
            .with_observables_json(r#"[{"id": 0, "meas_ids": [1]}]"#)
            .unwrap()
            .with_num_measurements(3)
            .build()
            .unwrap();

        assert_eq!(dem.detectors[0].records.as_slice(), &[-3, -1]);
        assert_eq!(dem.dem_outputs()[0].records.as_slice(), &[-2]);
    }

    #[test]
    fn test_try_build_rejects_out_of_range_record_and_meas_id() {
        let influence_map = DagFaultInfluenceMap::with_capacity(0);

        let bad_record = DemBuilder::new(&influence_map)
            .with_detectors_json(r#"[{"id": 0, "records": [-2]}]"#)
            .unwrap()
            .with_num_measurements(1)
            .try_build();
        assert!(
            bad_record.is_err(),
            "out-of-range record must fail try_build"
        );

        let bad_meas_id = DemBuilder::new(&influence_map)
            .with_detectors_json(r#"[{"id": 0, "meas_ids": [999]}]"#)
            .unwrap()
            .with_num_measurements(1)
            .try_build();
        assert!(
            bad_meas_id.is_err(),
            "out-of-range meas_id must fail try_build"
        );

        // The infallible `build` stays lax for the decoupled/raw case so
        // existing pass-through callers are unaffected.
        let _ = DemBuilder::new(&influence_map)
            .with_observables_json(r#"[{"id": 0, "records": [-1, -3]}]"#)
            .unwrap()
            .build()
            .unwrap();

        // Empty influence map keeps the escape hatch: a declared count with
        // no real measurements is allowed (opaque pass-through coordinates).
        assert!(
            DemBuilder::new(&influence_map)
                .with_detectors_json(r#"[{"id": 0, "meas_ids": [0, 2]}]"#)
                .unwrap()
                .with_num_measurements(3)
                .try_build()
                .is_ok(),
            "empty influence map must keep the declarative-count escape hatch"
        );
    }

    #[test]
    fn test_try_build_rejects_exact_branch_replay_without_provider() {
        use crate::fault_tolerance::dem_builder::PauliWeights;
        use pecos_core::pauli::Z;

        let influence_map = DagFaultInfluenceMap::with_capacity(0);
        let noise = NoiseConfig::new(0.0, 0.01, 0.0, 0.0)
            .set_p2_weights(PauliWeights::with_replacement([], [(Z(0) & Z(1), 1.0)]))
            .set_p2_replacement_approximation(ReplacementBranchApproximation::ExactBranchReplay);

        let err = DemBuilder::new(&influence_map)
            .with_noise_config(noise)
            .try_build()
            .expect_err("exact branch replay must fail loud without an exact provider");

        assert!(matches!(err, DemBuilderError::ConfigurationError(_)));
        assert!(
            err.to_string()
                .contains("circuit-aware exact branch provider"),
            "unexpected error: {err}",
        );
    }

    #[test]
    fn test_from_circuit_exact_branch_replay_emits_omitted_gate_effect() {
        use crate::fault_tolerance::dem_builder::PauliWeights;
        use pecos_core::PauliString;
        use pecos_quantum::{Attribute, DagCircuit};

        let mut circuit = DagCircuit::new();
        circuit.pz(&[0, 1]);
        circuit.x(&[0]);
        circuit.cx(&[(0, 1)]);
        circuit.mz(&[1]);
        circuit.set_attr("num_measurements", Attribute::String("1".to_string()));
        circuit.set_attr(
            "detectors",
            Attribute::String(r#"[{"id":0,"records":[-1]}]"#.to_string()),
        );

        let noise = NoiseConfig::new(0.0, 0.01, 0.0, 0.0)
            .set_p2_weights(PauliWeights::with_replacement(
                [],
                [(PauliString::identity(), 1.0)],
            ))
            .set_p2_replacement_approximation(ReplacementBranchApproximation::ExactBranchReplay);

        let dem = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect("exact branch replay should emit representable branch effects");

        let contributions = dem.contributions_for_effect(&[0], &[]);
        assert_eq!(
            contributions.len(),
            1,
            "all effects:\n{}",
            dem.all_contribution_effects()
        );
        assert!((contributions[0].probability - 0.01).abs() < 1.0e-12);
        assert!(contributions[0].replacement_branch);
        assert_eq!(
            contributions[0].direct_source_family,
            Some(DirectSourceFamily::TwoLocationExactReplacementBranch)
        );
        assert!(
            contributions[0]
                .paulis
                .iter()
                .all(|pauli| *pauli == Pauli::I),
            "omission-only replacement branch should be recorded as an identity replacement"
        );
        let (base_effect, branch_pauli_effect) = contributions[0]
            .direct_component_effects()
            .expect("exact branch replay should preserve base/branch components");
        assert_eq!(
            base_effect.xor(&branch_pauli_effect),
            contributions[0].effect
        );
        assert_eq!(base_effect.detectors.as_slice(), &[0]);
        assert!(branch_pauli_effect.is_empty());
    }

    fn single_qubit_local_crosstalk_circuit(pre_payload_h: bool) -> pecos_quantum::DagCircuit {
        use pecos_core::{Gate, QubitId};
        use pecos_quantum::{Attribute, DagCircuit};

        let mut circuit = DagCircuit::new();
        circuit.add_gate_auto_wire(Gate::pz(&[QubitId(0)]));
        if pre_payload_h {
            circuit.add_gate_auto_wire(Gate::h(&[QubitId(0)]));
        }
        circuit.add_gate_auto_wire(Gate::meas_crosstalk_local_payload(&[QubitId(0)]));
        circuit.add_gate_auto_wire(Gate::mz(&[QubitId(0)]));
        circuit.set_attr("num_measurements", Attribute::String("1".to_string()));
        circuit.set_attr(
            "detectors",
            Attribute::String(r#"[{"id":0,"records":[-1]}]"#.to_string()),
        );
        circuit
    }

    fn single_qubit_no_crosstalk_payload_circuit() -> pecos_quantum::DagCircuit {
        use pecos_core::{Gate, QubitId};
        use pecos_quantum::{Attribute, DagCircuit};

        let mut circuit = DagCircuit::new();
        circuit.add_gate_auto_wire(Gate::pz(&[QubitId(0)]));
        circuit.add_gate_auto_wire(Gate::mz(&[QubitId(0)]));
        circuit.set_attr("num_measurements", Attribute::String("1".to_string()));
        circuit.set_attr(
            "detectors",
            Attribute::String(r#"[{"id":0,"records":[-1]}]"#.to_string()),
        );
        circuit
    }

    fn two_qubit_global_crosstalk_circuit() -> pecos_quantum::DagCircuit {
        use pecos_core::{Gate, QubitId};
        use pecos_quantum::{Attribute, DagCircuit};

        let mut circuit = DagCircuit::new();
        circuit.add_gate_auto_wire(Gate::pz(&[QubitId(0)]));
        circuit.add_gate_auto_wire(Gate::pz(&[QubitId(1)]));
        circuit.add_gate_auto_wire(Gate::meas_crosstalk_global_payload(&[QubitId(0)]));
        circuit.add_gate_auto_wire(Gate::mz(&[QubitId(1)]));
        circuit.set_attr("num_measurements", Attribute::String("1".to_string()));
        circuit.set_attr(
            "detectors",
            Attribute::String(r#"[{"id":0,"records":[-1]}]"#.to_string()),
        );
        circuit
    }

    fn two_qubit_global_crosstalk_random_victim_circuit() -> pecos_quantum::DagCircuit {
        use pecos_core::{Gate, QubitId};
        use pecos_quantum::{Attribute, DagCircuit};

        let mut circuit = DagCircuit::new();
        circuit.add_gate_auto_wire(Gate::pz(&[QubitId(0)]));
        circuit.add_gate_auto_wire(Gate::pz(&[QubitId(1)]));
        circuit.add_gate_auto_wire(Gate::h(&[QubitId(1)]));
        circuit.add_gate_auto_wire(Gate::meas_crosstalk_global_payload(&[QubitId(0)]));
        circuit.add_gate_auto_wire(Gate::mz(&[QubitId(1)]));
        circuit.set_attr("num_measurements", Attribute::String("1".to_string()));
        circuit.set_attr(
            "detectors",
            Attribute::String(r#"[{"id":0,"records":[-1]}]"#.to_string()),
        );
        circuit
    }

    #[test]
    fn crosstalk_hidden_measurement_replay_lowers_rotations() {
        use crate::fault_tolerance::dem_builder::MeasurementCrosstalkTransitionModel;
        use pecos_core::{Angle64, Gate};
        let dem = |gates: &[Gate], inverse: &[Gate], victim| {
            let mut circuit = pecos_quantum::DagCircuit::new();
            circuit.pz(&[0, 1]);
            circuit.h(&[0, 1]);
            for gate in gates.iter().chain(inverse) {
                circuit.add_gate_auto_wire(gate.clone());
            }
            circuit.h(&[0, 1]);
            circuit.add_gate_auto_wire(Gate::meas_crosstalk_local_payload(&[victim]));
            circuit.mz(&[victim]);
            circuit.set_attr(
                "detectors",
                pecos_quantum::Attribute::String(r#"[{"id":0,"records":[-1]}]"#.to_string()),
            );
            let noise = NoiseConfig::new(0.0, 0.0, 0.0, 0.0)
                .set_measurement_crosstalk_local_rate(0.25)
                .set_measurement_crosstalk_transition_model(
                    MeasurementCrosstalkTransitionModel::bit_flip(0.4, 0.2),
                )
                .set_measurement_crosstalk_dem_mode(
                    MeasurementCrosstalkDemMode::ExactDeterministic,
                );
            let dem = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
                .unwrap()
                .to_string();
            assert!(dem.contains("error("));
            dem
        };
        for victim in [0, 1] {
            for (angle, named, inverse) in [
                (
                    Angle64::QUARTER_TURN,
                    vec![Gate::szz(&[(0, 1)])],
                    vec![Gate::szzdg(&[(0, 1)])],
                ),
                (
                    Angle64::HALF_TURN,
                    vec![Gate::z(&[0, 1])],
                    vec![Gate::z(&[0, 1])],
                ),
                (Angle64::ZERO, vec![], vec![]),
            ] {
                assert_eq!(
                    dem(&[Gate::rzz(angle, &[(0, 1)])], &inverse, victim),
                    dem(&named, &inverse, victim),
                    "angle {angle}, victim {victim}"
                );
            }
        }
    }

    #[test]
    fn crosstalk_unsupported_rotation_diagnostic_preserves_angles() {
        let mut sim = SymbolicSparseStab::new(1);
        let gate = pecos_core::Gate::rz(pecos_core::Angle64::from_turn_ratio(1, 8), &[0]);
        let error = DemBuilder::apply_symbolic_gate_for_crosstalk_hidden_mz(&mut sim, 0, &gate)
            .unwrap_err();
        assert!(error.to_string().contains("RZ(0.125000 turns)"));
    }

    #[test]
    fn test_exact_deterministic_local_measurement_crosstalk_emits_dem_source() {
        use crate::fault_tolerance::dem_builder::MeasurementCrosstalkTransitionModel;

        let circuit = single_qubit_local_crosstalk_circuit(false);
        let noise = NoiseConfig::new(0.0, 0.0, 0.0, 0.0)
            .set_measurement_crosstalk_local_rate(0.25)
            .set_measurement_crosstalk_transition_model(
                MeasurementCrosstalkTransitionModel::bit_flip(0.4, 0.0),
            )
            .set_measurement_crosstalk_dem_mode(MeasurementCrosstalkDemMode::ExactDeterministic);

        let dem = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect("deterministic local measurement crosstalk should be representable");

        let contributions = dem.contributions_for_effect(&[0], &[]);
        assert_eq!(
            contributions.len(),
            1,
            "all effects:\n{}",
            dem.all_contribution_effects()
        );
        assert!((contributions[0].probability - 0.1).abs() < 1.0e-12);
        assert_eq!(
            contributions[0].direct_source_family,
            Some(DirectSourceFamily::MeasurementCrosstalk)
        );
        assert_eq!(
            contributions[0].source_gate_types.as_slice(),
            &[GateType::MeasCrosstalkLocalPayload]
        );
        assert_eq!(contributions[0].paulis.as_slice(), &[Pauli::X]);
    }

    #[test]
    fn test_exact_deterministic_global_measurement_crosstalk_emits_victim_dem_source() {
        use crate::fault_tolerance::dem_builder::MeasurementCrosstalkTransitionModel;

        let circuit = two_qubit_global_crosstalk_circuit();
        let noise = NoiseConfig::new(0.0, 0.0, 0.0, 0.0)
            .set_measurement_crosstalk_global_rate(0.25)
            .set_measurement_crosstalk_transition_model(
                MeasurementCrosstalkTransitionModel::bit_flip(0.4, 0.0),
            )
            .set_measurement_crosstalk_dem_mode(MeasurementCrosstalkDemMode::ExactDeterministic);

        let dem = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect("deterministic global measurement crosstalk should be representable");

        let contributions = dem.contributions_for_effect(&[0], &[]);
        assert_eq!(
            contributions.len(),
            1,
            "all effects:\n{}",
            dem.all_contribution_effects()
        );
        assert!((contributions[0].probability - 0.1).abs() < 1.0e-12);
        assert_eq!(
            contributions[0].direct_source_family,
            Some(DirectSourceFamily::MeasurementCrosstalk)
        );
        assert_eq!(
            contributions[0].source_gate_types.as_slice(),
            &[GateType::MeasCrosstalkGlobalPayload]
        );
        assert_eq!(contributions[0].paulis.as_slice(), &[Pauli::X]);
    }

    #[test]
    fn test_exact_deterministic_local_measurement_crosstalk_requires_payloads() {
        use crate::fault_tolerance::dem_builder::MeasurementCrosstalkTransitionModel;

        let circuit = single_qubit_no_crosstalk_payload_circuit();
        let noise = NoiseConfig::new(0.0, 0.0, 0.0, 0.0)
            .set_measurement_crosstalk_local_rate(0.25)
            .set_measurement_crosstalk_transition_model(
                MeasurementCrosstalkTransitionModel::bit_flip(0.4, 0.0),
            )
            .set_measurement_crosstalk_dem_mode(MeasurementCrosstalkDemMode::ExactDeterministic);

        let err = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect_err("positive local crosstalk rate without payloads must fail loudly");

        assert!(matches!(err, DemBuilderError::ConfigurationError(_)));
        assert!(
            err.to_string()
                .contains("no MeasCrosstalkLocalPayload locations"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_exact_deterministic_global_measurement_crosstalk_requires_payloads() {
        use crate::fault_tolerance::dem_builder::MeasurementCrosstalkTransitionModel;

        let circuit = single_qubit_no_crosstalk_payload_circuit();
        let noise = NoiseConfig::new(0.0, 0.0, 0.0, 0.0)
            .set_measurement_crosstalk_global_rate(0.25)
            .set_measurement_crosstalk_transition_model(
                MeasurementCrosstalkTransitionModel::bit_flip(0.4, 0.0),
            )
            .set_measurement_crosstalk_dem_mode(MeasurementCrosstalkDemMode::ExactDeterministic);

        let err = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect_err("positive global crosstalk rate without payloads must fail loudly");

        assert!(matches!(err, DemBuilderError::ConfigurationError(_)));
        assert!(
            err.to_string()
                .contains("no MeasCrosstalkGlobalPayload locations"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_exact_deterministic_local_measurement_crosstalk_identity_transition_is_empty() {
        use crate::fault_tolerance::dem_builder::MeasurementCrosstalkTransitionModel;

        let circuit = single_qubit_local_crosstalk_circuit(false);
        let noise = NoiseConfig::new(0.0, 0.0, 0.0, 0.0)
            .set_measurement_crosstalk_local_rate(0.25)
            .set_measurement_crosstalk_transition_model(
                MeasurementCrosstalkTransitionModel::bit_flip(0.0, 0.0),
            )
            .set_measurement_crosstalk_dem_mode(MeasurementCrosstalkDemMode::ExactDeterministic);

        let dem = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect("identity local measurement crosstalk should be representable");

        assert_eq!(dem.num_contributions(), 0);
    }

    #[test]
    fn test_exact_deterministic_local_measurement_crosstalk_rejects_hidden_randomness() {
        use crate::fault_tolerance::dem_builder::MeasurementCrosstalkTransitionModel;

        let circuit = single_qubit_local_crosstalk_circuit(true);
        let noise = NoiseConfig::new(0.0, 0.0, 0.0, 0.0)
            .set_measurement_crosstalk_local_rate(0.25)
            .set_measurement_crosstalk_transition_model(
                MeasurementCrosstalkTransitionModel::bit_flip(0.4, 0.0),
            )
            .set_measurement_crosstalk_dem_mode(MeasurementCrosstalkDemMode::ExactDeterministic);

        let err = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect_err("nondeterministic hidden measurement must fail loudly");

        assert!(matches!(err, DemBuilderError::ConfigurationError(_)));
        assert!(
            err.to_string()
                .contains("state-independent hidden MZ result"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn crosstalk_hidden_replay_supports_leaked_measurements() {
        for flavor in [
            pecos_core::gate_type::GateType::MeasureZLeaked,
            pecos_core::gate_type::GateType::MeasureZLost,
            pecos_core::gate_type::GateType::MeasureZLeakedLost,
        ] {
            let mut sim = SymbolicSparseStab::new(2);
            sim.h(&[0]).cx(&[(0, 1)]);
            DemBuilder::apply_symbolic_gate_for_crosstalk_hidden_mz(
                &mut sim,
                0,
                &pecos_core::Gate::simple(flavor, vec![0.into()]),
            )
            .unwrap();
            assert_eq!(sim.measurement_count(), 0);
            let results = sim.mz(&[1, 0]);
            assert!(!results[0].is_deterministic);
            assert!(results[1].is_deterministic);
            assert_eq!(results[1].outcome, pecos_core::BitSet::single(0));

            // Skipping the collapse would let the two H gates cancel.
            let mut sim = SymbolicSparseStab::new(1);
            sim.h(&[0]);
            DemBuilder::apply_symbolic_gate_for_crosstalk_hidden_mz(
                &mut sim,
                0,
                &pecos_core::Gate::simple(flavor, vec![0.into()]),
            )
            .unwrap();
            sim.h(&[0]);
            assert!(!sim.mz(&[0])[0].is_deterministic);
        }
    }

    #[test]
    fn exact_crosstalk_rejects_randomness_from_entangled_reset() {
        use crate::fault_tolerance::dem_builder::MeasurementCrosstalkTransitionModel;

        let mut circuit = pecos_quantum::DagCircuit::new();
        circuit.pz(&[0, 1]);
        circuit.h(&[0]);
        circuit.cx(&[(0, 1)]);
        circuit.pz(&[0]);
        circuit.add_gate_auto_wire(pecos_core::Gate::meas_crosstalk_local_payload(&[1]));
        circuit.mz(&[1]);
        let noise = NoiseConfig::new(0.0, 0.0, 0.0, 0.0)
            .set_measurement_crosstalk_local_rate(0.25)
            .set_measurement_crosstalk_transition_model(
                MeasurementCrosstalkTransitionModel::bit_flip(0.4, 0.0),
            )
            .set_measurement_crosstalk_dem_mode(MeasurementCrosstalkDemMode::ExactDeterministic);
        let err = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise).unwrap_err();
        assert!(matches!(err, DemBuilderError::ConfigurationError(_)));
        assert!(
            err.to_string()
                .contains("state-independent hidden MZ result"),
            "{err}"
        );
    }

    #[test]
    fn test_averaged_global_measurement_crosstalk_accepts_hidden_randomness() {
        use crate::fault_tolerance::dem_builder::MeasurementCrosstalkTransitionModel;

        let circuit = two_qubit_global_crosstalk_random_victim_circuit();
        let noise = NoiseConfig::new(0.0, 0.0, 0.0, 0.0)
            .set_measurement_crosstalk_global_rate(0.25)
            .set_measurement_crosstalk_transition_model(MeasurementCrosstalkTransitionModel {
                p_0_to_1: 0.4,
                p_0_to_leak: 0.2,
                p_1_to_0: 0.0,
                p_1_to_leak: 0.0,
            })
            .set_measurement_crosstalk_dem_mode(
                MeasurementCrosstalkDemMode::AveragedHiddenLeakageAsDepolarizing,
            );

        let dem = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect("averaged global leak2depolar crosstalk should handle random hidden MZ");

        let contributions = dem.contributions_for_effect(&[0], &[]);
        assert_eq!(
            contributions.len(),
            2,
            "all effects:\n{}",
            dem.all_contribution_effects()
        );
        assert!(contributions.iter().any(|contribution| {
            contribution.paulis.as_slice() == [Pauli::X]
                && (contribution.probability - 0.05625).abs() < 1.0e-12
        }));
        assert!(contributions.iter().any(|contribution| {
            contribution.paulis.as_slice() == [Pauli::Y]
                && (contribution.probability - 0.00625).abs() < 1.0e-12
        }));
        assert!(contributions.iter().all(|contribution| {
            contribution.direct_source_family == Some(DirectSourceFamily::MeasurementCrosstalk)
                && contribution.source_gate_types.as_slice()
                    == [GateType::MeasCrosstalkGlobalPayload]
        }));
    }

    #[test]
    fn test_exact_deterministic_local_measurement_crosstalk_rejects_leakage() {
        use crate::fault_tolerance::dem_builder::MeasurementCrosstalkTransitionModel;

        let circuit = single_qubit_local_crosstalk_circuit(false);
        let noise = NoiseConfig::new(0.0, 0.0, 0.0, 0.0)
            .set_measurement_crosstalk_local_rate(0.25)
            .set_measurement_crosstalk_transition_model(MeasurementCrosstalkTransitionModel {
                p_0_to_1: 0.4,
                p_0_to_leak: 0.2,
                p_1_to_0: 0.0,
                p_1_to_leak: 0.0,
            })
            .set_measurement_crosstalk_dem_mode(MeasurementCrosstalkDemMode::ExactDeterministic);

        let err = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect_err("plain exact deterministic crosstalk should reject leakage");

        assert!(matches!(err, DemBuilderError::ConfigurationError(_)));
        assert!(
            err.to_string().contains("leakage transitions"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_exact_deterministic_local_measurement_crosstalk_leakage_as_depolarizing() {
        use crate::fault_tolerance::dem_builder::MeasurementCrosstalkTransitionModel;

        let circuit = single_qubit_local_crosstalk_circuit(false);
        let noise = NoiseConfig::new(0.0, 0.0, 0.0, 0.0)
            .set_measurement_crosstalk_local_rate(0.25)
            .set_measurement_crosstalk_transition_model(MeasurementCrosstalkTransitionModel {
                p_0_to_1: 0.4,
                p_0_to_leak: 0.2,
                p_1_to_0: 0.0,
                p_1_to_leak: 0.0,
            })
            .set_measurement_crosstalk_dem_mode(
                MeasurementCrosstalkDemMode::ExactDeterministicLeakageAsDepolarizing,
            );

        let dem = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect("deterministic leak2depolar local crosstalk should be representable");

        let contributions = dem.contributions_for_effect(&[0], &[]);
        assert_eq!(contributions.len(), 2);
        let total_probability: f64 = contributions
            .iter()
            .map(|contribution| contribution.probability)
            .sum();
        assert!((total_probability - 0.125).abs() < 1.0e-12);
        assert!(contributions.iter().any(|contribution| {
            contribution.paulis.as_slice() == [Pauli::X]
                && (contribution.probability - 0.1125).abs() < 1.0e-12
        }));
        assert!(contributions.iter().any(|contribution| {
            contribution.paulis.as_slice() == [Pauli::Y]
                && (contribution.probability - 0.0125).abs() < 1.0e-12
        }));
        assert!(contributions.iter().all(|contribution| {
            contribution.source_gate_types.as_slice() == [GateType::MeasCrosstalkLocalPayload]
        }));
    }

    #[test]
    fn test_from_circuit_exact_branch_replay_skips_empty_replacement_effect() {
        use crate::fault_tolerance::dem_builder::PauliWeights;
        use pecos_core::pauli::X;
        use pecos_quantum::{Attribute, DagCircuit};

        let mut circuit = DagCircuit::new();
        circuit.pz(&[0, 1]);
        circuit.x(&[0]);
        circuit.cx(&[(0, 1)]);
        circuit.mz(&[1]);
        circuit.set_attr("num_measurements", Attribute::String("1".to_string()));
        circuit.set_attr(
            "detectors",
            Attribute::String(r#"[{"id":0,"records":[-1]}]"#.to_string()),
        );

        let noise = NoiseConfig::new(0.0, 0.01, 0.0, 0.0)
            .set_p2_weights(PauliWeights::with_replacement([], [(X(1), 1.0)]))
            .set_p2_replacement_approximation(ReplacementBranchApproximation::ExactBranchReplay);

        let dem = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect("exact branch replay should allow empty representable effects");

        assert_eq!(dem.num_contributions(), 0);
    }

    #[test]
    fn test_from_circuit_exact_branch_replay_rejects_dependency_changing_branch() {
        use crate::fault_tolerance::dem_builder::PauliWeights;
        use pecos_core::PauliString;
        use pecos_quantum::{Attribute, DagCircuit};

        let mut circuit = DagCircuit::new();
        circuit.pz(&[0, 1]);
        circuit.h(&[0]);
        circuit.cx(&[(0, 1)]);
        circuit.mz(&[1]);
        circuit.set_attr("num_measurements", Attribute::String("1".to_string()));
        circuit.set_attr(
            "detectors",
            Attribute::String(r#"[{"id":0,"records":[-1]}]"#.to_string()),
        );

        let noise = NoiseConfig::new(0.0, 0.01, 0.0, 0.0)
            .set_p2_weights(PauliWeights::with_replacement(
                [],
                [(PauliString::identity(), 1.0)],
            ))
            .set_p2_replacement_approximation(ReplacementBranchApproximation::ExactBranchReplay);

        let err = DemBuilder::try_from_circuit_with_noise_config(&circuit, noise)
            .expect_err("dependency-changing replacement branches must stay fail-loud");

        assert!(
            err.to_string().contains("not representable"),
            "unexpected error: {err}",
        );
    }

    #[test]
    fn test_circuit_with_omitted_two_qubit_gate_preserves_wiring() {
        use pecos_core::{Gate, QubitId};
        use pecos_quantum::DagCircuit;

        let mut circuit = DagCircuit::new();
        let prep0 = circuit.add_gate_auto_wire(Gate::pz(&[QubitId(0)]));
        let prep1 = circuit.add_gate_auto_wire(Gate::pz(&[QubitId(1)]));
        let entangler = circuit.add_gate_auto_wire(Gate::szz(&[(QubitId(0), QubitId(1))]));
        let meas0 = circuit.add_gate_auto_wire(Gate::mz(&[QubitId(0)]));
        let meas1 = circuit.add_gate_auto_wire(Gate::mz(&[QubitId(1)]));

        let branch = circuit_with_omitted_two_qubit_gate(&circuit, entangler)
            .expect("two-qubit entangler can be omitted");

        assert_eq!(circuit.gate(entangler).unwrap().gate_type, GateType::SZZ);
        let replacement = branch.gate(entangler).unwrap();
        assert_eq!(replacement.gate_type, GateType::I);
        assert_eq!(replacement.qubits.as_slice(), &[QubitId(0), QubitId(1)]);

        assert_eq!(
            branch.predecessor_on_qubit(entangler, QubitId(0)),
            Some(prep0)
        );
        assert_eq!(
            branch.predecessor_on_qubit(entangler, QubitId(1)),
            Some(prep1)
        );
        assert_eq!(
            branch.successor_on_qubit(entangler, QubitId(0)),
            Some(meas0)
        );
        assert_eq!(
            branch.successor_on_qubit(entangler, QubitId(1)),
            Some(meas1)
        );
        assert_eq!(branch.topological_order(), circuit.topological_order());
    }

    #[test]
    fn test_exact_branch_replay_context_collects_two_qubit_requests() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_core::{Gate, QubitId};
        use pecos_quantum::DagCircuit;

        let mut circuit = DagCircuit::new();
        circuit.add_gate_auto_wire(Gate::pz(&[QubitId(0)]));
        circuit.add_gate_auto_wire(Gate::pz(&[QubitId(1)]));
        let entangler = circuit.add_gate_auto_wire(Gate::szz(&[(QubitId(0), QubitId(1))]));
        circuit.add_gate_auto_wire(Gate::mz(&[QubitId(0)]));
        circuit.add_gate_auto_wire(Gate::mz(&[QubitId(1)]));

        let influence_map = DagFaultAnalyzer::new(&circuit)
            .build_influence_map()
            .unwrap();
        let requests = ExactBranchReplayContext { circuit: &circuit }
            .replacement_branch_requests(&influence_map.locations)
            .expect("two-qubit branch requests should be recoverable");

        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].gate_node, entangler);
        assert_eq!(requests[0].gate_type, GateType::SZZ);
        let branch_pair = (ExactBranchReplayContext { circuit: &circuit })
            .omitted_branch_location_pair(requests[0], &influence_map.locations)
            .expect("omitted branch identity locations should be recoverable");
        assert_ne!(branch_pair[0], branch_pair[1]);

        let loc_qubits: Vec<_> = requests[0]
            .loc_indices
            .iter()
            .flat_map(|&idx| influence_map.locations[idx].qubits.iter().copied())
            .collect();
        assert_eq!(loc_qubits, vec![QubitId(0), QubitId(1)]);
    }

    #[test]
    fn test_exact_branch_replay_base_effect_detects_deterministic_omitted_gate_flip() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;

        let mut circuit = DagCircuit::new();
        circuit.pz(&[0, 1]);
        circuit.x(&[0]);
        let entangler = circuit.add_gate_auto_wire(pecos_core::Gate::cx(&[(0, 1)]));
        circuit.mz(&[1]);

        let influence_map = DagFaultAnalyzer::new(&circuit)
            .build_influence_map()
            .unwrap();
        let context = ExactBranchReplayContext { circuit: &circuit };
        let request = context
            .replacement_branch_requests(&influence_map.locations)
            .unwrap()
            .into_iter()
            .find(|request| request.gate_node == entangler)
            .expect("CX request should be present");

        let builder = DemBuilder::new(&influence_map)
            .with_detectors_json(r#"[{"id":0,"records":[-1]}]"#)
            .unwrap()
            .with_num_measurements(1);
        let effect = builder
            .exact_omitted_branch_base_effect(context, request)
            .expect("omitting this CX only flips a deterministic measurement parity");

        assert_eq!(effect.detectors.as_slice(), &[0]);
        assert!(effect.dem_outputs.is_empty());
    }

    #[test]
    fn test_exact_branch_replay_replacement_pauli_combines_with_omitted_gate_effect() {
        use crate::fault_tolerance::propagator::DagFaultAnalyzer;
        use pecos_quantum::DagCircuit;

        let mut circuit = DagCircuit::new();
        circuit.pz(&[0, 1]);
        circuit.x(&[0]);
        let entangler = circuit.add_gate_auto_wire(pecos_core::Gate::cx(&[(0, 1)]));
        circuit.mz(&[1]);

        let influence_map = DagFaultAnalyzer::new(&circuit)
            .build_influence_map()
            .unwrap();
        let context = ExactBranchReplayContext { circuit: &circuit };
        let request = context
            .replacement_branch_requests(&influence_map.locations)
            .unwrap()
            .into_iter()
            .find(|request| request.gate_node == entangler)
            .expect("CX request should be present");

        let builder = DemBuilder::new(&influence_map)
            .with_detectors_json(r#"[{"id":0,"records":[-1]}]"#)
            .unwrap()
            .with_num_measurements(1);

        let omitted_only = builder
            .exact_replacement_branch_effect(context, request, "II")
            .expect("omission-only branch should be deterministic here");
        assert_eq!(omitted_only.detectors.as_slice(), &[0]);
        assert!(builder.exact_ideal_history_cache.borrow().is_some());
        assert_eq!(builder.exact_branch_cache.borrow().len(), 1);

        let omitted_then_target_x = builder
            .exact_replacement_branch_effect(context, request, "IX")
            .expect("replacement X on the target should be deterministic here");
        assert!(
            omitted_then_target_x.is_empty(),
            "target X after omitted CX restores the ideal target measurement"
        );
        assert_eq!(builder.exact_branch_cache.borrow().len(), 1);

        let builder = builder.with_detectors_json("[]").unwrap();
        assert!(builder.exact_branch_cache.borrow().is_empty());
        assert!(builder.exact_ideal_history_cache.borrow().is_none());
    }

    #[test]
    fn test_circuit_with_omitted_two_qubit_gate_rejects_bad_nodes() {
        use pecos_core::{Gate, QubitId};
        use pecos_quantum::DagCircuit;

        let mut circuit = DagCircuit::new();
        let prep = circuit.add_gate_auto_wire(Gate::pz(&[QubitId(0)]));

        assert!(matches!(
            circuit_with_omitted_two_qubit_gate(&circuit, prep),
            Err(DemBuilderError::ConfigurationError(_))
        ));
        assert!(matches!(
            circuit_with_omitted_two_qubit_gate(&circuit, prep + 1),
            Err(DemBuilderError::ConfigurationError(_))
        ));
    }

    #[test]
    fn test_parse_accepts_dem_label_id_form() {
        let det = parse_detectors_json(r#"[{"id": "D0", "records": [-1]}]"#).unwrap();
        assert_eq!(det[0].id, 0);
        let obs = parse_observables_json(r#"[{"id": "L7", "records": [-1]}]"#).unwrap();
        assert_eq!(obs[0].id, 7);
        // Wrong prefix / non-numeric body is a hard error, not a guess.
        assert!(parse_detectors_json(r#"[{"id": "L0", "records": [-1]}]"#).is_err());
        assert!(parse_detectors_json(r#"[{"id": "X0", "records": [-1]}]"#).is_err());
        assert!(parse_observables_json(r#"[{"id": "Lx", "records": [-1]}]"#).is_err());
    }

    #[test]
    fn test_parse_rejects_tracked_pauli_and_refless_entries() {
        assert!(
            parse_observables_json(r#"[{"kind": "tracked_pauli", "pauli": "X0"}]"#).is_err(),
            "tracked_pauli must be rejected in observables_json",
        );
        assert!(
            parse_detectors_json(r#"[{"id": 0, "kind": "tracked_pauli"}]"#).is_err(),
            "tracked_pauli must be rejected in detectors_json too",
        );
        assert!(
            parse_detectors_json(r#"[{"id": 0}]"#).is_err(),
            "an entry with neither records nor meas_ids must be rejected",
        );
        // Both-present is allowed at parse time (surface logical_circuit
        // legitimately emits redundant records+meas_ids); the
        // redundancy/fail-loud decision is made later in try_build.
        assert!(
            parse_detectors_json(r#"[{"id": 0, "records": [-1], "meas_ids": [0]}]"#).is_ok(),
            "both records and meas_ids must parse; redundancy is checked in try_build",
        );
    }

    #[test]
    fn test_try_build_mixed_records_meas_ids_must_be_redundant() {
        // Empty influence map => positional meas_id resolution (deterministic):
        // num_measurements=3, meas_id k resolves to record offset k-3.
        let influence_map = DagFaultInfluenceMap::with_capacity(0);

        // Redundant: records [-3] and meas_ids [0] both name measurement 0.
        let redundant = DemBuilder::new(&influence_map)
            .with_detectors_json(r#"[{"id": 0, "records": [-3], "meas_ids": [0]}]"#)
            .unwrap()
            .with_num_measurements(3)
            .try_build();
        assert!(
            redundant.is_ok(),
            "redundant records+meas_ids must be accepted: {redundant:?}",
        );

        // Non-redundant: records [-3] (measurement 0) vs meas_ids [1]
        // (measurement 1) -> fail loud, not silently records-only.
        let conflicting = DemBuilder::new(&influence_map)
            .with_detectors_json(r#"[{"id": 0, "records": [-3], "meas_ids": [1]}]"#)
            .unwrap()
            .with_num_measurements(3)
            .try_build();
        assert!(
            conflicting.is_err(),
            "non-redundant records+meas_ids must fail loud, not collapse to records",
        );
    }

    #[test]
    fn test_validate_measurement_count_rejects_duplicate_stamped_meas_id() {
        let mut influence_map = DagFaultInfluenceMap::with_capacity(0);
        influence_map.meas_ids = vec![
            pecos_core::MeasId::from_raw(5),
            pecos_core::MeasId::from_raw(5),
        ];
        let result = DemBuilder::new(&influence_map)
            .with_detectors_json(r#"[{"id": 0, "meas_ids": [5]}]"#)
            .unwrap()
            .try_build();
        assert!(
            result.is_err(),
            "a duplicate stable MeasId must fail loud, not bind to the first",
        );
    }

    #[test]
    fn test_parse_empty_json() {
        assert!(parse_detectors_json("").unwrap().is_empty());
        assert!(parse_detectors_json("[]").unwrap().is_empty());
        assert!(parse_observables_json("").unwrap().is_empty());
    }

    #[test]
    fn test_parse_detector_json_rejects_malformed_shapes() {
        for json in [
            "{}",
            r#"[{"id":0,"records":["-1"]}]"#,
            r#"[{"id":0,"records":[-1.2]}]"#,
            r#"[{"id":0,"meas_ids":["0"]}]"#,
            r#"[{"id":0,"meas_ids":[-1]}]"#,
            r#"[{"id":0,"meas_ids":[1.2]}]"#,
            r#"[{"id":true,"records":[-1]}]"#,
        ] {
            assert!(
                parse_detectors_json(json).is_err(),
                "detectors JSON should fail loud: {json}"
            );
        }
    }

    #[test]
    fn test_parse_observable_json_rejects_malformed_shapes() {
        for json in [
            "{}",
            r#"[{"id":0,"records":["-1"]}]"#,
            r#"[{"id":0,"records":[-1.2]}]"#,
            r#"[{"id":0,"meas_ids":["0"]}]"#,
            r#"[{"id":0,"meas_ids":[-1]}]"#,
            r#"[{"id":0,"meas_ids":[1.2]}]"#,
            r#"[{"observable_id":false,"records":[-1]}]"#,
        ] {
            assert!(
                parse_observables_json(json).is_err(),
                "observables JSON should fail loud: {json}"
            );
        }
    }

    #[test]
    fn test_xor_toggle() {
        let mut vec: SmallVec<[u32; 4]> = SmallVec::new();

        xor_toggle_4(&mut vec, 1);
        assert_eq!(vec.as_slice(), &[1]);

        xor_toggle_4(&mut vec, 2);
        assert_eq!(vec.as_slice(), &[1, 2]);

        xor_toggle_4(&mut vec, 1); // Toggle off
        assert_eq!(vec.as_slice(), &[2]);

        xor_toggle_4(&mut vec, 2); // Toggle off
        assert!(vec.is_empty());
    }

    /// Issue #325 regression: `from_circuit` once produced different DEMs for
    /// native `F`/`Fdg`/`SY`/`SYdg` versus their unitarily identical
    /// decompositions (86 mechanisms differed on the d=3 SZZ lowered
    /// circuit). The gate table and the dispatch are separate layers; this
    /// pins the composed public path.
    ///
    /// Construction: an identity pair -- the gate under test followed by the
    /// *decomposed* inverse -- so every circuit is noiseless-deterministic
    /// (all measurements read 0, keeping the single-record detectors valid),
    /// while p2 noise injected by the leading CX is conjugated through the
    /// pair. A wrong native conjugation leaves a residual Clifford `R` that
    /// re-maps error components across detector-visibility classes.
    ///
    /// Discriminating power (exact, not "any permutation"): a single
    /// Z-basis readout only distinguishes which Pauli `R` sends to `Z`
    /// (post-CX `X` and `Y` share a detector signature), so two variants are
    /// asserted. Variant 1 (Z-basis) partitions {X,Y} | {Z}; variant 2
    /// (X-basis preparation and readout via `H`) partitions {X} | {Y,Z}.
    /// Jointly they separate all three axes, and with distinct per-Pauli
    /// weights (X 0.5 / Y 0.3 / Z 0.2) any unsigned residual permutation
    /// changes some (probability, signature) pairing. Sign-only differences
    /// remain invisible -- `SY` versus `SYdg` differ only by signs, which no
    /// phase-free DEM test can distinguish; their cases pin each gate
    /// against its own decomposition, not against each other.
    ///
    /// Negative controls are part of the test: one confusable pair per
    /// blindness class proves each variant contributes real teeth.
    #[test]
    fn test_from_tick_circuit_propagates_f_and_sy_like_their_decompositions() {
        use crate::fault_tolerance::dem_builder::PauliWeights;
        use pecos_core::QubitId;
        use pecos_core::pauli::{X, Y, Z};
        use pecos_quantum::{Attribute, TickCircuit};

        fn apply_step(circuit: &mut TickCircuit, step: &str) {
            let mut tick = circuit.tick();
            let target = &[QubitId(1)];
            match step {
                "f" => {
                    tick.f(target);
                }
                "fdg" => {
                    tick.fdg(target);
                }
                "sy" => {
                    tick.sy(target);
                }
                "sydg" => {
                    tick.sydg(target);
                }
                "sx" => {
                    tick.sx(target);
                }
                "sxdg" => {
                    tick.sxdg(target);
                }
                "sz" => {
                    tick.sz(target);
                }
                "szdg" => {
                    tick.szdg(target);
                }
                "h" => {
                    tick.h(target);
                }
                _ => unreachable!(),
            }
        }

        /// Build the identity-pair circuit: `gate_steps` then
        /// `inverse_steps` net to the identity, so the noiseless state stays
        /// |00> and both single-record Z detectors are deterministic.
        /// `x_basis` runs the sandwiched qubit in the X basis (H before the
        /// noise source and H before readout), flipping which error axis is
        /// invisible to the detectors.
        fn build(gate_steps: &[&str], inverse_steps: &[&str], x_basis: bool) -> TickCircuit {
            let mut circuit = TickCircuit::new();
            circuit.tick().pz(&[QubitId(0), QubitId(1)]);
            if x_basis {
                apply_step(&mut circuit, "h");
            }
            circuit.tick().cx(&[(QubitId(0), QubitId(1))]);
            for step in gate_steps {
                apply_step(&mut circuit, step);
            }
            for step in inverse_steps {
                apply_step(&mut circuit, step);
            }
            if x_basis {
                apply_step(&mut circuit, "h");
            }
            circuit.tick().mz(&[QubitId(0), QubitId(1)]);
            circuit.set_meta("num_measurements", Attribute::String("2".to_string()));
            circuit.set_meta(
                "detectors",
                Attribute::String(
                    r#"[{"id":0,"records":[-2]},{"id":1,"records":[-1]}]"#.to_string(),
                ),
            );
            circuit.set_meta("observables", Attribute::String("[]".to_string()));
            circuit
        }

        fn dem(gate_steps: &[&str], inverse_steps: &[&str], x_basis: bool) -> String {
            let noise = NoiseConfig::new(0.0, 0.01, 0.0, 0.0).set_p2_weights(PauliWeights::from([
                (X(1), 0.5),
                (Y(1), 0.3),
                (Z(1), 0.2),
            ]));
            DemBuilder::try_from_tick_circuit_with_noise_config(
                &build(gate_steps, inverse_steps, x_basis),
                noise,
            )
            .expect("valid DEM metadata")
            .to_string()
        }

        // (native gate, decomposition, decomposed inverse), circuit order
        // leftmost-first; decompositions are the state-vector-verified maps.
        let cases: [(&[&str], &[&str], &[&str]); 4] = [
            (&["f"], &["sx", "sz"], &["szdg", "sxdg"]),
            (&["fdg"], &["szdg", "sxdg"], &["sx", "sz"]),
            (&["sy"], &["sx", "sz", "sxdg"], &["sx", "szdg", "sxdg"]),
            (&["sydg"], &["sx", "szdg", "sxdg"], &["sx", "sz", "sxdg"]),
        ];
        for x_basis in [false, true] {
            for (native, decomposed, inverse) in cases {
                assert_eq!(
                    dem(native, inverse, x_basis),
                    dem(decomposed, inverse, x_basis),
                    "from_circuit DEM must be identical for {native:?} and its decomposition \
                     {decomposed:?} (x_basis readout: {x_basis})"
                );
            }
        }

        // Negative controls: each readout variant must catch its class of
        // wrong conjugation. In the identity-pair construction the variant
        // blindness is a property of the RESIDUAL `R = decomposed_inverse o
        // wrong_gate`: the Z-basis variant is blind exactly when `R` fixes
        // `Z` (an unsigned X<->Y swap), the X-basis variant exactly when `R`
        // fixes `X` (an unsigned Y<->Z swap). Substituting SY for F leaves
        // `R = Fdg o SY` = X<->Y swap, the Z-blind case; substituting Fdg
        // for F leaves `R = F`, which fixes nothing and both variants catch.
        assert_ne!(
            dem(&["f"], &["szdg", "sxdg"], false),
            dem(&["fdg"], &["szdg", "sxdg"], false),
            "Z-basis variant must distinguish F from Fdg"
        );
        assert_eq!(
            dem(&["f"], &["szdg", "sxdg"], false),
            dem(&["sy"], &["szdg", "sxdg"], false),
            "documented blindness: the Z-basis variant alone cannot separate F from SY \
             (their residual is an X<->Y swap, which fixes Z); if this ever fails, \
             the readout physics changed"
        );
        assert_ne!(
            dem(&["f"], &["szdg", "sxdg"], true),
            dem(&["sy"], &["szdg", "sxdg"], true),
            "X-basis variant must distinguish F from SY (the Z-blind pair)"
        );
    }

    /// The observables metadata format carries a `label`, and callers already
    /// write one, but the parser dropped it -- so a label could only ever reach
    /// a DEM through a circuit annotation. That coupling meant the metadata
    /// format was not self-sufficient.
    #[test]
    fn test_observable_label_comes_from_metadata_without_annotations() {
        use pecos_num::graph::Attribute;
        use pecos_quantum::DagCircuit;

        let mut circuit = DagCircuit::new();
        circuit.pz(&[0]);
        let _meas = circuit.mz(&[0]);
        circuit.set_attr("num_measurements", Attribute::String("1".to_string()));
        circuit.set_attr(
            "observables",
            Attribute::String(r#"[{"id":0,"records":[-1],"label":"from_metadata"}]"#.to_string()),
        );
        circuit.set_attr("detectors", Attribute::String("[]".to_string()));

        let dem = DemBuilder::from_circuit(&circuit, 0.0, 0.0, 0.5, 0.0).unwrap();
        assert_eq!(dem.num_observables(), 1);
        assert_eq!(
            dem.observables().next().unwrap().label.as_deref(),
            Some("from_metadata"),
            "the label declared in observables metadata must reach the DEM"
        );
    }

    /// A malformed label is rejected rather than silently treated as absent.
    #[test]
    fn test_observable_metadata_rejects_non_string_label() {
        let err = super::parse_observables_json(r#"[{"id":0,"records":[-1],"label":42}]"#)
            .expect_err("a non-string label must be rejected");
        assert!(
            err.to_string()
                .contains("observable label must be a string"),
            "error should name the problem, got: {err}"
        );
    }

    /// An explicit null label is equivalent to omitting it.
    #[test]
    fn test_observable_metadata_accepts_null_label() {
        let parsed = super::parse_observables_json(r#"[{"id":0,"records":[-1],"label":null}]"#)
            .expect("null label is allowed");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].label, None);
    }
}
