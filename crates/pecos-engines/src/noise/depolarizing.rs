// Copyright 2025 The PECOS Developers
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

use super::utils::{ensure_probability_in_range, panic_on_noise_error};
use crate::Gate;
use crate::byte_message::{ByteMessage, ByteMessageBuilder, GateType};
use crate::engine_system::{ControlEngine, EngineStage};
use crate::noise::{NoiseModel, NoiseRng, NoiseUtils, ProbabilityValidator, RngManageable};
use log::trace;
use pecos_core::QubitId;
use pecos_core::errors::PecosError;
use pecos_random::PecosRng;
use pecos_random::rng_ext::RngProbabilityExt;
use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The kinds of faults supported in cataloging
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepolarizingFaultSiteKind {
    Prep,
    Meas,
    SingleQubit,
    TwoQubit,
}

/// This class stores one possible outcome and its log_probability
#[derive(Debug, Clone, PartialEq)]
pub struct DepolarizingFaultOutcome {
    /// Human-readable outcome label.
    pub label: &'static str,
    /// Outcome log probability at this site.
    pub log_probability: f64,
    /// The number of qubits this fault outcome acts on.
    pub nqubit: usize,
}

impl DepolarizingFaultOutcome {
    #[must_use]
    pub fn label(&self) -> &'static str {
        self.label
    }

    #[must_use]
    pub fn log_probability(&self) -> f64 {
        self.log_probability
    }

    #[must_use]
    pub fn probability(&self) -> f64 {
        self.log_probability.exp()
    }

    #[must_use]
    pub fn nqubit(&self) -> usize {
        self.nqubit
    }
}

/// Sites at which faults can occur
#[derive(Debug, Clone, PartialEq)]
pub struct DepolarizingFaultSite {
    // A globally unique identifier for this fault site
    pub uid: usize,
    // The index of the gate in the circuit where thsi fault site occurs
    pub gate_index: usize,
    // The kind of fault at this site
    pub kind: DepolarizingFaultSiteKind,
    // The type of gate at this fault site
    pub gate_type: GateType,
    // Specify the error location
    pub qubits: Vec<usize>,
    /// Possible states and probabilities, shared by sites with identical outcomes.
    pub outcomes: Arc<[DepolarizingFaultOutcome]>,
}

/// A single fault-site sampled fault (not a history of faults)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepolarizingSampledFault {
    /// Deterministic site identifier from traversal order.
    pub site_uid: usize,
    /// Outcome index for this fault, excludes 0 (no-fault) outcome.
    pub outcome_index: u8,
    /// Human-readable outcome label (for example `X`, `YZ`, `IX`).
    pub outcome_label: &'static str,
}

impl DepolarizingSampledFault {
    pub fn weight(&self) -> usize {
        let mut weight = 0;
        // Loop over outcome label, any non-identity elements do not count towards weight
        for c in self.outcome_label.chars() {
            if c != 'I' {
                weight += 1;
            }
        }
        weight
    }
}

/// Per-shot sampled-fault history for depolarizing runs.
pub type DepolarizingFaultHistory = Vec<DepolarizingSampledFault>;

// A fault catalog
#[derive(Debug, Clone, PartialEq)]
pub struct DepolarizingFaultCatalog {
    /// Ordered fault sites, shared when a catalog is cloned.
    /// Use `Arc::make_mut` for independent edits to a cloned catalog.
    pub sites: Arc<[DepolarizingFaultSite]>,
    // Each clone keeps its own RNG so sampling streams remain independent.
    pub(crate) rng: Option<PecosRng>,
}

impl Default for DepolarizingFaultCatalog {
    fn default() -> Self {
        Self {
            sites: Arc::from([]),
            rng: None,
        }
    }
}

impl DepolarizingFaultCatalog {
    /// Build a sparse history from the selected outcome at each site.
    pub(crate) fn fault_history_from_digits(&self, digits: &[usize]) -> DepolarizingFaultHistory {
        let mut history = Vec::new();
        for (site, &digit) in self.sites.iter().zip(digits) {
            let outcome = &site.outcomes[digit];
            if outcome.label == "NoFault" {
                continue;
            }
            history.push(DepolarizingSampledFault {
                site_uid: site.uid,
                outcome_index: u8::try_from(digit).expect("Fault outcome index must fit in a u8"),
                outcome_label: outcome.label,
            });
        }
        history
    }
}

/// Implements depolarizing channel noise for quantum simulations
///
/// This model applies different error probabilities to various quantum operations:
/// - `p_prep`: Preparation error probability
/// - `p_meas`: Measurement error probability
/// - `p1`: Single-qubit gate error probability
/// - `p2`: Two-qubit gate error probability
///
/// # Usage
///
/// ```rust
/// use pecos_engines::noise::DepolarizingNoiseModel;
/// use pecos_engines::noise::{NoiseModel, RngManageable};
///
/// // Create with direct constructor
/// let mut noise_model = DepolarizingNoiseModel::new(0.01, 0.02, 0.03, 0.04);
/// noise_model.set_seed(42); // For reproducibility
///
/// // Or use the builder pattern
/// let noise_model = DepolarizingNoiseModel::builder()
///     .with_p_prep(0.01)
///     .with_p_meas(0.02)
///     .with_p1(0.03)
///     .with_p2(0.04)
///     .with_seed(42)
///     .build();
///
/// // Or use uniform probability
/// let noise_model = DepolarizingNoiseModel::builder()
///     .with_uniform_probability(0.01)
///     .build();
/// ```
#[derive(Clone)]
pub struct DepolarizingNoiseModel {
    /// Probability of applying an error during preparation
    p_prep: f64,
    /// Probability of applying an error during measurement
    p_meas: f64,
    /// Probability of applying an error after single-qubit gates
    p1: f64,
    /// Probability of applying an error after two-qubit gates
    p2: f64,
    /// Precomputed threshold for preparation error probability
    p_prep_threshold: u64,
    /// Precomputed threshold for measurement error probability
    p_meas_threshold: u64,
    /// Precomputed threshold for single-qubit gate error probability
    p1_threshold: u64,
    /// Precomputed threshold for two-qubit gate error probability
    p2_threshold: u64,
    /// Random number generator
    rng: NoiseRng<PecosRng>,
    /// Scratch builder reused across batches to avoid repeated allocations.
    scratch_builder: ByteMessageBuilder,
    /// Scratch gate storage reused across batches to avoid repeated allocations.
    scratch_gates: Vec<Gate>,
    /// If True, then all faults will be cataloged
    catalog_faults_enabled: bool,
    /// Stores the catalog of faults
    catalog: Option<DepolarizingFaultCatalog>,
    /// If True, cache non-identity faults for most recent run
    sampled_fault_history_enabled: bool,
    /// Realized non-identity faults from the last `start()` call.
    sampled_fault_history: Option<Vec<DepolarizingSampledFault>>,
    /// Optional replay history to deterministically inject specific outcomes.
    replay_fault_history: Option<Vec<DepolarizingSampledFault>>,
}

impl ProbabilityValidator for DepolarizingNoiseModel {}

impl DepolarizingNoiseModel {
    fn channel_gate_error() -> PecosError {
        PecosError::Input(
            "ByteMessage noise models cannot process GateType::Channel; channel operations carry typed payloads and must use a channel-aware circuit path"
                .to_string(),
        )
    }

    /// Compute a probability threshold from a f64 probability
    #[inline]
    fn compute_threshold(p: f64) -> u64 {
        // Convert probability to fixed-point threshold for fast comparison
        // This matches the formula used in RngProbabilityExt::probability_threshold
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        {
            (p * (u64::MAX as f64)) as u64
        }
    }

    /// Create a new depolarizing noise model with the given probabilities
    ///
    /// # Panics
    /// Panics if any probability is outside [0, 1], including NaN.
    #[must_use]
    pub fn new(p_prep: f64, p_meas: f64, p1: f64, p2: f64) -> Self {
        Self::try_new(p_prep, p_meas, p1, p2).unwrap_or_else(|error| panic_on_noise_error(error))
    }

    /// Create a noise model with checked probabilities.
    ///
    /// # Errors
    /// Returns `PecosError::Input` if any probability is outside [0, 1], including NaN.
    pub fn try_new(p_prep: f64, p_meas: f64, p1: f64, p2: f64) -> Result<Self, PecosError> {
        // Validate all probabilities
        Self::try_validate_probability(p_prep, "p_prep")?;
        Self::try_validate_probability(p_meas, "p_meas")?;
        Self::try_validate_probability(p1, "p1")?;
        Self::try_validate_probability(p2, "p2")?;

        Ok(Self {
            p_prep,
            p_meas,
            p1,
            p2,
            p_prep_threshold: Self::compute_threshold(p_prep),
            p_meas_threshold: Self::compute_threshold(p_meas),
            p1_threshold: Self::compute_threshold(p1),
            p2_threshold: Self::compute_threshold(p2),
            rng: NoiseRng::default(),
            scratch_builder: NoiseUtils::create_quantum_builder(),
            scratch_gates: Vec::new(),
            catalog_faults_enabled: false,
            catalog: None,
            sampled_fault_history_enabled: false,
            sampled_fault_history: None,
            replay_fault_history: None,
        })
    }

    /// Create a new noise model with uniform probability for all error types
    ///
    /// # Panics
    /// Panics if any probability is outside [0, 1], including NaN.
    #[must_use]
    pub fn new_uniform(probability: f64) -> Self {
        Self::try_new_uniform(probability).unwrap_or_else(|error| panic_on_noise_error(error))
    }

    /// Create a uniform noise model with a checked probability.
    ///
    /// # Errors
    /// Returns `PecosError::Input` if the probability is outside [0, 1], including NaN.
    pub fn try_new_uniform(probability: f64) -> Result<Self, PecosError> {
        Self::try_validate_probability(probability, "uniform depolarizing probability")?;
        Self::try_new(probability, probability, probability, probability)
    }

    /// Create a new builder for the depolarizing noise model
    #[must_use]
    pub fn builder() -> DepolarizingNoiseModelBuilder {
        DepolarizingNoiseModelBuilder::new()
    }

    /// Set all probabilities of error
    pub fn set_probabilities(&mut self, p_prep: f64, p_meas: f64, p1: f64, p2: f64) {
        Self::validate_probability(p_prep, "p_prep");
        Self::validate_probability(p_meas, "p_meas");
        Self::validate_probability(p1, "p1");
        Self::validate_probability(p2, "p2");

        self.p_prep = p_prep;
        self.p_meas = p_meas;
        self.p1 = p1;
        self.p2 = p2;

        // Recompute thresholds for optimized probability checks
        self.p_prep_threshold = Self::compute_threshold(p_prep);
        self.p_meas_threshold = Self::compute_threshold(p_meas);
        self.p1_threshold = Self::compute_threshold(p1);
        self.p2_threshold = Self::compute_threshold(p2);
    }

    /// Set a uniform probability for all error types
    pub fn set_uniform_probability(&mut self, probability: f64) {
        Self::validate_probability(probability, "uniform depolarizing probability");
        self.set_probabilities(probability, probability, probability, probability);
    }

    /// Get the current error probabilities
    #[must_use]
    pub fn probabilities(&self) -> (f64, f64, f64, f64) {
        (self.p_prep, self.p_meas, self.p1, self.p2)
    }

    /// Enable or disable depolarizing fault-catalog capture during `start()`.
    pub fn set_catalog_faults_enabled(&mut self, enabled: bool) {
        self.catalog_faults_enabled = enabled;
    }

    /// Returns whether fault-catalog capture is enabled.
    #[must_use]
    pub fn catalog_faults_enabled(&self) -> bool {
        self.catalog_faults_enabled
    }

    /// Returns the catalog captured during `start()`
    #[must_use]
    pub fn fault_catalog(&self) -> Option<&DepolarizingFaultCatalog> {
        self.catalog.as_ref()
    }

    /// Takes ownership of the last captured catalog.
    pub fn take_fault_catalog(&mut self) -> Option<DepolarizingFaultCatalog> {
        self.catalog.take()
    }

    /// Enable or disable sampled-fault history capture during `start()`.
    pub fn set_sampled_fault_history_enabled(&mut self, enabled: bool) {
        self.sampled_fault_history_enabled = enabled;
    }

    /// Returns whether sampled-fault history capture is enabled.
    #[must_use]
    pub fn sampled_fault_history_enabled(&self) -> bool {
        self.sampled_fault_history_enabled
    }

    /// Returns sampled non-identity faults from the last `start()`.
    #[must_use]
    pub fn sampled_fault_history(&self) -> Option<&[DepolarizingSampledFault]> {
        self.sampled_fault_history.as_deref()
    }

    /// Takes sampled non-identity faults from the last `start()`.
    pub fn take_sampled_fault_history(&mut self) -> Option<Vec<DepolarizingSampledFault>> {
        self.sampled_fault_history.take()
    }

    /// Set a deterministic fault history (to be replayed on the next `start()` call)
    pub fn set_replay_fault_history(&mut self, history: Option<Vec<DepolarizingSampledFault>>) {
        self.replay_fault_history = history;
    }

    /// Clear previously set fault history for replay
    pub fn clear_replay_fault_history(&mut self) {
        self.replay_fault_history = None;
    }

    /// Build a fault catalog from a quantum-operation message.
    ///
    /// This does not modify the simulator state and is intended for
    /// pre-sampling catalog construction.
    ///
    /// # Errors
    /// Returns [`PecosError::Input`] if the message is not quantum-operations
    /// formatted.
    pub fn build_fault_catalog_from_message(
        &self,
        input: &ByteMessage,
    ) -> Result<DepolarizingFaultCatalog, PecosError> {
        // Convert message into vector of gate object
        let mut gates = Vec::new();
        input
            .quantum_ops_into(&mut gates)
            .map_err(|e| PecosError::Input(format!("Failed to parse quantum operations: {e}")))?;

        // Build up the fault catalog from the gates
        Ok(Self::build_fault_catalog_from_gates(&self, &gates))
    }

    /// Build a fault catalog from a vector of gates
    ///
    /// This does not modify the simulator state and is intended for
    /// pre-sampling catalog construction.
    pub fn build_fault_catalog_from_gates(&self, gates: &[Gate]) -> DepolarizingFaultCatalog {
        // Create a vector to store the fault sites
        let mut fault_sites = Vec::new();
        // A circuit has only a few distinct outcome lists. Store each once per catalog.
        let mut outcome_lists: Vec<Arc<[DepolarizingFaultOutcome]>> = Vec::new();

        // Track unique identifier for fault sites
        let mut next_fault_site_id = 0_usize;

        // Loop through provided gates
        for (gate_index, gate) in gates.iter().enumerate() {
            // Collect gate kind and outcomes using matches of gate types
            let kind_outcomes = match gate.gate_type {
                // Single qubit gates
                GateType::X
                | GateType::Z
                | GateType::Y
                | GateType::SX
                | GateType::SXdg
                | GateType::SY
                | GateType::SYdg
                | GateType::SZ
                | GateType::SZdg
                | GateType::H
                | GateType::F
                | GateType::Fdg
                | GateType::RX
                | GateType::RY
                | GateType::RZ
                | GateType::T
                | GateType::Tdg
                | GateType::U
                | GateType::RXY1Q => Some((
                    DepolarizingFaultSiteKind::SingleQubit,
                    Self::single_qubit_outcomes(self.p1),
                )),
                // Two qubit gates
                GateType::CX
                | GateType::CY
                | GateType::CZ
                | GateType::CH
                | GateType::CS
                | GateType::CSdg
                | GateType::SXX
                | GateType::SXXdg
                | GateType::SYY
                | GateType::SYYdg
                | GateType::SZZ
                | GateType::SZZdg
                | GateType::SWAP
                | GateType::RXYXY2Q
                | GateType::RXX
                | GateType::RYY
                | GateType::RZZ
                | GateType::RXXRYYRZZ
                | GateType::U2q
                | GateType::CCX
                | GateType::CCZ => Some((
                    DepolarizingFaultSiteKind::TwoQubit,
                    Self::two_qubit_outcomes(self.p2),
                )),
                // Measure
                GateType::MZ
                | GateType::MX
                | GateType::MPZ
                | GateType::MeasureZLeaked
                | GateType::MeasureZLost
                | GateType::MeasureZLeakedLost
                | GateType::MeasureFree => Some((
                    DepolarizingFaultSiteKind::Meas,
                    Self::binary_x_outcomes(self.p_meas),
                )),
                // Prepare
                GateType::PZ | GateType::PX | GateType::QAlloc => Some((
                    DepolarizingFaultSiteKind::Prep,
                    Self::binary_x_outcomes(self.p_prep),
                )),
                // Gates that do not get a fault event
                GateType::DetectLeaked
                | GateType::DetectLost
                | GateType::DetectLeakedLost
                | GateType::Channel
                | GateType::I
                | GateType::Idle
                | GateType::MeasCrosstalkLocalPayload
                | GateType::MeasCrosstalkGlobalPayload
                | GateType::QFree
                | GateType::Custom
                | GateType::TrackedPauliMeta => None,
            };

            // Add the new fault site
            if let Some((kind, mut outcomes)) = kind_outcomes {
                match gate.gate_type {
                    GateType::MX | GateType::PX => outcomes[1].label = "Z",
                    GateType::MZ | GateType::PZ => outcomes[1].label = "X",
                    _ => {}
                }

                // Compare after adjusting the basis label; X and Z faults must stay distinct.
                let shared_outcomes = outcome_lists
                    .iter()
                    .find(|existing| existing.as_ref() == outcomes.as_slice());
                let outcomes = if let Some(existing) = shared_outcomes {
                    Arc::clone(existing)
                } else {
                    let outcomes: Arc<[DepolarizingFaultOutcome]> = outcomes.into();
                    outcome_lists.push(Arc::clone(&outcomes));
                    outcomes
                };

                // A batched two-qubit gate has one independent site per pair.
                // CCX/CCZ apply two-qubit noise to their first two operands.
                let site_count = if kind == DepolarizingFaultSiteKind::TwoQubit {
                    Self::two_qubit_fault_site_count(gate)
                } else {
                    1
                };
                for site_index in 0..site_count {
                    let targets = if kind == DepolarizingFaultSiteKind::TwoQubit {
                        &gate.qubits[2 * site_index..2 * site_index + 2]
                    } else {
                        &gate.qubits[..]
                    };
                    let mut qubits = Vec::with_capacity(targets.len());
                    for qubit in targets {
                        qubits.push(qubit.0);
                    }
                    fault_sites.push(DepolarizingFaultSite {
                        uid: next_fault_site_id,
                        gate_index,
                        kind,
                        gate_type: gate.gate_type,
                        qubits,
                        outcomes: Arc::clone(&outcomes),
                    });
                    next_fault_site_id += 1;
                }
            }
        }

        DepolarizingFaultCatalog {
            sites: fault_sites.into(),
            rng: None, // By default, the catalog does not have a random number generator; it can be set later
        }
    }

    fn binary_x_outcomes(p: f64) -> Vec<DepolarizingFaultOutcome> {
        vec![
            DepolarizingFaultOutcome {
                label: "NoFault",
                log_probability: (1.0 - p).ln(),
                nqubit: 1,
            },
            DepolarizingFaultOutcome {
                label: "X",
                log_probability: p.ln(),
                nqubit: 1,
            },
        ]
    }

    fn single_qubit_outcomes(p: f64) -> Vec<DepolarizingFaultOutcome> {
        let branch = p / 3.0;
        vec![
            DepolarizingFaultOutcome {
                label: "NoFault",
                log_probability: (1.0 - p).ln(),
                nqubit: 1,
            },
            DepolarizingFaultOutcome {
                label: "X",
                log_probability: branch.ln(),
                nqubit: 1,
            },
            DepolarizingFaultOutcome {
                label: "Y",
                log_probability: branch.ln(),
                nqubit: 1,
            },
            DepolarizingFaultOutcome {
                label: "Z",
                log_probability: branch.ln(),
                nqubit: 1,
            },
        ]
    }

    fn two_qubit_outcomes(p: f64) -> Vec<DepolarizingFaultOutcome> {
        const LABELS: [&str; 15] = [
            "IX", "IY", "IZ", "XI", "XX", "XY", "XZ", "YI", "YX", "YY", "YZ", "ZI", "ZX", "ZY",
            "ZZ",
        ];

        let mut outcomes = Vec::with_capacity(16);
        outcomes.push(DepolarizingFaultOutcome {
            label: "NoFault",
            log_probability: (1.0 - p).ln(),
            nqubit: 2,
        });

        let branch = p / 15.0;
        for label in LABELS {
            outcomes.push(DepolarizingFaultOutcome {
                label,
                log_probability: branch.ln(),
                nqubit: 2,
            });
        }

        outcomes
    }

    fn apply_noise_to_gate(
        rng: &mut NoiseRng<PecosRng>,
        p_prep_threshold: u64,
        p_meas_threshold: u64,
        p1_threshold: u64,
        p2_threshold: u64,
        builder: &mut ByteMessageBuilder,
        gate: &Gate,
        // Tracks the fault site unique identifier for the catalog
        next_fault_site_uid: &mut usize,
        // TODO Why do these need to be passed in instead of taken from self?
        sampled_fault_history_enabled: bool,
        sampled_fault_history: &mut Vec<DepolarizingSampledFault>,
        replay_outcomes_by_site: Option<&BTreeMap<usize, u8>>,
    ) {
        let mut sampled_outcome: Option<(usize, u8, &'static str)> = None;

        match gate.gate_type {
            GateType::DetectLeaked | GateType::DetectLost | GateType::DetectLeakedLost => {
                builder.add_gate_command(gate);
            }
            GateType::X
            | GateType::Z
            | GateType::Y
            | GateType::SX
            | GateType::SXdg
            | GateType::SY
            | GateType::SYdg
            | GateType::SZ
            | GateType::SZdg
            | GateType::H
            | GateType::F
            | GateType::Fdg
            | GateType::RX
            | GateType::RY
            | GateType::RZ
            | GateType::T
            | GateType::Tdg
            | GateType::U
            | GateType::RXY1Q => {
                NoiseUtils::add_gate_to_builder(builder, gate);
                trace!("Applying single-qubit gate with possible fault");
                // Apply noise after the gate and cache the noise event
                let site_uid = *next_fault_site_uid;
                *next_fault_site_uid += 1;
                // While replaying, every site is forced (absent sites force no-fault) so no RNG is consumed.
                let forced_outcome = replay_outcomes_by_site
                    .map(|replay| replay.get(&site_uid).copied().unwrap_or(0));
                if let Some((outcome_index, outcome_label)) =
                    Self::apply_sq_faults(rng, p1_threshold, builder, gate, forced_outcome)
                {
                    sampled_outcome = Some((site_uid, outcome_index, outcome_label));
                }
            }
            GateType::CX
            | GateType::CY
            | GateType::CZ
            | GateType::CH
            | GateType::CS
            | GateType::CSdg
            | GateType::SXX
            | GateType::SXXdg
            | GateType::SYY
            | GateType::SYYdg
            | GateType::SZZ
            | GateType::SZZdg
            | GateType::SWAP
            | GateType::RXYXY2Q
            | GateType::RXX
            | GateType::RYY
            | GateType::RZZ
            | GateType::RXXRYYRZZ
            | GateType::U2q => {
                // Apply ideal gate
                NoiseUtils::add_gate_to_builder(builder, gate);
                trace!("Applying two-qubit gate with possible fault");
                // Applying noise after the gate and cache the noise event
                Self::apply_tq_faults(
                    rng,
                    p2_threshold,
                    builder,
                    gate,
                    next_fault_site_uid,
                    sampled_fault_history_enabled,
                    sampled_fault_history,
                    replay_outcomes_by_site,
                );
            }
            GateType::CCX | GateType::CCZ => {
                NoiseUtils::add_gate_to_builder(builder, gate);
                trace!("Applying three-qubit gate with possible fault");
                // Apply noise after the gate and cache the noise event
                Self::apply_tq_faults(
                    rng,
                    p2_threshold,
                    builder,
                    gate,
                    next_fault_site_uid,
                    sampled_fault_history_enabled,
                    sampled_fault_history,
                    replay_outcomes_by_site,
                );
            }
            // Measure-and-prep draws the measurement-half fault only, so
            // every noise path (engines, DEM builders, eeg) models MPZ
            // identically; the prepare-half lands with the dedicated
            // measure-prepare channel across all of them at once.
            GateType::MPZ
            | GateType::MX
            | GateType::MZ
            | GateType::MeasureZLeaked
            | GateType::MeasureZLost
            | GateType::MeasureZLeakedLost
            | GateType::MeasureFree => {
                if gate.gate_type != GateType::MPZ {
                    trace!("Applying measurement with possible fault");
                }
                // Apply noise before the gate and cache the noise event
                let site_uid = *next_fault_site_uid;
                *next_fault_site_uid += 1;
                // While replaying, every site is forced (absent sites force no-fault) so no RNG is consumed.
                let forced_outcome = replay_outcomes_by_site
                    .map(|replay| replay.get(&site_uid).copied().unwrap_or(0));
                if let Some((outcome_index, outcome_label)) =
                    Self::apply_meas_faults(rng, p_meas_threshold, builder, gate, forced_outcome)
                {
                    sampled_outcome = Some((site_uid, outcome_index, outcome_label));
                }
                // Apply the ideal measurement
                NoiseUtils::add_gate_to_builder(builder, gate);
            }
            GateType::PX | GateType::PZ | GateType::QAlloc => {
                // Apply the ideal preparation gate
                NoiseUtils::add_gate_to_builder(builder, gate);
                trace!("Applying preparation with possible fault");
                // Apply noise after the prep and cache the noise event
                let site_uid = *next_fault_site_uid;
                *next_fault_site_uid += 1;
                // While replaying, every site is forced (absent sites force no-fault) so no RNG is consumed.
                let forced_outcome = replay_outcomes_by_site
                    .map(|replay| replay.get(&site_uid).copied().unwrap_or(0));
                if let Some((outcome_index, outcome_label)) =
                    Self::apply_prep_faults(rng, p_prep_threshold, builder, gate, forced_outcome)
                {
                    sampled_outcome = Some((site_uid, outcome_index, outcome_label));
                }
            }
            GateType::Channel => unreachable!("channel gates are rejected before noise is applied"),
            GateType::I
            | GateType::Idle
            | GateType::MeasCrosstalkLocalPayload
            | GateType::MeasCrosstalkGlobalPayload
            | GateType::QFree
            | GateType::Custom
            | GateType::TrackedPauliMeta => {
                // Just pass through with no added noise.
            }
        }

        if sampled_fault_history_enabled {
            if let Some((site_uid, outcome_index, outcome_label)) = sampled_outcome {
                sampled_fault_history.push(DepolarizingSampledFault {
                    site_uid,
                    outcome_index,
                    outcome_label,
                });
            }
        }
    }

    fn apply_prep_faults(
        rng: &mut NoiseRng<PecosRng>,
        p_prep_threshold: u64,
        builder: &mut ByteMessageBuilder,
        gate: &Gate,
        forced_outcome: Option<u8>,
    ) -> Option<(u8, &'static str)> {
        let apply_fault = match forced_outcome {
            Some(1) => true,
            Some(_) => false,
            None => rng.inner_mut().check_probability(p_prep_threshold),
        };

        if apply_fault {
            trace!("Applying prep fault on qubits {:?}", gate.qubits);
            match gate.gate_type {
                GateType::PX => {
                    NoiseUtils::apply_z(builder, *gate.qubits[0]);
                    return Some((1, "Z"));
                }
                _ => {
                    NoiseUtils::apply_x(builder, *gate.qubits[0]);
                    return Some((1, "X"));
                }
            }
        }
        None
    }

    fn apply_meas_faults(
        rng: &mut NoiseRng<PecosRng>,
        p_meas_threshold: u64,
        builder: &mut ByteMessageBuilder,
        gate: &Gate,
        forced_outcome: Option<u8>,
    ) -> Option<(u8, &'static str)> {
        let apply_fault = match forced_outcome {
            Some(1) => true,
            Some(_) => false,
            None => rng.inner_mut().check_probability(p_meas_threshold),
        };

        if apply_fault {
            trace!("Applying meas fault on qubits {:?}", gate.qubits);
            match gate.gate_type {
                GateType::MX => {
                    NoiseUtils::apply_z(builder, *gate.qubits[0]);
                    return Some((1, "Z"));
                }
                _ => {
                    NoiseUtils::apply_x(builder, *gate.qubits[0]);
                    return Some((1, "X"));
                }
            }
        }

        None
    }

    fn apply_sq_outcome(
        builder: &mut ByteMessageBuilder,
        gate: &Gate,
        outcome_index: u8,
    ) -> Option<(u8, &'static str)> {
        let qubit = gate.qubits[0];

        match outcome_index {
            1 => {
                NoiseUtils::apply_x(builder, *qubit);
                Some((1, "X"))
            }
            2 => {
                NoiseUtils::apply_y(builder, *qubit);
                Some((2, "Y"))
            }
            3 => {
                NoiseUtils::apply_z(builder, *qubit);
                Some((3, "Z"))
            }
            _ => None,
        }
    }

    fn apply_tq_outcome(
        builder: &mut ByteMessageBuilder,
        qubits: &[QubitId; 2],
        outcome_index: u8,
    ) -> Option<(u8, &'static str)> {
        let qubit0 = qubits[0];
        let qubit1 = qubits[1];

        match outcome_index {
            1 => {
                NoiseUtils::apply_x(builder, *qubit1);
                Some((1, "IX"))
            }
            2 => {
                NoiseUtils::apply_y(builder, *qubit1);
                Some((2, "IY"))
            }
            3 => {
                NoiseUtils::apply_z(builder, *qubit1);
                Some((3, "IZ"))
            }
            4 => {
                NoiseUtils::apply_x(builder, *qubit0);
                Some((4, "XI"))
            }
            5 => {
                NoiseUtils::apply_x(builder, *qubit0);
                NoiseUtils::apply_x(builder, *qubit1);
                Some((5, "XX"))
            }
            6 => {
                NoiseUtils::apply_x(builder, *qubit0);
                NoiseUtils::apply_y(builder, *qubit1);
                Some((6, "XY"))
            }
            7 => {
                NoiseUtils::apply_x(builder, *qubit0);
                NoiseUtils::apply_z(builder, *qubit1);
                Some((7, "XZ"))
            }
            8 => {
                NoiseUtils::apply_y(builder, *qubit0);
                Some((8, "YI"))
            }
            9 => {
                NoiseUtils::apply_y(builder, *qubit0);
                NoiseUtils::apply_x(builder, *qubit1);
                Some((9, "YX"))
            }
            10 => {
                NoiseUtils::apply_y(builder, *qubit0);
                NoiseUtils::apply_y(builder, *qubit1);
                Some((10, "YY"))
            }
            11 => {
                NoiseUtils::apply_y(builder, *qubit0);
                NoiseUtils::apply_z(builder, *qubit1);
                Some((11, "YZ"))
            }
            12 => {
                NoiseUtils::apply_z(builder, *qubit0);
                Some((12, "ZI"))
            }
            13 => {
                NoiseUtils::apply_z(builder, *qubit0);
                NoiseUtils::apply_x(builder, *qubit1);
                Some((13, "ZX"))
            }
            14 => {
                NoiseUtils::apply_z(builder, *qubit0);
                NoiseUtils::apply_y(builder, *qubit1);
                Some((14, "ZY"))
            }
            15 => {
                NoiseUtils::apply_z(builder, *qubit0);
                NoiseUtils::apply_z(builder, *qubit1);
                Some((15, "ZZ"))
            }
            _ => None,
        }
    }

    fn apply_sq_faults(
        rng: &mut NoiseRng<PecosRng>,
        p1_threshold: u64,
        builder: &mut ByteMessageBuilder,
        gate: &Gate,
        forced_outcome: Option<u8>,
    ) -> Option<(u8, &'static str)> {
        // A forced outcome (including a forced no-fault of 0) must skip the RNG
        // draw entirely, or replay would desync from the recorded history.
        let outcome_index = match forced_outcome {
            Some(outcome) => Some(outcome),
            None => rng.inner_mut().noise_sample_1q(p1_threshold).map(|v| v + 1),
        };
        outcome_index.and_then(|outcome| Self::apply_sq_outcome(builder, gate, outcome))
    }

    /// Keep catalog construction and execution on the same pair count.
    fn two_qubit_fault_site_count(gate: &Gate) -> usize {
        let pairs = gate.qubits.len() / 2;
        if matches!(gate.gate_type, GateType::CCX | GateType::CCZ) {
            pairs.min(1)
        } else {
            pairs
        }
    }

    fn apply_tq_faults(
        rng: &mut NoiseRng<PecosRng>,
        p2_threshold: u64,
        builder: &mut ByteMessageBuilder,
        gate: &Gate,
        next_fault_site_uid: &mut usize,
        sampled_fault_history_enabled: bool,
        sampled_fault_history: &mut Vec<DepolarizingSampledFault>,
        replay_outcomes_by_site: Option<&BTreeMap<usize, u8>>,
    ) {
        let pairs = gate.qubits.as_chunks::<2>().0;
        for qubits in &pairs[..Self::two_qubit_fault_site_count(gate)] {
            // Assign IDs even when no fault occurs, matching the catalog.
            let site_uid = *next_fault_site_uid;
            *next_fault_site_uid += 1;
            let outcome_index = match replay_outcomes_by_site {
                // Missing replay entries force identity without drawing randomness.
                Some(replay) => replay.get(&site_uid).copied().unwrap_or(0),
                None => rng
                    .inner_mut()
                    .noise_sample_2q(p2_threshold)
                    .map_or(0, |v| v + 1),
            };
            if let Some((outcome_index, outcome_label)) =
                Self::apply_tq_outcome(builder, qubits, outcome_index)
            {
                if sampled_fault_history_enabled {
                    sampled_fault_history.push(DepolarizingSampledFault {
                        site_uid,
                        outcome_index,
                        outcome_label,
                    });
                }
            }
        }
    }
}

impl NoiseModel for DepolarizingNoiseModel {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn set_sampled_fault_history_enabled(&mut self, enabled: bool) -> Result<(), PecosError> {
        self.set_sampled_fault_history_enabled(enabled);
        Ok(())
    }

    fn sampled_fault_history(&self) -> Result<crate::FaultHistory, PecosError> {
        Ok(self
            .sampled_fault_history()
            .map_or_else(Vec::new, <[_]>::to_vec)
            .into())
    }

    fn set_replay_fault_history(
        &mut self,
        history: Option<crate::FaultHistory>,
    ) -> Result<(), PecosError> {
        self.set_replay_fault_history(history.map(|history| history.as_depolarizing().to_vec()));
        Ok(())
    }

    fn clear_replay_fault_history(&mut self) -> Result<(), PecosError> {
        self.clear_replay_fault_history();
        Ok(())
    }

    fn build_fault_catalog_from_message(
        &self,
        input: &ByteMessage,
    ) -> Result<crate::FaultCatalog, PecosError> {
        self.build_fault_catalog_from_message(input).map(Into::into)
    }
}

impl RngManageable for DepolarizingNoiseModel {
    type Rng = PecosRng;

    fn set_rng(&mut self, rng: PecosRng) {
        self.rng = NoiseRng::new(rng);
    }

    fn rng(&self) -> &Self::Rng {
        self.rng.inner()
    }

    fn rng_mut(&mut self) -> &mut Self::Rng {
        self.rng.inner_mut()
    }
}

/// Builder for creating depolarizing noise models.
///
/// The retired descriptive probability setters are intentionally unavailable:
///
/// ```compile_fail
/// use pecos_engines::noise::DepolarizingNoiseModel;
/// let _ = DepolarizingNoiseModel::builder().with_single_qubit_probability(0.01);
/// ```
///
/// ```compile_fail
/// use pecos_engines::noise::DepolarizingNoiseModel;
/// let _ = DepolarizingNoiseModel::builder().with_two_qubit_probability(0.01);
/// ```
#[derive(Debug, Clone)]
pub struct DepolarizingNoiseModelBuilder {
    p_prep: Option<f64>,
    p_meas: Option<f64>,
    p1: Option<f64>,
    p2: Option<f64>,
    seed: Option<u64>,
    setter_error: Option<String>,
}

impl Default for DepolarizingNoiseModelBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl DepolarizingNoiseModelBuilder {
    /// Create a new builder
    #[must_use]
    pub fn new() -> Self {
        Self {
            p_prep: None,
            p_meas: None,
            p1: None,
            p2: None,
            seed: None,
            setter_error: None,
        }
    }

    /// Set the same probability for all error types
    ///
    /// This is a convenience method to set all probabilities to the same value.
    /// Invalid values are recorded and reported by `validate_configuration` or `try_build`.
    ///
    /// # Arguments
    /// * `probability` - The probability value to set for all error types
    #[must_use]
    pub fn with_uniform_probability(mut self, probability: f64) -> Self {
        if let Err(message) =
            ensure_probability_in_range(probability, "uniform depolarizing probability")
        {
            self.setter_error.get_or_insert(message);
            return self;
        }
        self.p_prep = Some(probability);
        self.p_meas = Some(probability);
        self.p1 = Some(probability);
        self.p2 = Some(probability);
        self
    }

    /// Set the probability of error during preparation
    #[must_use]
    pub fn with_p_prep(mut self, probability: f64) -> Self {
        self.p_prep = Some(probability);
        self
    }

    /// Set the probability of error during measurement
    #[must_use]
    pub fn with_p_meas(mut self, probability: f64) -> Self {
        self.p_meas = Some(probability);
        self
    }

    /// Set the probability of error after single-qubit gates
    #[must_use]
    pub fn with_p1(mut self, probability: f64) -> Self {
        self.p1 = Some(probability);
        self
    }

    /// Set the probability of error after two-qubit gates
    #[must_use]
    pub fn with_p2(mut self, probability: f64) -> Self {
        self.p2 = Some(probability);
        self
    }

    /// Set the seed for the random number generator
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Build the depolarizing noise model
    ///
    /// # Returns
    /// A `DepolarizingNoiseModel` instance
    ///
    /// # Panics
    /// Panics if any probabilities are not set or are not between 0 and 1.
    #[must_use]
    pub fn build(self) -> DepolarizingNoiseModel {
        self.try_build()
            .unwrap_or_else(|error| panic_on_noise_error(error))
    }

    fn configured_probabilities(&self) -> Result<[f64; 4], PecosError> {
        if let Some(error) = &self.setter_error {
            return Err(PecosError::Input(error.clone()));
        }
        Ok([
            self.p_prep.ok_or_else(|| {
                PecosError::Input("Preparation probability must be set".to_string())
            })?,
            self.p_meas.ok_or_else(|| {
                PecosError::Input("Measurement probability must be set".to_string())
            })?,
            self.p1.ok_or_else(|| {
                PecosError::Input("Single-qubit probability must be set".to_string())
            })?,
            self.p2.ok_or_else(|| {
                PecosError::Input("Two-qubit probability must be set".to_string())
            })?,
        ])
    }

    /// Check required fields and probability ranges without constructing a model.
    ///
    /// # Errors
    /// Returns `PecosError::Input` for the first missing field or invalid probability.
    pub fn validate_configuration(&self) -> Result<(), PecosError> {
        for (name, probability) in ["p_prep", "p_meas", "p1", "p2"]
            .into_iter()
            .zip(self.configured_probabilities()?)
        {
            DepolarizingNoiseModel::try_validate_probability(probability, name)?;
        }
        Ok(())
    }

    /// Build a model, reporting missing fields and invalid probabilities.
    ///
    /// # Errors
    /// Returns `PecosError::Input` for the first missing field or invalid probability.
    pub fn try_build(self) -> Result<DepolarizingNoiseModel, PecosError> {
        let [p_prep, p_meas, p1, p2] = self.configured_probabilities()?;
        let mut noise = DepolarizingNoiseModel::try_new(p_prep, p_meas, p1, p2)?;

        // Set the seed if provided
        if let Some(seed) = self.seed {
            // Use RngManageable::set_seed directly
            noise.set_seed(seed);
        }

        Ok(noise)
    }
}

impl crate::noise::IntoNoiseModel for DepolarizingNoiseModelBuilder {
    fn into_noise_model(self) -> Result<Box<dyn crate::noise::NoiseModel>, PecosError> {
        Ok(Box::new(self.try_build()?))
    }
}

impl ControlEngine for DepolarizingNoiseModel {
    type Input = ByteMessage;
    type Output = ByteMessage;
    type EngineInput = ByteMessage;
    type EngineOutput = ByteMessage;

    fn start(
        &mut self,
        input: Self::Input,
    ) -> Result<EngineStage<Self::EngineInput, Self::Output>, PecosError> {
        // For quantum operations, apply gate noise
        trace!("DepolarizingNoise::start - applying noise to quantum operations");

        self.scratch_gates.clear();
        input
            .quantum_ops_into(&mut self.scratch_gates)
            .map_err(|e| PecosError::Input(format!("Failed to parse quantum operations: {e}")))?;

        if self.scratch_gates.iter().any(Gate::is_channel) {
            return Err(Self::channel_gate_error());
        }

        self.sampled_fault_history = None;

        // Initialize an empty fault catalog
        if self.catalog_faults_enabled {
            self.catalog = Some(Self::build_fault_catalog_from_gates(
                &self,
                &self.scratch_gates,
            ));
        } else {
            self.catalog = None;
        }

        if self.p_prep_threshold == 0
            && self.p_meas_threshold == 0
            && self.p1_threshold == 0
            && self.p2_threshold == 0
            // Also check if there is no replay fault history, in which case we can skip processing
            && self.replay_fault_history.is_none()
        {
            return Ok(EngineStage::NeedsProcessing(input));
        }

        self.scratch_builder.reset();
        let _ = self.scratch_builder.for_quantum_operations();

        let p_prep_threshold = self.p_prep_threshold;
        let p_meas_threshold = self.p_meas_threshold;
        let p1_threshold = self.p1_threshold;
        let p2_threshold = self.p2_threshold;
        let rng = &mut self.rng;
        let builder = &mut self.scratch_builder;
        let mut sampled_fault_history = Vec::new();
        let mut next_fault_site_uid = 0_usize;

        // Get the replay history
        let replay_outcomes_by_site = self.replay_fault_history.as_ref().map(|history| {
            history
                .iter()
                .map(|fault| (fault.site_uid, fault.outcome_index))
                .collect::<BTreeMap<usize, u8>>()
        });

        for gate in &self.scratch_gates {
            Self::apply_noise_to_gate(
                rng,
                p_prep_threshold,
                p_meas_threshold,
                p1_threshold,
                p2_threshold,
                builder,
                gate,
                &mut next_fault_site_uid,
                self.sampled_fault_history_enabled,
                &mut sampled_fault_history,
                replay_outcomes_by_site.as_ref(),
            );
        }

        self.sampled_fault_history = if self.sampled_fault_history_enabled {
            Some(sampled_fault_history)
        } else {
            None
        };

        let noisy_gates = self.scratch_builder.build();

        // Return the noisy operations
        Ok(EngineStage::NeedsProcessing(noisy_gates))
    }

    fn continue_processing(
        &mut self,
        result: Self::EngineOutput,
    ) -> Result<EngineStage<Self::EngineInput, Self::Output>, PecosError> {
        // This noise model doesn't directly modify measurement results, just pass through
        trace!("DepolarizingNoise::continue_processing - passing through measurement results");
        Ok(EngineStage::Complete(result))
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        // No state to reset
        self.catalog = None;
        self.sampled_fault_history = None;
        self.replay_fault_history = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_system::{ControlEngine, EngineStage};
    use crate::faults::{FaultCatalog, FaultHistory};

    // These helpers keep concrete values at the noise-model boundary while the
    // catalog behavior itself is tested through the generic fault API.
    fn generic_catalog(catalog: &DepolarizingFaultCatalog) -> FaultCatalog {
        catalog.clone().into()
    }

    fn generic_history(history: &[DepolarizingSampledFault]) -> FaultHistory {
        history.to_vec().into()
    }

    #[test]
    fn diagonal_gates_preserve_reference_fault_streams() {
        for seed in 0..32 {
            for (gate, reference_gate) in [
                (
                    Gate::ccz(&[(0, 1, 2), (3, 4, 5)]),
                    Gate::ccx(&[(0, 1, 2), (3, 4, 5)]),
                ),
                (Gate::cs(&[(0, 1), (2, 3)]), Gate::cz(&[(0, 1), (2, 3)])),
                (Gate::csdg(&[(0, 1), (2, 3)]), Gate::cz(&[(0, 1), (2, 3)])),
            ] {
                let mut noise = DepolarizingNoiseModel::new(0.0, 0.0, 0.0, 1.0);
                noise.set_seed(seed);
                let mut reference = noise.clone();
                let mut actual = ByteMessage::quantum_operations_builder();
                actual.add_gate_command(&gate);
                actual.cx(&[(6, 7)]);
                let mut expected = ByteMessage::quantum_operations_builder();
                expected.add_gate_command(&reference_gate);
                expected.cx(&[(6, 7)]);
                let EngineStage::NeedsProcessing(actual) = noise.start(actual.build()).unwrap()
                else {
                    panic!("expected processing");
                };
                let EngineStage::NeedsProcessing(expected) =
                    reference.start(expected.build()).unwrap()
                else {
                    panic!("expected processing");
                };
                assert_eq!(
                    actual.quantum_ops().unwrap()[1..],
                    expected.quantum_ops().unwrap()[1..]
                );
            }
        }
    }

    #[test]
    fn test_ccx_faults_retain_first_pair_behavior() {
        for seed in 0..16 {
            for triples in [vec![(0, 1, 2)], vec![(0, 1, 2), (3, 4, 5)]] {
                let mut noise = DepolarizingNoiseModel::new(0.0, 0.0, 0.0, 1.0);
                noise.set_seed(seed);
                let mut reference = noise.clone();
                let mut ccx = ByteMessage::quantum_operations_builder();
                ccx.add_gate_command(&Gate::ccx(&triples));
                ccx.cx(&[(6, 7)]);
                let mut cx = ByteMessage::quantum_operations_builder();
                cx.cx(&[(0, 1)]);
                cx.cx(&[(6, 7)]);
                let EngineStage::NeedsProcessing(actual) = noise.start(ccx.build()).unwrap() else {
                    panic!("Expected NeedsProcessing stage");
                };
                let EngineStage::NeedsProcessing(expected) = reference.start(cx.build()).unwrap()
                else {
                    panic!("Expected NeedsProcessing stage");
                };
                // The following CX also verifies that CCX consumed only one fault draw.
                assert_eq!(
                    actual.quantum_ops().unwrap()[1..],
                    expected.quantum_ops().unwrap()[1..]
                );
            }
        }
    }

    #[test]
    fn test_batched_two_qubit_faults_are_independent() {
        fn sample(seed: u64, gates: &[Gate]) -> (ByteMessage, Vec<DepolarizingSampledFault>) {
            let mut noise = DepolarizingNoiseModel::new_uniform(0.5);
            noise.set_seed(seed);
            let mut output = ByteMessage::quantum_operations_builder();
            let mut next_site = 0;
            let mut history = Vec::new();
            for gate in gates {
                DepolarizingNoiseModel::apply_tq_faults(
                    &mut noise.rng,
                    noise.p2_threshold,
                    &mut output,
                    gate,
                    &mut next_site,
                    true,
                    &mut history,
                    None,
                );
            }
            (output.build(), history)
        }
        for seed in 0..100 {
            let batched = [Gate::cx(&[(0, 1), (2, 3)]), Gate::cx(&[(4, 5)])];
            let separate = [
                Gate::cx(&[(0, 1)]),
                Gate::cx(&[(2, 3)]),
                Gate::cx(&[(4, 5)]),
            ];
            let (batched_output, batched_history) = sample(seed, &batched);
            let (separate_output, separate_history) = sample(seed, &separate);
            assert_eq!(batched_output.as_bytes(), separate_output.as_bytes());
            assert_eq!(batched_history, separate_history);
        }
    }

    #[test]
    fn batched_pair_catalog_and_forced_replay_agree() {
        let mut noise = DepolarizingNoiseModel::new_uniform(0.5);
        let gate = Gate::cx(&[(0, 1), (2, 3)]);
        let catalog = noise.build_fault_catalog_from_gates(&[gate.clone()]);
        assert_eq!(catalog.sites.len(), 2);
        assert_eq!(catalog.sites[0].qubits, vec![0, 1]);
        assert_eq!(catalog.sites[1].qubits, vec![2, 3]);
        assert_eq!(catalog.sites[0].uid, 0);
        assert_eq!(catalog.sites[1].uid, 1);

        // Force only the second pair. The missing first entry means identity.
        let replay = BTreeMap::from([(1, 4)]); // XI on pair (2, 3).
        let mut expected_rng = noise.rng.clone();
        let mut output = ByteMessage::quantum_operations_builder();
        let mut next_site = 0;
        let mut history = Vec::new();
        DepolarizingNoiseModel::apply_tq_faults(
            &mut noise.rng,
            noise.p2_threshold,
            &mut output,
            &gate,
            &mut next_site,
            true,
            &mut history,
            Some(&replay),
        );
        let expected = ByteMessage::quantum_operations_builder().x(&[2]).build();
        assert_eq!(output.build().as_bytes(), expected.as_bytes());
        assert_eq!(next_site, 2);
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].site_uid, catalog.sites[1].uid);
        assert_eq!(history[0].outcome_index, 4);
        assert_eq!(
            noise.rng.inner_mut().next_u64(),
            expected_rng.inner_mut().next_u64()
        );
    }

    #[test]
    fn test_probabilities_getter_and_setter() {
        // Create a noise model with initial probabilities
        let mut noise = DepolarizingNoiseModel::new(0.01, 0.02, 0.03, 0.04);

        // Check initial probabilities
        let (p_prep, p_meas, p1, p2) = noise.probabilities();
        assert!((p_prep - 0.01).abs() < f64::EPSILON);
        assert!((p_meas - 0.02).abs() < f64::EPSILON);
        assert!((p1 - 0.03).abs() < f64::EPSILON);
        assert!((p2 - 0.04).abs() < f64::EPSILON);

        // Update probabilities and check they were updated
        noise.set_probabilities(0.05, 0.06, 0.07, 0.08);
        let (p_prep, p_meas, p1, p2) = noise.probabilities();
        assert!((p_prep - 0.05).abs() < f64::EPSILON);
        assert!((p_meas - 0.06).abs() < f64::EPSILON);
        assert!((p1 - 0.07).abs() < f64::EPSILON);
        assert!((p2 - 0.08).abs() < f64::EPSILON);
    }

    #[test]
    fn test_uniform_probability() {
        // Test the uniform probability constructor
        let noise = DepolarizingNoiseModel::new_uniform(0.05);
        let (p_prep, p_meas, p1, p2) = noise.probabilities();
        assert!((p_prep - 0.05).abs() < f64::EPSILON);
        assert!((p_meas - 0.05).abs() < f64::EPSILON);
        assert!((p1 - 0.05).abs() < f64::EPSILON);
        assert!((p2 - 0.05).abs() < f64::EPSILON);

        // Test the uniform probability setter
        let mut noise = DepolarizingNoiseModel::new(0.01, 0.02, 0.03, 0.04);
        noise.set_uniform_probability(0.07);
        let (p_prep, p_meas, p1, p2) = noise.probabilities();
        assert!((p_prep - 0.07).abs() < f64::EPSILON);
        assert!((p_meas - 0.07).abs() < f64::EPSILON);
        assert!((p1 - 0.07).abs() < f64::EPSILON);
        assert!((p2 - 0.07).abs() < f64::EPSILON);
    }

    #[test]
    #[should_panic(expected = "p1 must be between 0.0 and 1.0")]
    fn test_invalid_probability_panics() {
        let mut noise = DepolarizingNoiseModel::new(0.1, 0.2, 0.3, 0.4);
        noise.set_probabilities(0.1, 0.2, 1.1, 0.4); // Should panic
    }

    #[test]
    fn test_builder() {
        // Create a noise model with the builder
        let mut noise = DepolarizingNoiseModel::builder()
            .with_p_prep(0.1)
            .with_p_meas(0.2)
            .with_p1(0.3)
            .with_p2(0.4)
            .build();

        // Create a direct instance with the same probabilities
        let mut direct_noise = DepolarizingNoiseModel::new(0.1, 0.2, 0.3, 0.4);

        // Create a simple message for testing
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.x(&[0]);
        let input = builder.build();

        // Process using the ControlEngine API instead of the old apply_noise method
        let result1 = noise
            .start(input.clone())
            .expect("Builder-created noise model failed");
        let result2 = direct_noise
            .start(input)
            .expect("Directly created noise model failed");

        // Verify we got a valid result that needs processing
        match result1 {
            EngineStage::NeedsProcessing(_) => (),
            EngineStage::Complete(_) => panic!("Expected NeedsProcessing stage"),
        }

        match result2 {
            EngineStage::NeedsProcessing(_) => (),
            EngineStage::Complete(_) => panic!("Expected NeedsProcessing stage"),
        }
    }

    #[test]
    fn test_builder_with_uniform_probability() {
        // Create a noise model with the builder using uniform probability
        let noise = DepolarizingNoiseModel::builder()
            .with_uniform_probability(0.05)
            .build();

        // Create a direct instance with the same uniform probability
        let direct_noise = DepolarizingNoiseModel::new_uniform(0.05);

        // Check that probabilities match
        let (p_prep1, p_meas1, p1_1, p2_1) = direct_noise.probabilities();

        // Get the boxed noise model's probabilities using any_ref downcast
        let noise_ref = noise
            .as_any()
            .downcast_ref::<DepolarizingNoiseModel>()
            .unwrap();
        let (p_prep2, p_meas2, p1_2, p2_2) = noise_ref.probabilities();

        assert!((p_prep1 - p_prep2).abs() < f64::EPSILON);
        assert!((p_meas1 - p_meas2).abs() < f64::EPSILON);
        assert!((p1_1 - p1_2).abs() < f64::EPSILON);
        assert!((p2_1 - p2_2).abs() < f64::EPSILON);
    }

    #[test]
    fn test_as_any_methods() {
        // Create a noise model
        let mut noise = DepolarizingNoiseModel::new(0.1, 0.2, 0.3, 0.4);

        // Test as_any for type checking
        assert!(noise.as_any().is::<DepolarizingNoiseModel>());

        // Test as_any_mut for downcasting and modifying
        let downcast_noise = noise
            .as_any_mut()
            .downcast_mut::<DepolarizingNoiseModel>()
            .unwrap();
        downcast_noise.set_probabilities(0.5, 0.5, 0.5, 0.5);

        let (p_prep, p_meas, p1, p2) = noise.probabilities();
        assert!((p_prep - 0.5).abs() < f64::EPSILON);
        assert!((p_meas - 0.5).abs() < f64::EPSILON);
        assert!((p1 - 0.5).abs() < f64::EPSILON);
        assert!((p2 - 0.5).abs() < f64::EPSILON);
    }

    // Captured gate order and randomness retained; bytes migrated to version 8.
    // This sequence contains no angle words; the version, gate headers and byte sizes changed.
    #[test]
    fn field_name_setters_match_captured_alias_gate_sequence() {
        let mut noise = DepolarizingNoiseModel::builder()
            .with_p_prep(0.0)
            .with_p_meas(0.0)
            .with_p1(1.0)
            .with_p2(1.0)
            .with_seed(0x5eed)
            .build();

        let mut builder = ByteMessage::quantum_operations_builder();
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);

        let EngineStage::NeedsProcessing(output) = noise.start(builder.build()).unwrap() else {
            panic!("noise model unexpectedly completed");
        };
        assert_eq!(
            output.as_bytes(),
            [
                83, 67, 69, 80, 8, 0, 0, 0, 4, 0, 0, 0, 100, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 1,
                0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
                0, 0, 0, 0, 10, 0, 0, 0, 16, 0, 0, 0, 50, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                0, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
            ]
        );
    }

    #[test]
    fn test_builder_with_probability() {
        // Create a noise model with the builder
        let mut noise = DepolarizingNoiseModel::builder()
            .with_p_prep(0.01)
            .with_p_meas(0.02)
            .with_p1(0.03)
            .with_p2(0.04)
            .build();

        // Create a direct instance with the same probabilities
        let mut direct_noise = DepolarizingNoiseModel::new(0.01, 0.02, 0.03, 0.04);

        // Create a simple quantum operations message for testing
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.x(&[0]);
        let input = builder.build();

        // Process using the ControlEngine API instead of the old apply_noise method
        let result1 = noise
            .start(input.clone())
            .expect("Builder-created noise model failed");
        let result2 = direct_noise
            .start(input)
            .expect("Directly created noise model failed");

        // Verify we got a valid result that needs processing
        match result1 {
            EngineStage::NeedsProcessing(_) => (),
            EngineStage::Complete(_) => panic!("Expected NeedsProcessing stage"),
        }

        match result2 {
            EngineStage::NeedsProcessing(_) => (),
            EngineStage::Complete(_) => panic!("Expected NeedsProcessing stage"),
        }
    }

    #[test]
    fn test_fault_catalog_from_message_basic_attributes() {
        // Check that the catalog has the correct information stored
        // in it from a very simple circuit
        let noise = DepolarizingNoiseModel::new(0.1, 0.2, 0.3, 0.4);

        // Build a simple circuit
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.pz(&[0]);
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);
        builder.mz(&[1]);

        let msg = builder.build();

        // Try to build the catalog
        let catalog = noise
            .build_fault_catalog_from_message(&msg)
            .expect("catalog generation should succeed");

        // Check that the catalog has the correct information stored
        assert_eq!(catalog.sites.len(), 4);

        // Check that the sites have the correct kind
        assert_eq!(catalog.sites[0].kind, DepolarizingFaultSiteKind::Prep);
        assert_eq!(
            catalog.sites[1].kind,
            DepolarizingFaultSiteKind::SingleQubit
        );
        assert_eq!(catalog.sites[2].kind, DepolarizingFaultSiteKind::TwoQubit);
        assert_eq!(catalog.sites[3].kind, DepolarizingFaultSiteKind::Meas);

        // Check that the sites have the correct unique ids
        assert_eq!(catalog.sites[0].uid, 0);
        assert_eq!(catalog.sites[1].uid, 1);
        assert_eq!(catalog.sites[2].uid, 2);
        assert_eq!(catalog.sites[3].uid, 3);

        // Check that the gates have been indexed correct
        assert_eq!(catalog.sites[0].gate_index, 0);
        assert_eq!(catalog.sites[1].gate_index, 1);
        assert_eq!(catalog.sites[2].gate_index, 2);
        assert_eq!(catalog.sites[3].gate_index, 3);

        // Check that the gate types have been indexed correctly
        assert_eq!(catalog.sites[0].gate_type, GateType::PZ);
        assert_eq!(catalog.sites[1].gate_type, GateType::X);
        assert_eq!(catalog.sites[2].gate_type, GateType::CX);
        assert_eq!(catalog.sites[3].gate_type, GateType::MZ);

        // Check that the qubits are stored correctly
        assert_eq!(catalog.sites[0].qubits, vec![0]);
        assert_eq!(catalog.sites[1].qubits, vec![0]);
        assert_eq!(catalog.sites[2].qubits, vec![0, 1]);
        assert_eq!(catalog.sites[3].qubits, vec![1]);

        // Check that the outcomes are correct
        assert_eq!(catalog.sites[0].outcomes.len(), 2);
        assert_eq!(catalog.sites[1].outcomes.len(), 4);
        assert_eq!(catalog.sites[2].outcomes.len(), 16);
        assert_eq!(catalog.sites[3].outcomes.len(), 2);

        assert_eq!(catalog.sites[0].outcomes[0].label, "NoFault");
        assert_eq!(catalog.sites[0].outcomes[1].label, "X");

        assert_eq!(catalog.sites[1].outcomes[0].label, "NoFault");
        assert_eq!(catalog.sites[1].outcomes[1].label, "X");
        assert_eq!(catalog.sites[1].outcomes[2].label, "Y");
        assert_eq!(catalog.sites[1].outcomes[3].label, "Z");

        assert_eq!(catalog.sites[2].outcomes[0].label, "NoFault");
        assert_eq!(catalog.sites[2].outcomes[1].label, "IX");
        assert_eq!(catalog.sites[2].outcomes[2].label, "IY");
        assert_eq!(catalog.sites[2].outcomes[3].label, "IZ");
        assert_eq!(catalog.sites[2].outcomes[4].label, "XI");
        assert_eq!(catalog.sites[2].outcomes[5].label, "XX");
        assert_eq!(catalog.sites[2].outcomes[6].label, "XY");
        assert_eq!(catalog.sites[2].outcomes[7].label, "XZ");
        assert_eq!(catalog.sites[2].outcomes[8].label, "YI");
        assert_eq!(catalog.sites[2].outcomes[9].label, "YX");
        assert_eq!(catalog.sites[2].outcomes[10].label, "YY");
        assert_eq!(catalog.sites[2].outcomes[11].label, "YZ");
        assert_eq!(catalog.sites[2].outcomes[12].label, "ZI");
        assert_eq!(catalog.sites[2].outcomes[13].label, "ZX");
        assert_eq!(catalog.sites[2].outcomes[14].label, "ZY");
        assert_eq!(catalog.sites[2].outcomes[15].label, "ZZ");
    }

    #[test]
    fn test_fault_catalog_probabilities_sum_to_one() {
        // Checks that all the fault catalog outcomes
        // sum to 1
        let noise = DepolarizingNoiseModel::new(0.1, 0.2, 0.3, 0.45);

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);
        builder.mz(&[1]);
        builder.pz(&[2]);

        let msg = builder.build();
        let catalog = noise
            .build_fault_catalog_from_message(&msg)
            .expect("catalog generation should succeed");

        for site in catalog.sites.iter() {
            let sum: f64 = site.outcomes.iter().map(|o| o.probability()).sum();
            assert!((sum - 1.0).abs() < 1e-12, "outcomes must sum to one");
            // Check that the first outcome is always NoFault
            assert_eq!(site.outcomes[0].label, "NoFault");
        }
    }

    #[test]
    fn test_fault_catalog_capture_in_start() {
        // Check that the fault catalog is captured when enabled
        let mut noise = DepolarizingNoiseModel::new_uniform(0.0);
        noise.set_catalog_faults_enabled(true);

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);
        let msg = builder.build();

        let _ = noise.start(msg).expect("noise start should succeed");

        let catalog = noise
            .fault_catalog()
            .expect("catalog should be captured when enabled");
        assert_eq!(catalog.sites.len(), 2);
    }

    #[test]
    fn test_sampled_fault_history_tracks_non_identity_faults() {
        // Checks that when you force errors, they are correctly cached in the sampled fault history
        // TODO Check what this test is doing
        let mut noise = DepolarizingNoiseModel::new_uniform(1.0);
        noise.set_seed(7);
        noise.set_sampled_fault_history_enabled(true);

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.pz(&[0]);
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);
        builder.mz(&[1]);
        let msg = builder.build();

        let _ = noise.start(msg).expect("noise start should succeed");

        let history = noise
            .sampled_fault_history()
            .expect("sampled fault history should exist when enabled");
        assert_eq!(history.len(), 4);
        assert_eq!(history[0].site_uid, 0);
        assert_eq!(history[0].outcome_label, "X");
        assert_eq!(history[1].site_uid, 1);
        assert!(matches!(history[1].outcome_label, "X" | "Y" | "Z"));
        assert_eq!(history[2].site_uid, 2);
        assert_eq!(history[3].site_uid, 3);
        assert_eq!(history[3].outcome_label, "X");
    }

    #[test]
    fn test_replay_fault_history_forces_specified_outcome() {
        // Test that if we specify a fault history, then that is the one that
        // is executed on replay
        let mut noise = DepolarizingNoiseModel::new_uniform(0.0);
        noise.set_sampled_fault_history_enabled(true);
        noise.set_replay_fault_history(Some(vec![DepolarizingSampledFault {
            site_uid: 0,
            outcome_index: 5,
            outcome_label: "XX",
        }]));

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.cx(&[(0, 1)]);
        let msg = builder.build();

        let _ = noise.start(msg).expect("noise start should succeed");

        let history = noise
            .sampled_fault_history()
            .expect("history should exist when enabled");
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].site_uid, 0);
        assert_eq!(history[0].outcome_index, 5);
        assert_eq!(history[0].outcome_label, "XX");
    }

    #[test]
    fn test_replay_fault_history_uses_expected_site_indices() {
        // Check a more complex replay history with multiple sites
        // and with skipped fault sites
        let mut noise = DepolarizingNoiseModel::new_uniform(0.0);
        noise.set_sampled_fault_history_enabled(true);

        noise.set_replay_fault_history(Some(vec![
            DepolarizingSampledFault {
                site_uid: 0,
                outcome_index: 1,
                outcome_label: "X",
            },
            DepolarizingSampledFault {
                site_uid: 2,
                outcome_index: 15,
                outcome_label: "ZZ",
            },
            DepolarizingSampledFault {
                site_uid: 3,
                outcome_index: 1,
                outcome_label: "X",
            },
        ]));

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.pz(&[0]);
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);
        builder.mz(&[1]);
        let msg = builder.build();

        let _ = noise.start(msg).expect("noise start should succeed");

        let history = noise
            .sampled_fault_history()
            .expect("history should exist when enabled");
        assert_eq!(history.len(), 3);
        assert_eq!(history[0].site_uid, 0);
        assert_eq!(history[1].site_uid, 2);
        assert_eq!(history[2].site_uid, 3);
        assert_eq!(history[0].outcome_label, "X");
        assert_eq!(history[1].outcome_label, "ZZ");
        assert_eq!(history[2].outcome_label, "X");
    }

    #[test]
    fn test_sampled_and_replayed_histories_match() {
        // Checks that if we sample a fault history and then replay it, we get the same history back
        let mut source = DepolarizingNoiseModel::new_uniform(0.5);
        source.set_seed(11);
        source.set_sampled_fault_history_enabled(true);

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.pz(&[0]);
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);
        builder.mz(&[1]);
        let msg = builder.build();

        let _ = source
            .start(msg.clone())
            .expect("source start should succeed");
        let sampled_history = source
            .sampled_fault_history()
            .expect("sampled history should exist")
            .to_vec();

        let mut replay = DepolarizingNoiseModel::new_uniform(0.0);
        replay.set_sampled_fault_history_enabled(true);
        replay.set_replay_fault_history(Some(sampled_history.clone()));
        let _ = replay.start(msg).expect("replay start should succeed");

        let replayed_history = replay
            .sampled_fault_history()
            .expect("replayed history should exist")
            .to_vec();

        assert_eq!(replayed_history, sampled_history);
    }

    #[test]
    fn test_catalog_derived_history_replay_is_repeatable() {
        let mut noise = DepolarizingNoiseModel::new_uniform(0.4);
        noise.set_sampled_fault_history_enabled(true);

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.pz(&[0]);
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);
        builder.mz(&[1]);
        let msg = builder.build();

        let catalog = noise
            .build_fault_catalog_from_message(&msg)
            .expect("catalog generation should succeed");

        let derived_history: Vec<DepolarizingSampledFault> = catalog
            .sites
            .iter()
            .filter_map(|site| {
                site.outcomes
                    .iter()
                    .enumerate()
                    .skip(1)
                    .find(|(_, outcome)| outcome.probability() > 0.0)
                    .and_then(|(idx, outcome)| {
                        u8::try_from(idx)
                            .ok()
                            .map(|outcome_index| DepolarizingSampledFault {
                                site_uid: site.uid,
                                outcome_index,
                                outcome_label: outcome.label,
                            })
                    })
            })
            .collect();

        assert_eq!(derived_history.len(), catalog.sites.len());

        noise.set_replay_fault_history(Some(derived_history.clone()));
        let first_stage = noise
            .start(msg.clone())
            .expect("first replay start should succeed");
        let first_noisy = match first_stage {
            EngineStage::NeedsProcessing(noisy) => noisy,
            EngineStage::Complete(_) => panic!("Expected NeedsProcessing stage"),
        };
        let first_history = noise
            .sampled_fault_history()
            .expect("first replay history should exist")
            .to_vec();

        noise.set_replay_fault_history(Some(derived_history));
        let second_stage = noise
            .start(msg)
            .expect("second replay start should succeed");
        let second_noisy = match second_stage {
            EngineStage::NeedsProcessing(noisy) => noisy,
            EngineStage::Complete(_) => panic!("Expected NeedsProcessing stage"),
        };
        let second_history = noise
            .sampled_fault_history()
            .expect("second replay history should exist")
            .to_vec();

        assert_eq!(first_noisy.as_bytes(), second_noisy.as_bytes());
        assert_eq!(first_history, second_history);
    }

    #[test]
    fn test_empty_replay_matches_no_fault_run_message() {
        // Ensures that an empty replay history produces the same output as a run with no faults
        let mut no_replay = DepolarizingNoiseModel::new_uniform(0.0);
        let mut with_empty_replay = DepolarizingNoiseModel::new_uniform(0.0);
        with_empty_replay.set_replay_fault_history(Some(Vec::new()));

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.pz(&[0]);
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);
        builder.mz(&[1]);
        let msg = builder.build();

        let stage_no_replay = no_replay
            .start(msg.clone())
            .expect("no-replay start should succeed");
        let out_no_replay = match stage_no_replay {
            EngineStage::NeedsProcessing(noisy) => noisy,
            EngineStage::Complete(_) => panic!("Expected NeedsProcessing stage"),
        };

        let stage_empty_replay = with_empty_replay
            .start(msg)
            .expect("empty-replay start should succeed");
        let out_empty_replay = match stage_empty_replay {
            EngineStage::NeedsProcessing(noisy) => noisy,
            EngineStage::Complete(_) => panic!("Expected NeedsProcessing stage"),
        };

        assert_eq!(out_no_replay.as_bytes(), out_empty_replay.as_bytes());
    }

    // Tests that sums of all possible fault histories add to 1
    #[test]
    fn test_fault_history_probability_sums_to_one() {
        // Specify a circuit
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.pz(&[0]);
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);
        builder.mz(&[1]);
        let msg = builder.build();

        // Build the noise model and fault catalog
        let source = DepolarizingNoiseModel::new_uniform(0.5);
        let catalog = source
            .build_fault_catalog_from_message(&msg)
            .expect("catalog generation should succeed");

        let mut prob = 0.0;
        for outcome1 in catalog.sites[0].outcomes.iter() {
            for outcome2 in catalog.sites[1].outcomes.iter() {
                for outcome3 in catalog.sites[2].outcomes.iter() {
                    for outcome4 in catalog.sites[3].outcomes.iter() {
                        let mut history = Vec::new();
                        if outcome1.label != "NoFault" {
                            let index = catalog.sites[0]
                                .outcomes
                                .iter()
                                .position(|o| o.label == outcome1.label)
                                .unwrap() as u8;
                            history.push(DepolarizingSampledFault {
                                site_uid: 0,
                                outcome_index: index,
                                outcome_label: &outcome1.label,
                            });
                        }
                        if outcome2.label != "NoFault" {
                            let index = catalog.sites[1]
                                .outcomes
                                .iter()
                                .position(|o| o.label == outcome2.label)
                                .unwrap() as u8;
                            history.push(DepolarizingSampledFault {
                                site_uid: 1,
                                outcome_index: index,
                                outcome_label: &outcome2.label,
                            });
                        }
                        if outcome3.label != "NoFault" {
                            let index = catalog.sites[2]
                                .outcomes
                                .iter()
                                .position(|o| o.label == outcome3.label)
                                .unwrap() as u8;
                            history.push(DepolarizingSampledFault {
                                site_uid: 2,
                                outcome_index: index,
                                outcome_label: &outcome3.label,
                            });
                        }
                        if outcome4.label != "NoFault" {
                            let index = catalog.sites[3]
                                .outcomes
                                .iter()
                                .position(|o| o.label == outcome4.label)
                                .unwrap() as u8;
                            history.push(DepolarizingSampledFault {
                                site_uid: 3,
                                outcome_index: index,
                                outcome_label: &outcome4.label,
                            });
                        }
                        let history_prob = generic_catalog(&catalog)
                            .fault_history_probability(&generic_history(&history));
                        prob += history_prob;
                    }
                }
            }
        }
        let tolerance = 1e-12;
        assert!(
            (prob - 1.0).abs() < tolerance,
            "total probability should sum to 1"
        );
    }

    // Tests that probabilities are correctly computed when compared to known examples
    #[test]
    fn test_fault_history_probability_computation() {
        // Specify a circuit
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.pz(&[0]);
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);
        builder.mz(&[1]);
        let msg = builder.build();

        // Create a noise model where no faults are allowed and
        // check that the probability of the empty history is 1
        // and any other histories have probability 0
        let source = DepolarizingNoiseModel::new_uniform(0.0);
        let catalog = source
            .build_fault_catalog_from_message(&msg)
            .expect("catalog generation should succeed");
        let empty_history: Vec<DepolarizingSampledFault> = Vec::new();

        let prob_empty =
            generic_catalog(&catalog).fault_history_probability(&generic_history(&empty_history));
        assert!(
            (prob_empty - 1.0).abs() < f64::EPSILON,
            "empty history should have probability 1"
        );

        let non_empty_history = vec![DepolarizingSampledFault {
            site_uid: 0,
            outcome_index: 1,
            outcome_label: "X",
        }];
        let prob_non_empty = generic_catalog(&catalog)
            .fault_history_probability(&generic_history(&non_empty_history));
        assert!(
            (prob_non_empty).abs() < f64::EPSILON,
            "non-empty history should have probability 0"
        );

        // Create a noise model where faults are forced
        // and check that the probability of the empty history is 0
        let source = DepolarizingNoiseModel::new_uniform(1.0);
        let catalog = source
            .build_fault_catalog_from_message(&msg)
            .expect("catalog generation should succeed");
        let empty_history: Vec<DepolarizingSampledFault> = Vec::new();

        let prob_empty =
            generic_catalog(&catalog).fault_history_probability(&generic_history(&empty_history));
        assert!(
            (prob_empty).abs() < f64::EPSILON,
            "empty history should have probability 0"
        );

        // Create a non-trivial noise model and check that the probability of a specified
        // history is computed correctly
        let source = DepolarizingNoiseModel::new(0.1, 0.2, 0.3, 0.4);
        let catalog = source
            .build_fault_catalog_from_message(&msg)
            .expect("catalog generation should succeed");

        let empty_history: Vec<DepolarizingSampledFault> = Vec::new();
        let prob_empty =
            generic_catalog(&catalog).fault_history_probability(&generic_history(&empty_history));
        assert!(
            (prob_empty - 0.9 * 0.8 * 0.7 * 0.6).abs() < f64::EPSILON,
            "empty history should have correct probability"
        );

        let history = vec![
            DepolarizingSampledFault {
                site_uid: 0,
                outcome_index: 1,
                outcome_label: "X",
            },
            DepolarizingSampledFault {
                site_uid: 1,
                outcome_index: 2,
                outcome_label: "Y",
            },
        ];
        let prob_history =
            generic_catalog(&catalog).fault_history_probability(&generic_history(&history));
        let expected_prob = 0.1 * 0.1 * 0.6 * 0.8;
        let tolerance = 1e-12;
        assert!(
            (prob_history - expected_prob).abs() < tolerance,
            "history should have correct probability"
        );
    }

    #[test]
    fn test_fault_history_probability_ratios() {
        let mut source = DepolarizingNoiseModel::new_uniform(0.5);
        source.set_seed(0);
        source.set_sampled_fault_history_enabled(true);

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.pz(&[0]);
        builder.x(&[0]);
        builder.cx(&[(0, 1)]);
        builder.mz(&[1]);
        let msg = builder.build();

        // Get the fault catalog
        let catalog = source
            .build_fault_catalog_from_message(&msg)
            .expect("catalog generation should succeed");

        // Get two history samples
        source
            .start(msg.clone())
            .expect("source start should succeed");
        let history1 = source
            .sampled_fault_history()
            .expect("sampled history should exist")
            .to_vec();
        source
            .start(msg.clone())
            .expect("source start should succeed");
        let history2 = source
            .sampled_fault_history()
            .expect("sampled history should exist")
            .to_vec();

        // Compute the probabilities & compare
        let catalog = generic_catalog(&catalog);
        let history1 = generic_history(&history1);
        let history2 = generic_history(&history2);
        let prob1 = catalog.fault_history_probability(&history1);
        let prob2 = catalog.fault_history_probability(&history2);

        let ratio = prob1 / prob2;

        let ratio_from_function = catalog.fault_histories_probability_ratio(&history1, &history2);

        assert!(
            (ratio - ratio_from_function).abs() < 1e-12,
            "ratios should match"
        );
    }
}
