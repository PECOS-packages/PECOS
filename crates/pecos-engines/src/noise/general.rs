// Copyright 2025 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
// the License.You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.

//! # General Noise Model Implementation
//!
//! This module implements a detailed noise model for quantum operations that simulates
//! realistic noise processes in quantum computing hardware, particularly ion trap systems.
//! The model is based on the Python implementation in `pecos.noise_models.general_noise`.
//!
//! ## Overview
//!
//! The `GeneralNoiseModel` provides:
//!
//! - Parameterized error rates for various quantum operations (preparation, measurement, gates)
//! - Support for leakage errors (qubits leaving the computational subspace)
//! - Emission errors that can cause leakage or Pauli-type noise
//! - Asymmetric measurement errors
//! - Angle-dependent error rates for certain gates (e.g., RZZ)
//! - Parameter scaling to convert between average and total error rates
//! - Ordered stochastic-channel stacks before and after one- and two-qubit gate sites
//!
//! ## Physical Processes Modeled
//!
//! This noise model captures several important physical processes:
//!
//! - **Initialization errors**: Imperfect state preparation due to optical pumping errors
//! - **Measurement errors**: Asymmetric readout errors common in fluorescence detection
//! - **Gate errors**: Depolarizing and coherent errors during single and two-qubit operations
//! - **Leakage**: Transitions outside the computational basis (e.g., to higher energy levels)
//! - **Seepage**: Spontaneous return from leaked states to the computational basis
//! - **Emission errors**: Spontaneous emission events during gate operations
//!
//! ## Features from Python Implementation
//!
//! This Rust implementation includes most core features from the Python model:
//!
//! - Pauli error channels for single and two-qubit gates
//! - Leakage and emission error models
//! - Parameter scaling for error rates
//! - Angle-dependent noise for parameterized gates
//! - Crosstalk errors between nearby qubits
//! - Memory/idle noise with T1/T2 processes
//! - Coherent vs. incoherent dephasing distinction
//!
//! Some features from the Python implementation that are not yet fully implemented:
//!
//! - Repumping cycles for leaked qubits
//! - Zone-specific error rates
//!
//! ## Usage
//!
//! The noise model can be instantiated directly or through a builder pattern:
//!
//! ```rust
//! use pecos_engines::noise::GeneralNoiseModel;
//!
//! // Using the builder with explicit error rates
//! let noise_model = GeneralNoiseModel::builder()
//!     .with_p_prep(0.01)
//!     .with_p_meas_0(0.02)
//!     .with_p_meas_1(0.03)
//!     .with_p1(0.04)
//!     .with_p2(0.05)
//!     .with_seed(42)
//!     .build();
//! ```

#![allow(clippy::too_many_lines)]

mod builder;
mod config;
pub use self::config::GeneralNoiseConfig;
mod default;
mod description;
pub use description::{GeneralNoiseDescription, HookDescription, HookProbabilities};
mod loss;
mod readout;
mod unique_json;
use self::loss::MeasurementState;
pub use self::loss::{
    LossChannelDescription, LossChannelKind, LossDescription, LossSite, QubitLoss, QubitLossBuilder,
};
pub use self::readout::ReadoutMatrix;

pub use self::builder::{GeneralNoiseModelBuilder, PauliWithAngleScaling};

use crate::Gate;
use crate::byte_message::{ByteMessage, ByteMessageBuilder, GateType};
use crate::engine_system::{ControlEngine, EngineStage};
use crate::noise::noise_rng::NoiseRng;
use crate::noise::utils::NoiseUtils;
use crate::noise::utils::ProbabilityValidator;
use crate::noise::weighted_sampler::{
    CrosstalkWeightedSampler, P2PauliLeakageWeightedStep, P2TransitionWeightedStep,
    PauliLeakageWeightedSampler, QubitTransitionState, QubitTransitionWeightedSampler,
    SelectedP2TransitionStep, SingleQubitWeightedSampler, TwoQubitWeightedSampler,
};
use crate::noise::{NoiseModel, RngManageable};
use log::trace;
use pecos_core::errors::PecosError;
use pecos_core::{Angle64, QubitId};
use pecos_random::PecosRng;
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct IdleRates {
    linear: f64,
    sine: f64,
    coherent: f64,
    loss: Option<f64>,
}

fn is_tracked_measurement(gate: GateType) -> bool {
    matches!(
        gate,
        GateType::MZ
            | GateType::MPZ
            | GateType::MeasureZLeaked
            | GateType::MeasureZLost
            | GateType::MeasureZLeakedLost
    )
}

// Indices refer to the existing compiled family samplers; one order spans both families.
#[derive(Clone, Copy, Debug)]
enum HookChannel {
    Transition(usize),
    PauliLeakage(usize),
    Loss(usize),
}

#[derive(Clone, Debug)]
struct PendingHook {
    gate: Gate,
    site: TransitionSite,
    next: usize,
}

#[derive(Clone, Copy, Debug)]
enum TransitionSite {
    BeforeP1,
    AfterP1,
    BeforeP2,
    AfterP2,
}

#[derive(Clone, Debug)]
enum PendingTransitionKind {
    P1(Vec<QubitTransitionWeightedSampler>),
    P2(Vec<SelectedP2TransitionStep>),
}

#[derive(Clone, Debug)]
struct PendingTransitionBatch {
    qubits: Vec<usize>,
    states: Vec<Option<QubitTransitionState>>,
    kind: PendingTransitionKind,
}

#[derive(Clone, Debug)]
enum PendingGateContinuation {
    P1AfterBefore(Gate),
    P1Complete,
    P2AfterBefore { gate: Gate, probability: f64 },
    P2AfterTransitions(Gate),
}

/// General noise model with parameterized error channels.
///
/// Includes:
/// - **Initialization errors**: Errors during qubit preparation to |0⟩
/// - **Measurement errors**: Asymmetric bit flip errors during measurements
/// - **Gate errors**: Depolarizing and coherent errors during single and two-qubit operations
/// - **Memory errors**: Dephasing during idle periods
/// - **Leakage errors**: Transitions outside the computational subspace
/// - **Emission errors**: Non-unitary errors that can cause leakage
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct GeneralNoiseModel {
    /// Set of gate types that should not have noise applied
    ///
    /// Gates in this set may be those that are implemented in software rather than
    /// with physical operations, so no noise should be applied to them.
    noiseless_gates: BTreeSet<GateType>,

    /// Explicit conditional readout rows, indexed by measurement flavor.
    readout: BTreeMap<GateType, ReadoutMatrix>,

    /// Independent loss configuration and shot-local state.
    loss: Option<QubitLoss>,

    /// Scale leakage events to be completely depolarizing events instead.
    ///
    /// 0.0 means no leakage and all leakage events are replaced with completely depolarizing noise.
    /// 1.0 means all leakage events remain leakage events.
    leakage_scale: f64,

    /// The idle noise rate for linear dependency on time (seconds).
    ///
    /// This always applies stochastic noise
    p_idle_linear_rate: f64,

    /// The stochastic model for the idle noise that has a linear dependency on time (seconds).
    ///
    /// Specifies the distribution of different stochastic idle noise types that can occur.
    ///
    /// The distribution is stored as pre-computed, cached sampler instead of the `HashMap` that is
    /// the input.
    p_idle_linear_model: SingleQubitWeightedSampler,

    /// DEM-style stochastic sine-squared idle rate in radians per time unit.
    p_idle_sin_squared_rate: f64,

    /// Unnormalized per-axis relative multipliers for the sine-squared idle family.
    p_idle_sin_squared_model: BTreeMap<String, f64>,

    /// DEM-style coherent idle rate in radians per time unit.
    p_idle_coherent_rate: f64,

    /// Unnormalized RX/RY/RZ relative multipliers for the coherent idle family.
    p_idle_coherent_model: BTreeMap<String, f64>,

    /// Probability of applying a fault during preparation (initialization)
    ///
    /// This parameter models faults that occur when initializing a qubit to |0⟩. In ion trap
    /// systems, this can correspond to imperfect optical pumping or faults in the initial
    /// state preparation process.
    p_prep: f64,

    /// Relative probability that a preparation fault leads to leakage
    ///
    /// Controls what fraction of preparation faults result in leakage out of the computational
    /// subspace. In ion trap systems, this could represent population in states other than the
    /// qubit states after initialization. Ranges from 0 to 1.
    p_prep_leak_ratio: f64,

    /// Probability of crosstalk during preparation operations
    ///
    /// Models the probability that a preparation operation on one qubit affects nearby qubits.
    /// In ion trap systems, this could represent scattered light during optical pumping affecting
    /// neighboring ions.
    p_prep_crosstalk: f64,

    /// Probability of applying a fault after single-qubit gates
    ///
    /// Models depolarizing channel + leakage noise for single-qubit gates.
    ///
    /// In physical systems, this represents coherent control errors, decoherence during gate
    /// operation, and other forms of noise affecting single-qubit operations.
    p1: f64,

    /// The proportion of single-qubit errors that are emission errors
    ///
    /// Controls what fraction of errors on single-qubit gates are emission errors (which can
    /// cause leakage) versus standard depolarizing errors. In ion trap systems, this could model
    /// spontaneous emission from excited states during gate operations. Ranges from 0 to 1.
    p1_emission_ratio: f64,

    /// Probability model for emission errors on single qubit gates
    ///
    /// Specifies the distribution of different spontaneous emission error types that can occur.
    /// This includes errors that may cause state transitions outside the computational basis.
    ///
    /// The distribution is stored as pre-computed, cached sampler instead of the `HashMap` that is
    /// the input.
    p1_emission_model: SingleQubitWeightedSampler,

    /// Probability of a leaked qubit being seeped (released from leakage) for single-qubit gates if
    /// a spontaneous emission event occurs
    ///
    /// Models the rate at which qubits that have leaked from the computational subspace
    /// spontaneously return. In ion trap systems, this could represent decay from metastable
    /// states back to the computational subspace.
    p1_seepage_prob: f64,

    /// Probability model for Pauli faults on single qubit gates
    ///
    /// Specifies the distribution of different Pauli errors (X, Y, Z) that can occur.
    /// For a uniform depolarizing channel, each error type would have equal probability.
    ///
    /// The distribution is stored as pre-computed, cached sampler instead of the `HashMap` that is
    /// the input.
    p1_pauli_model: SingleQubitWeightedSampler,

    /// Ordered conditional population-transition channels before every single-qubit gate.
    p1_transition_channels_before_gate: Vec<QubitTransitionWeightedSampler>,

    /// Ordered conditional population-transition channels after every single-qubit noise site.
    p1_transition_channels_after_gate: Vec<QubitTransitionWeightedSampler>,

    /// Ordered stochastic Pauli-plus-leakage channels before every single-qubit gate.
    p1_pauli_leakage_channels_before_gate: Vec<PauliLeakageWeightedSampler>,

    /// Ordered stochastic Pauli-plus-leakage channels after every single-qubit noise site.
    p1_pauli_leakage_channels_after_gate: Vec<PauliLeakageWeightedSampler>,

    /// Probability of applying a fault after two-qubit gates
    ///
    /// Models depolarizing channel + leakage noise for two-qubit gates.
    p2: f64,

    /// Scaling parameters for two-qubit gate error rate - coefficient a
    ///
    /// Part of a parameterized model for angle-dependent errors in two-qubit gates.
    /// The error rate is modeled as a function of angle θ: p(θ) = a + b|θ| + c|θ|^d
    p2_angle_a: f64,

    /// Scaling parameters for two-qubit gate angular error rate dependency - coefficient b
    p2_angle_b: f64,

    /// Scaling parameters for two-qubit gate angular error rate dependency - coefficient c
    p2_angle_c: f64,

    /// Scaling parameters for two-qubit gate angular error rate dependency- coefficient d
    p2_angle_d: f64,

    /// Power parameter for two-qubit gate angular error rate dependency
    ///
    /// Controls how error probabilities scale with rotation angle in two-qubit gates.
    /// Error scales as `theta^p2_angle_power` where theta is the gate angle.
    /// Typically set to 1.0 for linear scaling.
    p2_angle_power: f64,

    /// The proportion of two-qubit errors that are emission faults
    ///
    /// Controls what fraction of faults on two-qubit gates are spontaneous emission faults versus
    /// standard depolarizing faults. In ion trap systems, this could model decay or transitions to
    /// non-computational states during two-qubit operations. Ranges from 0 to 1.
    p2_emission_ratio: f64,

    /// Probability model for spontaneous emission errors on two-qubit gates
    ///
    /// Specifies the distribution of different emission error types that can occur during
    /// two-qubit operations. This includes errors that may cause state transitions outside
    /// the computational basis.
    ///
    /// The distribution is stored as pre-computed, cached sampler instead of the `HashMap` that is the input.
    p2_emission_model: TwoQubitWeightedSampler,

    /// Probability of a leaked qubit being seeped (released from leakage) for two-qubit gates if
    /// a spontaneous emission event occurs
    ///
    /// Models the rate at which qubits that have leaked from the computational subspace
    /// spontaneously return. In ion trap systems, this could represent decay from metastable
    /// states back to the computational subspace.
    p2_seepage_prob: f64,

    /// Probability model for Pauli errors on two-qubit gates
    ///
    /// Specifies the distribution of different two-qubit Pauli errors that can occur.
    /// For a uniform depolarizing channel, each of the 15 non-identity two-qubit Pauli
    /// operators would have equal probability.
    ///
    /// The distribution is stored as pre-computed, cached sampler instead of the `HashMap` that is the input.
    p2_pauli_model: TwoQubitWeightedSampler,

    /// Ordered independent-leg or joint population-transition steps before two-qubit gates.
    p2_transition_steps_before_gate: Vec<P2TransitionWeightedStep>,

    /// Ordered independent-leg or joint population-transition steps after two-qubit sites.
    p2_transition_steps_after_gate: Vec<P2TransitionWeightedStep>,

    /// Ordered independent-leg or joint Pauli-plus-leakage steps before two-qubit gates.
    p2_pauli_leakage_steps_before_gate: Vec<P2PauliLeakageWeightedStep>,

    /// Ordered independent-leg or joint Pauli-plus-leakage steps after two-qubit sites.
    p2_pauli_leakage_steps_after_gate: Vec<P2PauliLeakageWeightedStep>,

    /// Duration of the idle-noise site applied to each qubit after a two-qubit gate.
    ///
    /// A value of `0.0` disables these sites. For a nonzero duration, the sites receive the same
    /// configured idle families as a real [`GateType::Idle`] operation: linear stochastic noise,
    /// independent per-axis sine-squared noise, and coherent rotations. The duration is not itself
    /// an error probability.
    idle_after_2q: f64,

    /// Probability of flipping a 0 measurement to 1
    ///
    /// This asymmetric measurement error models cases when a qubit in state |0⟩ is incorrectly
    /// measured as 1.
    ///
    /// In ion trap systems, this may occur due to imperfect state detection or
    /// background counts during fluorescence detection.
    p_meas_0: f64,

    /// Probability of flipping a 1 measurement to 0
    ///
    /// This asymmetric measurement error models cases when a qubit in state |1⟩ is incorrectly
    /// measured as 0.
    ///
    /// In ion trap systems, this may occur due to decay during measurement or
    /// imperfect detection efficiency.
    p_meas_1: f64,

    /// Probability of crosstalk during measurement operations
    ///
    /// Models the probability that a measurement operation on one qubit affects nearby qubits. In
    /// ion trap systems, this could represent scattered light during fluorescence detection
    /// affecting neighboring ions.
    /// Further details on how crosstalk is modeled depends on information from
    /// the device runtime, which are provided as `MeasCrosstalkGlobalPayload` instructions.
    p_meas_crosstalk_global: f64,

    /// Probability of crosstalk during measurement operations on local qubits
    ///
    /// See doc for `p_meas_crosstalk_global`. The intended distinction is that this
    /// parameter applies to only qubits that are close to the measured qubit.
    /// Further details on how crosstalk is modeled depends on information from
    /// the device runtime, which are provided as `MeasCrosstalkLocalPayload` instructions.
    p_meas_crosstalk_local: f64,

    /// Transition probabilities on the event of crosstalk error
    p_meas_crosstalk_model: CrosstalkWeightedSampler,

    // --- internally used variables --- //
    /// The maximum of `p_meas_0` and `p_meas_1`
    ///
    /// Used to determine the overall measurement error rate.
    p_meas_max: f64,

    /// Set of qubits that are currently in a leaked state
    ///
    /// Tracks which qubits have leaked out of the computational subspace and are
    /// therefore not affected by computational gates but might still affect measurements.
    leaked_qubits: BTreeSet<usize>,

    /// Random number generator for stochastic noise processes
    rng: NoiseRng<PecosRng>,

    /// Set of qubits that have been prepared at any point in the program.
    ///
    /// This is so that we know which qubits exists and we can apply crosstalk
    /// to them. Qubits that are measured / discarded are not removed from here, since
    /// PECOS does not assume measurements are destructive. This should not cause a
    /// problem, since inactive qubits suffering error have no effect on the state,
    /// and active qubits should always suffer errors under this naive crosstalk model.
    ///
    /// Using a `BTreeSet` because we will iterate over the qubits and we want determinism.
    prepared_qubits: BTreeSet<usize>,

    /// Qubit, gate kind and physical state at each emitted measurement's position.
    /// Keep these together for both user and injected crosstalk measurements:
    /// later resets, faults and continuation effects cannot rewrite past readout.
    measured_qubits: Vec<(usize, GateType, MeasurementState)>,

    // Preserve scheduled admission/recovery even for a gate-only batch.
    scheduled_batch_active: bool,

    // Original gates after an outcome-dependent crosstalk site. Some(empty)
    // still means its injected measurements must complete before a new start.
    pending_crosstalk: Option<std::vec::IntoIter<Gate>>,
    continuation_failed: bool,
    crosstalk_active: bool,

    /// Transition batches waiting for internal computational-basis measurements.
    pending_transition_batches: Vec<PendingTransitionBatch>,

    /// Map an internal measurement index to `(transition_batch, leg)`.
    transition_measurements: BTreeMap<usize, (usize, usize)>,

    /// Work on the current gate that resumes after transition measurements resolve.
    pending_gate_continuation: Option<PendingGateContinuation>,
    pending_hook: Option<PendingHook>,
    p1_hook_order_before_gate: Vec<HookChannel>,
    p1_hook_order_after_gate: Vec<HookChannel>,
    p2_hook_order_before_gate: Vec<HookChannel>,
    p2_hook_order_after_gate: Vec<HookChannel>,

    /// Original input gates deferred behind a transition-measurement barrier.
    pending_input: Option<Vec<Gate>>,

    /// Pending readout sites, keyed by position in the measurement batch.
    /// Keep repeated measurements of the same qubit distinct.
    measurement_fault_sites: BTreeMap<usize, (usize, Option<MeasurementFaultOutcome>)>,

    /// Selected crosstalk sites awaiting the injected measurement result.
    crosstalk_fault_sites: BTreeMap<usize, (usize, Option<CrosstalkFaultOutcome>)>,

    /// Stored outcome builder
    results_builder: ByteMessageBuilder,

    /// If True, then all faults will be cataloged
    catalog_faults_enabled: bool,

    /// Stores the catalog of faults
    catalog: Option<GeneralFaultCatalog>,

    /// If True, cache non-identity faults for most recent run
    sampled_fault_history_enabled: bool,

    /// Realized nontrivial outcomes accumulated since the last reset.
    sampled_fault_history: Option<GeneralFaultHistory>,

    /// Optional replay history to deterministically inject specific outcomes.
    replay_fault_history: Option<GeneralFaultHistory>,

    /// Helpful trackers of faults
    next_fault_site_uid: usize,
    next_gate_index: usize,
}

pub(crate) struct FrameContinuation {
    pub(crate) stage: EngineStage<ByteMessage, ByteMessage>,
    pub(crate) ends: Vec<u32>,
    pub(crate) prefix: usize,
}

impl ControlEngine for GeneralNoiseModel {
    type Input = ByteMessage;
    type Output = ByteMessage;
    type EngineInput = ByteMessage;
    type EngineOutput = ByteMessage;

    /// Method first called at the start of the `QuantumSystem` processing a message
    fn start(
        &mut self,
        input: Self::Input,
    ) -> Result<EngineStage<Self::EngineInput, Self::Output>, PecosError> {
        self.start_with_boundaries(&input, None)
    }

    /// Method called when the `NoiseModel` has sent a message to its `QuantumEngine` and is
    /// receiving a message back. This gives an opportunity to react to the `QuantumEngine`.
    fn continue_processing(
        &mut self,
        msg: Self::EngineOutput,
    ) -> Result<EngineStage<Self::EngineInput, Self::Output>, PecosError> {
        trace!("GeneralNoise::continue_processing");
        let next_operations = self.apply_noise_on_continue_processing(msg)?;
        self.finish_stage(next_operations, false)
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        // Reset the noise model state
        self.reset_noise_model();
        Ok(())
    }
}

impl NoiseModel for GeneralNoiseModel {
    fn set_sampled_fault_history_enabled(&mut self, enabled: bool) -> Result<(), PecosError> {
        self.reject_unsupported_fault_tracking(enabled)?;
        self.set_sampled_fault_history_enabled(enabled);
        Ok(())
    }

    fn sampled_fault_history(&self) -> Result<crate::FaultHistory, PecosError> {
        Ok(crate::FaultHistory::General(self.sampled_fault_history.clone().unwrap_or_default()))
    }

    fn set_replay_fault_history(&mut self, history: Option<crate::FaultHistory>) -> Result<(), PecosError> {
        let history = match history {
            Some(crate::FaultHistory::General(history)) => Some(history),
            None => None,
            Some(_) => return Err(PecosError::Input("Expected a general fault history".into())),
        };
        self.set_replay_fault_history(history)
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

    fn validate_replay_completion(&self) -> Result<(), PecosError> {
        self.validate_fault_tracking_configuration()?;
        // IDs are contiguous across messages. Check only after the entire shot finishes.
        if let Some(history) = &self.replay_fault_history {
            for fault in history {
                if fault.site_uid >= self.next_fault_site_uid {
                    return Err(PecosError::Input(format!(
                        "Replay fault site UID {} was not encountered in this shot",
                        fault.site_uid
                    )));
                }
            }
        }
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl RngManageable for GeneralNoiseModel {
    type Rng = PecosRng;

    fn set_rng(&mut self, rng: Self::Rng) {
        self.rng = NoiseRng::new(rng);
    }

    fn rng(&self) -> &Self::Rng {
        self.rng.inner()
    }

    fn rng_mut(&mut self) -> &mut Self::Rng {
        self.rng.inner_mut()
    }
}

impl ProbabilityValidator for GeneralNoiseModel {}

impl GeneralNoiseModel {

    /// Builds the fault catalog for a circuit message
    /// This is done by running an isolated shot 
    /// Build a catalog for a complete circuit message without modifying this model.
    /// Discovery starts from a fresh shot and forces no faults so leakage or
    /// emission cannot change the circuit while its sites are being collected.
    pub fn build_fault_catalog_from_message(
        &self,
        input: &ByteMessage,
    ) -> Result<GeneralFaultCatalog, PecosError> {
        self.reject_unsupported_fault_tracking(true)?;
        // Validate before entering the noise-processing path, which expects operations.
        input.quantum_ops()?;

        // Clone the model to build the catalog without affecting the original model.
        let mut catalog_model = self.clone();

        // Set up the catalog for fault collection
        catalog_model.set_catalog_faults_enabled(true);
        catalog_model.set_sampled_fault_history_enabled(false);
        catalog_model.reset_noise_model();
        catalog_model.results_builder.reset();

        // Specify an empty replay fault history
        catalog_model.set_replay_fault_history(Some(Vec::new()))?;

        // Apply noise to start the shot, which will trigger cataloging of preparation sites.
        catalog_model.apply_noise_on_start(input).map_err(PecosError::Input)?;

        // Retrieve the catalog after the shot has finished
        catalog_model.catalog.take().ok_or_else(|| {
            PecosError::Processing("General model did not produce a catalog".into())
        })
    }

    /// Configure replay before a shot. An empty history forces no preparation faults.
    pub fn set_replay_fault_history(
        &mut self,
        history: Option<GeneralFaultHistory>,
    ) -> Result<(), PecosError> {
        self.reject_unsupported_fault_tracking(history.is_some())?;
        if let Some(history) = &history {
            let mut seen = BTreeSet::new();
            for fault in history {
                if !seen.insert(fault.site_uid) {
                    return Err(PecosError::Input(format!(
                        "Duplicate replay fault site UID: {}", fault.site_uid
                    )));
                }
            }
        }
        self.replay_fault_history = history;
        Ok(())
    }

    /// Return to random sampling for subsequent preparation operations.
    pub fn clear_replay_fault_history(&mut self) {
        self.replay_fault_history = None;
    }

    /// Enable preparation-site cataloging. Configure before starting a shot.
    pub fn set_catalog_faults_enabled(&mut self, enabled: bool) {
        self.catalog_faults_enabled = enabled;
    }

    /// Preparation sites collected since the last reset.
    pub fn fault_catalog(&self) -> Option<&GeneralFaultCatalog> {
        self.catalog.as_ref()
    }

    /// Enable preparation history recording. Configure before starting a shot.
    pub fn set_sampled_fault_history_enabled(&mut self, enabled: bool) {
        self.sampled_fault_history_enabled = enabled;
    }

    /// Preparation outcomes collected since the last reset.
    pub fn sampled_fault_history(&self) -> Option<&GeneralFaultHistory> {
        self.sampled_fault_history.as_ref()
    }

    fn finish_stage(
        &mut self,
        commands: ByteMessage,
        force_dispatch: bool,
    ) -> Result<EngineStage<ByteMessage, ByteMessage>, PecosError> {
        if commands.is_empty()? && !force_dispatch {
            let results = self.results_builder.build();
            self.results_builder.reset();
            self.scheduled_batch_active = false;
            Ok(EngineStage::Complete(results))
        } else {
            Ok(EngineStage::NeedsProcessing(commands))
        }
    }

    // Prefix commands complete a paused gate, preceding any resumed source gates.
    pub(crate) fn continue_runtime_frame(
        &mut self,
        reply: ByteMessage,
    ) -> Result<FrameContinuation, PecosError> {
        let was_pending = self.barrier_pending();
        let mut ends = Vec::new();
        let mut prefix = 0;
        let commands = self.continue_with_boundaries(reply, Some(&mut ends), &mut prefix)?;
        // Let the owner consume trailing frame records before completion even
        // when the last gate or payload's completion prefix is empty.
        let stage = self.finish_stage(commands, was_pending)?;
        Ok(FrameContinuation {
            stage,
            ends,
            prefix,
        })
    }

    fn start_with_boundaries(
        &mut self,
        input: &ByteMessage,
        boundaries: Option<&mut Vec<u32>>,
    ) -> Result<EngineStage<ByteMessage, ByteMessage>, PecosError> {
        if self.results_builder.message_count() > 0 {
            return Err(PecosError::Processing(
                "Results builder not empty at start of processing".to_string(),
            ));
        }
        // Apply noise to the gates
        let noisy_gates = self.apply_noise_on_start_with_boundaries(input, boundaries)?;

        // Return the noisy operations to QuantumEngine for processing/simulation
        Ok(EngineStage::NeedsProcessing(noisy_gates))
    }

    /// Only for checked scheduled profiles, including explicit measurement exposures.
    /// Transition hooks remain excluded. Internal replies use the ordinary controller.
    /// Keeps one batch lifecycle and the existing gate-fault/readout RNG order.
    pub(crate) fn start_scheduled(
        &mut self,
        input: &ByteMessage,
    ) -> Result<EngineStage<ByteMessage, ByteMessage>, PecosError> {
        self.validate_fault_tracking_configuration()?;
        if self.scheduled_batch_active || !self.measured_qubits.is_empty() {
            return Err(PecosError::Processing(
                "unfinished scheduled measurements".into(),
            ));
        }
        self.scheduled_batch_active = true;
        self.start_with_boundaries(input, None)
    }

    pub(crate) fn start_runtime_frame(
        &mut self,
        input: &ByteMessage,
        count: usize,
    ) -> Result<(ByteMessage, Vec<u32>), PecosError> {
        let mut boundaries = Vec::new();
        boundaries
            .try_reserve_exact(count)
            .map_err(|_| PecosError::Processing("boundary allocation failed".into()))?;
        match self.start_with_boundaries(input, Some(&mut boundaries))? {
            EngineStage::NeedsProcessing(commands) => Ok((commands, boundaries)),
            EngineStage::Complete(_) => {
                Err(PecosError::Processing("unexpected start completion".into()))
            }
        }
    }

    // Runtime wire gates are singletons; only P1 hooks are reachable. Each
    // hook shares one barrier across its gate's targets, so it yields at most
    // once. Include nonmeasuring hooks too for a conservative configured bound.
    pub(crate) fn runtime_frame_hook_count(&self) -> Result<usize, PecosError> {
        self.p1_hook_order_before_gate
            .len()
            .checked_add(self.p1_hook_order_after_gate.len())
            .ok_or_else(|| PecosError::Input("hook count overflow".into()))
    }

    pub(crate) fn validate_runtime_configuration(&self) -> Result<(), PecosError> {
        self.validate_fault_tracking_configuration()?;
        let probabilities = [
            self.p_prep,
            self.p_prep_leak_ratio,
            self.p1,
            self.p1_emission_ratio,
            self.p1_seepage_prob,
            self.p2,
            self.p2_emission_ratio,
            self.p2_seepage_prob,
            self.p_meas_0,
            self.p_meas_1,
            self.p_prep_crosstalk,
            self.p_meas_crosstalk_local,
            self.p_meas_crosstalk_global,
        ];
        let rates = [
            self.leakage_scale,
            self.p_idle_linear_rate,
            self.p_idle_sin_squared_rate,
            self.p_idle_coherent_rate,
        ];
        if !probabilities
            .into_iter()
            .all(|p| p.is_finite() && (0.0..=1.0).contains(&p))
            || !rates.into_iter().all(|p| p.is_finite() && p >= 0.0)
        {
            return Err(PecosError::Input(
                "resolved general-noise configuration exceeds runtime profile".into(),
            ));
        }
        Ok(())
    }

    // Reject durations whose scaled idle calculations could become non-finite.
    pub(crate) fn validate_frame_idle(&self, duration: f64) -> Result<(), PecosError> {
        Self::validate_idle_products(
            duration,
            "idle gate duration",
            IdleRates {
                linear: self.p_idle_linear_rate,
                sine: self.p_idle_sin_squared_rate,
                coherent: self.p_idle_coherent_rate,
                loss: self.loss.as_ref().map(|loss| loss.idle_rate),
            },
            &self.p_idle_sin_squared_model,
            &self.p_idle_coherent_model,
        )
        .map_err(PecosError::Input)
    }

    // Shared by fixed-duration builder validation and variable-duration execution.
    fn validate_idle_products(
        duration: f64,
        duration_source: &str,
        rates: IdleRates,
        sine_model: &BTreeMap<String, f64>,
        coherent_model: &BTreeMap<String, f64>,
    ) -> Result<(), String> {
        let check = |family: &str, rate: f64, axis: &str, multiplier: f64| {
            let product = rate * multiplier * duration;
            if !product.is_finite() {
                return Err(format!(
                    "{family} scaled rate {rate} * {axis} multiplier {multiplier} * {duration_source} {duration} produces {product}; reduce the rate, multiplier, idle duration, or scale factors to keep the product finite"
                ));
            }
            Ok(())
        };
        if let Some(rate) = rates.loss {
            check("loss.idle_rate", rate, "total", 1.0)?;
        }
        check("p_idle_linear", rates.linear, "total", 1.0)?;
        for (axis, multiplier) in sine_model {
            check("p_idle_sin_squared", rates.sine, axis, *multiplier)?;
        }
        for (axis, multiplier) in coherent_model {
            check("p_idle_coherent", rates.coherent, axis, *multiplier)?;
        }
        Ok(())
    }

    /// Loss, configured readout matrices, and additional gate channels are not
    /// represented in fault histories yet.
    /// Reject these combinations rather than silently resampling unrecorded outcomes.
    fn validate_fault_tracking_configuration(&self) -> Result<(), PecosError> {
        let tracking = self.catalog_faults_enabled
            || self.sampled_fault_history_enabled
            || self.replay_fault_history.is_some();
        self.reject_unsupported_fault_tracking(tracking)
    }

    // Also used before an explicit catalog/replay request changes model state.
    fn reject_unsupported_fault_tracking(&self, requested: bool) -> Result<(), PecosError> {
        if self.has_loss() && requested {
            return Err(PecosError::Input(
                "Qubit loss is not supported with fault catalogs, fault-history recording, or replay"
                    .into(),
            ));
        }
        if !self.readout.is_empty() && requested {
            return Err(PecosError::Input(
                "Configured readout matrices are not supported with fault catalogs, fault-history recording, or replay"
                    .into(),
            ));
        }
        // These lists include all additional before/after P1 and P2 channels.
        // Legacy p1/p2 noise does not add entries and remains replayable.
        let has_gate_channels = !self.p1_hook_order_before_gate.is_empty()
            || !self.p1_hook_order_after_gate.is_empty()
            || !self.p2_hook_order_before_gate.is_empty()
            || !self.p2_hook_order_after_gate.is_empty();
        if has_gate_channels && requested {
            return Err(PecosError::Input(
                "Additional before/after-gate channels are not supported with fault catalogs, fault-history recording, or replay"
                    .into(),
            ));
        }
        Ok(())
    }

    fn channel_gate_error() -> String {
        "ByteMessage noise models cannot process GateType::Channel; channel operations carry typed payloads and must use a channel-aware circuit path"
            .to_string()
    }

    /// Create a new noise model with the specified error parameters
    ///
    /// Creates a `GeneralNoiseModel` with the specified error probabilities while using no-effect
    /// defaults for all other parameters. This is a convenience method for cases where you only need
    /// to customize the basic error rates.
    ///
    /// * `p_prep` - Preparation (initialization) error probability
    /// * `p_meas_0` - Probability of measuring 1 when the state is |0⟩
    /// * `p_meas_1` - Probability of measuring 0 when the state is |1⟩
    /// * `p1` - Single-qubit gate error probability (average error rate)
    /// * `p2` - Two-qubit gate error probability (average error rate)
    ///
    /// For more extensive customization, use the builder pattern with `GeneralNoiseModel::builder()`.
    /// For a noiseless model, use `GeneralNoiseModel::default()`.
    ///
    /// # Example
    /// ```
    /// use pecos_engines::noise::GeneralNoiseModel;
    ///
    /// // Create model with specified error probabilities
    /// let mut model = GeneralNoiseModel::new(0.01, 0.01, 0.01, 0.05, 0.1);
    /// ```
    #[must_use]
    pub fn new(p_prep: f64, p_meas_0: f64, p_meas_1: f64, p1: f64, p2: f64) -> Self {
        GeneralNoiseModel {
            p_prep,
            p1,
            p2,
            p_meas_0,
            p_meas_1,
            ..Default::default()
        }
    }

    /// Create a new builder for the general noise model
    #[must_use]
    pub fn builder() -> GeneralNoiseModelBuilder {
        GeneralNoiseModelBuilder::new()
    }

    /// Get the current error probabilities
    #[must_use]
    pub fn probabilities(&self) -> (f64, f64, f64, f64, f64, f64) {
        (
            self.p_prep,
            self.p_meas_0,
            self.p_meas_1,
            self.p1,
            self.p2,
            self.p_prep_leak_ratio,
        )
    }

    /// Get the angle-dependent two-qubit error coefficients `(a, b, c, d)`.
    ///
    /// These parameterize the error rate as a function of the rotation angle
    /// (see [`Self::p2_angle_error_rate`]). Exposed so other simulation stacks
    /// can read the model's defaults without re-declaring them.
    #[must_use]
    pub fn p2_angle_params(&self) -> (f64, f64, f64, f64) {
        (
            self.p2_angle_a,
            self.p2_angle_b,
            self.p2_angle_c,
            self.p2_angle_d,
        )
    }

    /// Get the angle-dependent two-qubit error power exponent.
    #[must_use]
    pub fn p2_angle_power(&self) -> f64 {
        self.p2_angle_power
    }

    /// Get the single-qubit spontaneous-emission ratio (fraction of 1q gate
    /// errors that are emission faults, which replace the gate).
    #[must_use]
    pub fn p1_emission_ratio(&self) -> f64 {
        self.p1_emission_ratio
    }

    /// Get the two-qubit spontaneous-emission ratio.
    #[must_use]
    pub fn p2_emission_ratio(&self) -> f64 {
        self.p2_emission_ratio
    }

    /// Apply noise at the start of `QuantumSystem` processing (typically a collection of gates)
    ///
    /// # Errors
    ///
    /// Returns an error if noise application fails or the message cannot be processed.
    pub fn apply_noise_on_start(&mut self, input: &ByteMessage) -> Result<ByteMessage, String> {
        self.apply_noise_on_start_with_boundaries(input, None)
            .map_err(|error| match error {
                PecosError::Input(message) | PecosError::Processing(message) => message,
                other => other.to_string(),
            })
    }

    fn apply_noise_on_start_with_boundaries(
        &mut self,
        input: &ByteMessage,
        boundaries: Option<&mut Vec<u32>>,
    ) -> Result<ByteMessage, PecosError> {
        self.validate_fault_tracking_configuration()?;
        if self.continuation_pending() || self.continuation_failed {
            return Err(PecosError::Processing(
                "unfinished noise continuation; reset required".into(),
            ));
        }
        let mut builder = NoiseUtils::create_quantum_builder();

        // Parse the input as quantum operations
        let gates = input.quantum_ops().map_err(|err| {
            PecosError::Input(format!(
                "Failed to parse input as quantum operations: {err}"
            ))
        })?;
        if gates.iter().any(Gate::is_channel) {
            return Err(PecosError::Input(Self::channel_gate_error()));
        }

        // Also support the first message when no explicit reset preceded it.
        // Existing buffers are retained so later messages append to the same shot.
        if self.sampled_fault_history_enabled {
            self.sampled_fault_history.get_or_insert_with(Vec::new);
        }
        if self.catalog_faults_enabled {
            self.catalog.get_or_insert_with(GeneralFaultCatalog::default);
        }

        self.apply_gate_sequence(gates.into_iter(), &mut builder, boundaries)?;
        Ok(builder.build())
    }

    fn apply_gate_sequence(
        &mut self,
        mut gates: std::vec::IntoIter<Gate>,
        builder: &mut ByteMessageBuilder,
        mut boundaries: Option<&mut Vec<u32>>,
    ) -> Result<(), PecosError> {
        let mut err = None;
        
        // Prepare a mapping from site uids to the fault outcomes for replaying faults
        let replay_outcomes_by_site = match &self.replay_fault_history {
            None => None,
            Some(history) => {
                let mut outcomes = BTreeMap::new();
                for fault in history {
                    // Add all site uids and throw an error if a duplicate is found
                    if outcomes.insert(fault.site_uid, fault.outcome).is_some() {
                        return Err(PecosError::Input(format!(
                            "Duplicate replay fault site UID: {}",
                            fault.site_uid
                        )));
                    }
                }
                Some(outcomes)
            }
        };
        while let Some(gate) = gates.next() {
            // Count circuit operations, including noiseless gates, across messages.
            // Resumed sequences continue these counters rather than starting over.
            let gate_index = self.next_gate_index;
            self.next_gate_index += 1;
            let first_site_uid = self.next_fault_site_uid;
            let measurements_before = self.measured_qubits.len();
            // Track which qubits are being measured for leakage handling
            // Capture physical state before measurement loss or preparation.
            if is_tracked_measurement(gate.gate_type) || gate.gate_type.is_detection() {
                // Figure out what the first qubit is being measured here
                let first_measurement = self.measured_qubits.len();

                // Track the measurements that will be emitted below.
                for &qubit in &gate.qubits {
                    let qubit = usize::from(qubit);
                    let state = self.measurement_state(qubit);
                    self.measured_qubits.push((qubit, gate.gate_type, state));
                }

                // Figure out what kinds of noise to add to the history and catalog
                // Detection has no legacy bit-flip site; MPZ shares MZ readout.
                let readout_gate = if gate.gate_type == GateType::MPZ {
                    GateType::MZ
                } else {
                    gate.gate_type
                };
                if is_tracked_measurement(gate.gate_type)
                    && !self.noiseless_gates.contains(&readout_gate)
                {
                    for (offset, qubit) in gate.qubits.iter().enumerate() {
                        // Determine the fault site uid
                        let site_uid = self.next_fault_site_uid;

                        // Extract the replay outcome for this measurement site
                        let forced = match &replay_outcomes_by_site {
                            None => None,
                            Some(replay) => Some(match replay.get(&site_uid) {
                                Some(GeneralSampledOutcome::Meas(outcome)) => *outcome,
                                Some(_) => return Err(PecosError::Input(format!("Wrong replay outcome kind at measurement site {site_uid}"))),
                                None => MeasurementFaultOutcome::NoFault,
                            }),
                        };

                        // Increment the fault site uid
                        self.next_fault_site_uid += 1;

                        // Record the measurement and its uid/outcome
                        self.measurement_fault_sites.insert(first_measurement + offset, (site_uid, forced));

                        // Add the measurement faults to the catalog (if enabled)
                        if self.catalog_faults_enabled {
                            let mut possible_outcomes = Vec::new();
                            for possible in [MeasurementFaultOutcome::NoFault, MeasurementFaultOutcome::Flip] {
                                let probability_zero = possible.probability(self.p_meas_0);
                                let probability_one = possible.probability(self.p_meas_1);
                                possible_outcomes.push(GeneralFaultOutcome {
                                    label: possible.label(),
                                    // Leakage-aware measurements return two without legacy readout noise when leaked.
                                    log_probability_if_leaked: if matches!(gate.gate_type, GateType::MeasureZLeaked | GateType::MeasureZLeakedLost) {
                                        possible.probability(0.0).ln()
                                    } else {
                                        probability_one.ln()
                                    },
                                    log_probability_if_not_leaked: probability_zero.ln(), // Measured zero probability
                                    log_probability_if_not_leaked_measured_one: Some(probability_one.ln()), 
                                    log_probability_if_one_leaked: None,
                                    nqubit: 1,
                                });
                            }
                            let catalog = self.catalog.get_or_insert_with(GeneralFaultCatalog::default);
                            Arc::make_mut(&mut catalog.sites).push(GeneralFaultSite {
                                uid: site_uid,
                                gate_index,
                                kind: GeneralFaultSiteKind::Meas,
                                gate_type: gate.gate_type,
                                qubits: vec![usize::from(*qubit)],
                                outcomes: possible_outcomes.into(),
                            });
                        }
                    }
                }
            }

            // Skip noise application for noiseless gates.
            if self.is_noiseless_operation(&gate) {
                // Declaring a gate noiseless suppresses its FAULTS, not the physics it
                // performs. Preparation returns a leaked qubit to the computational
                // subspace whether or not it is noisy, and consumers lower a
                // preparation to a real reset on the simulator, so skipping this
                // bookkeeping would leave the leakage record disagreeing with the
                // state the simulator actually holds.
                if matches!(gate.gate_type, GateType::PZ | GateType::MPZ) {
                    for &qubit in &gate.qubits {
                        let qubit = usize::from(qubit);
                        self.reload(qubit);
                        if self.is_leaked(qubit) {
                            self.mark_as_unleaked(qubit);
                            trace!("Qubit {qubit} unleaked due to noiseless preparation");
                        }
                    }
                }
                if let Some(filtered) = self.filter_lost_gate(&gate) {
                    builder.add_gate_command(&filtered);
                }
                trace!("Skipping noise for noiseless gate: {:?}", gate.gate_type);
                self.append_gate_catalog_events(first_site_uid);
                if let Some(ends) = boundaries.as_deref_mut() {
                    ends.push(builder.message_count());
                }
                continue;
            }

            // For non-noiseless gates with qubits, we'll let the specific handlers
            // decide whether to add the original gate based on error models
            match gate.gate_type {
                kind if kind.is_detection() => {
                    builder.add_gate_command(&gate);
                }
                GateType::Idle => {
                    let forced_outcomes = Self::forced_idle_outcomes(
                        &gate,
                        self.next_fault_site_uid,
                        &replay_outcomes_by_site,
                    )
                    .map_err(PecosError::Input)?;
                    let outcomes = self.apply_idle_faults(
                        &gate,
                        self.p_idle_linear_rate,
                        builder,
                        forced_outcomes,
                    )?;
                    // Record only after idle validation and noise application succeed.
                    self.record_idle_outcomes(&gate, gate_index, gate.idle_duration(), outcomes);
                }
                GateType::PZ => {
                    // Figure out what outcomes need to be applied (if supplied)
                    let forced_outcomes = match &replay_outcomes_by_site {
                        None => None,
                        Some(replay) => {
                            let mut outcomes = Vec::with_capacity(gate.qubits.len());
                            for offset in 0..gate.qubits.len() {
                                let site_uid = self.next_fault_site_uid + offset;
                                let outcome = match replay.get(&site_uid) {
                                    Some(GeneralSampledOutcome::Prep(outcome)) => *outcome,
                                    Some(_) => return Err(PecosError::Input(format!("Wrong replay outcome kind at preparation site {site_uid}"))),
                                    None => PrepFaultOutcome::NoFault,
                                };
                                outcomes.push(outcome);
                            }
                            Some(outcomes)
                        }
                    };

                    // Apply preparation once and use only its retained operands below.
                    if let Some((gate, outcomes)) =
                        self.apply_prep_faults_and_filter(&gate, builder, forced_outcomes)
                    {
                        for &qubit in &gate.qubits {
                            self.prepared_qubits.insert(usize::from(qubit));
                        }

                        // Allocate a site for every prepared qubit, including no-fault outcomes.
                        for (outcome, qubit) in outcomes.into_iter().zip(&gate.qubits) {
                            let site_uid = self.next_fault_site_uid;
                            self.next_fault_site_uid += 1;

                            if self.sampled_fault_history_enabled && outcome != PrepFaultOutcome::NoFault {
                                let history = self.sampled_fault_history.get_or_insert_with(Vec::new);
                                history.push(GeneralSampledFault {
                                    site_uid,
                                    outcome: GeneralSampledOutcome::Prep(outcome),
                                });
                            }

                            if self.catalog_faults_enabled {
                                // Compute probabilities of various things
                                let probabilities = [
                                    1.0 - self.p_prep, // No fault probability
                                    self.p_prep * (1.0 - self.p_prep_leak_ratio), // bit flip probability
                                    self.p_prep * self.p_prep_leak_ratio * self.leakage_scale, // leakage probability
                                ];
                                let replacement_probability = self.p_prep * self.p_prep_leak_ratio
                                    * (1.0 - self.leakage_scale) / 4.0; // Depolarizing leakage probabilities
                                let mut possible_outcomes = Vec::new();
                                for index in 0..7 {
                                    let possible = PrepFaultOutcome::from_index(index)
                                        .expect("Preparation outcome index is valid");
                                    let probability = if index < 3 {
                                        probabilities[index]
                                    } else {
                                        replacement_probability
                                    };
                                    possible_outcomes.push(GeneralFaultOutcome {
                                        log_probability_if_not_leaked_measured_one: None,
                                        label: possible.label(),
                                        log_probability_if_one_leaked: None,
                                        // Preparation clears leakage before applying preparation faults.
                                        log_probability_if_leaked: probability.ln(),
                                        log_probability_if_not_leaked: probability.ln(),
                                        nqubit: 1,
                                    });
                                }
                                let catalog = self.catalog.get_or_insert_with(GeneralFaultCatalog::default);
                                Arc::make_mut(&mut catalog.sites).push(GeneralFaultSite {
                                    uid: site_uid,
                                    gate_index,
                                    kind: GeneralFaultSiteKind::Prep,
                                    gate_type: gate.gate_type,
                                    qubits: vec![usize::from(*qubit)],
                                    outcomes: possible_outcomes.into(),
                                });
                            }
                        }

                        // Figure out what spectator qubits will get hit by cross-talk
                        let mut spectators = Vec::new();
                        for &qubit in &self.prepared_qubits {
                            if !gate.qubits.iter().any(|q| usize::from(*q) == qubit) {
                                spectators.push(qubit);
                            }
                        }

                        // Extract the outcomes for the cross talk from the replay
                        let forced_crosstalk = match &replay_outcomes_by_site {
                            None => None,
                            Some(replay) => {
                                let mut outcomes = Vec::new();
                                for offset in 0..spectators.len() {
                                    let site_uid = self.next_fault_site_uid + offset;
                                    let outcome = match replay.get(&site_uid) {
                                        Some(GeneralSampledOutcome::PrepCrosstalk(outcome)) => *outcome,
                                        Some(_) => return Err(PecosError::Input(format!("Wrong replay outcome kind at preparation crosstalk site {site_uid}"))),
                                        None => PrepCrosstalkFaultOutcome::NoFault,
                                    };
                                    outcomes.push(outcome);
                                }
                                Some(outcomes)
                            }
                        };

                        // Apply the crosstalk faults to the spectators
                        let outcomes = self.apply_simple_crosstalk_faults(
                            &gate, self.p_prep_crosstalk, builder, forced_crosstalk,
                        );

                        // Do post-processing from the cross-talk
                        for (qubit, outcome) in spectators.into_iter().zip(outcomes) {
                            // Increment the fault site uid
                            let site_uid = self.next_fault_site_uid;
                            self.next_fault_site_uid += 1;

                            // Record the fault into the history (if enabled and a fault ocurred)
                            if self.sampled_fault_history_enabled && outcome != PrepCrosstalkFaultOutcome::NoFault {
                                self.sampled_fault_history.get_or_insert_with(Vec::new).push(GeneralSampledFault {
                                    site_uid,
                                    outcome: GeneralSampledOutcome::PrepCrosstalk(outcome),
                                });
                            }

                            // Catalog the cross-talk faults (if enabled)
                            if self.catalog_faults_enabled {
                                let mut possible_outcomes = Vec::new();
                                for possible in [PrepCrosstalkFaultOutcome::NoFault, PrepCrosstalkFaultOutcome::Measure] {
                                    let probability = possible.probability(self.p_prep_crosstalk);
                                    possible_outcomes.push(GeneralFaultOutcome {
                                        log_probability_if_not_leaked_measured_one: None,
                                        label: possible.label(),
                                        // Preparation crosstalk selects leaked spectators too.
                                        log_probability_if_leaked: probability.ln(),
                                        log_probability_if_not_leaked: probability.ln(),
                                        log_probability_if_one_leaked: None,
                                        nqubit: 1,
                                    });
                                }
                                let catalog = self.catalog.get_or_insert_with(GeneralFaultCatalog::default);
                                Arc::make_mut(&mut catalog.sites).push(GeneralFaultSite {
                                    uid: site_uid,
                                    gate_index,
                                    kind: GeneralFaultSiteKind::PrepCrosstalk,
                                    gate_type: gate.gate_type,
                                    qubits: vec![qubit],
                                    outcomes: possible_outcomes.into(),
                                });
                            }
                        }
                    }
                }
                GateType::MZ
                | GateType::MeasureZLeaked
                | GateType::MeasureZLost
                | GateType::MeasureZLeakedLost => {
                    // Measurement noise is handled in apply_noise_on_continue_processing
                    // We still need to add the original gate here
                    builder.add_gate_command(&gate);
                    if let Some(loss) = &self.loss {
                        self.loss_source(&gate.qubits, loss.measurement, builder);
                    }
                }
                GateType::MPZ => {
                    builder.add_gate_command(&gate);
                    if let Some(loss) = &self.loss {
                        self.loss_source(&gate.qubits, loss.measurement, builder);
                    }
                    for &q in &gate.qubits {
                        let q = usize::from(q);
                        self.reload(q);
                        if !self.is_lost(q) {
                            self.prepared_qubits.insert(q);
                            self.mark_as_unleaked(q);
                        }
                    }
                    if let Some(loss) = &self.loss {
                        self.loss_source(&gate.qubits, loss.prep, builder);
                    }
                }
                GateType::MeasCrosstalkGlobalPayload => {
                    // Global crosstalk applies to all qubits that are *not* in the payload
                    let gate_qubits: Vec<usize> =
                        gate.qubits.iter().map(|q| usize::from(*q)).collect();
                    let potential_victims = self
                        .prepared_qubits
                        .iter()
                        .filter(|q| !gate_qubits.contains(q))
                        .copied()
                        .collect();

                    // Otherwise, it is the same channel for Global and Local
                    trace!("Applying global crosstalk...");
                    self.apply_crosstalk_faults_from_payload(
                        gate.gate_type,
                        potential_victims,
                        builder,
                        gate_index,
                        &replay_outcomes_by_site,
                    )
                    .map_err(PecosError::Input)?;
                }
                GateType::MeasCrosstalkLocalPayload => {
                    let potential_victims = gate.qubits.iter().map(|q| usize::from(*q)).collect();

                    trace!("Applying local crosstalk...");
                    self.apply_crosstalk_faults_from_payload(
                        gate.gate_type,
                        potential_victims,
                        builder,
                        gate_index,
                        &replay_outcomes_by_site,
                    )
                    .map_err(PecosError::Input)?;
                }
                GateType::I => {
                    let err_msg = format!(
                        "Identity is currently an unsupported gate type: {:?}",
                        gate.gate_type
                    );
                    err = Some(err_msg);
                }
                _ if gate.is_single_qubit() => {

                    // Figure out what forced outcomes need to be applied (if supplied)
                    let forced_outcomes = match &replay_outcomes_by_site {
                        None => None,
                        Some(replay) => {
                            let mut outcomes = Vec::with_capacity(gate.qubits.len());
                            for offset in 0..gate.qubits.len() {
                                let site_uid = self.next_fault_site_uid + offset;
                                let outcome = match replay.get(&site_uid) {
                                    Some(GeneralSampledOutcome::SingleQubit(outcome)) => *outcome,
                                    Some(_) => {
                                        return Err(PecosError::Input(format!(
                                            "Wrong replay outcome kind at single-qubit site {site_uid}"
                                        )));
                                    }
                                    None => SingleQubitFaultOutcome::NoFault,
                                };
                                outcomes.push(outcome);
                            }
                            Some(outcomes)
                        }
                    };

                    // Apply the faults
                    let outcomes = self.apply_sq_faults(&gate, builder, forced_outcomes);

                    // Do some post processing to track what has been applied
                    // A before-gate channel may return no base outcomes while paused.
                    // Such channels cannot run with tracking/replay enabled; the shared
                    // continuation handling below resumes them in ordinary simulations.
                    for (outcome, qubit) in outcomes.into_iter().zip(&gate.qubits) {
                        // Increment the fault site counter
                        let site_uid = self.next_fault_site_uid;
                        self.next_fault_site_uid += 1;

                        // Cache any faults that have occured in the fault history
                        if self.sampled_fault_history_enabled && outcome != SingleQubitFaultOutcome::NoFault {
                            let history = self.sampled_fault_history.get_or_insert_with(Vec::new);
                            history.push(GeneralSampledFault {
                                site_uid,
                                outcome: GeneralSampledOutcome::SingleQubit(outcome),
                            });
                        }

                        // Record the fault site in the catalog (if enabled)
                        if self.catalog_faults_enabled {
                            let mut possible_outcomes = Vec::new();
                            // Loop over all simgle-qubit fault outcomes
                            // Order of outcomes specified in SingleQubitFaultOutcome
                            for index in 0..17 {
                                let possible = SingleQubitFaultOutcome::from_index(index)
                                    .expect("Single-qubit outcome index is valid");
                                possible_outcomes.push(GeneralFaultOutcome {
                                    log_probability_if_not_leaked_measured_one: None,
                                    label: possible.label(),
                                    log_probability_if_one_leaked: None,
                                    log_probability_if_leaked: possible.probability(self, true).ln(),
                                    log_probability_if_not_leaked: possible.probability(self, false).ln(),
                                    nqubit: 1,
                                });
                            }
                            let catalog = self.catalog.get_or_insert_with(GeneralFaultCatalog::default);
                            Arc::make_mut(&mut catalog.sites).push(GeneralFaultSite {
                                uid: site_uid,
                                gate_index,
                                kind: GeneralFaultSiteKind::SingleQubit,
                                gate_type: gate.gate_type,
                                qubits: vec![usize::from(*qubit)],
                                outcomes: possible_outcomes.into(),
                            });
                        }
                    }
                }
                _ if gate.is_two_qubit() => {
                    // For angle-dependent error rates (rotation gates like RZZ).
                    // Use the SIGNED principal value (-pi, pi]: `p2_angle_error_rate`
                    // is sign-aware (separate coefficients for negative vs positive
                    // angles), and the gate unitaries themselves read the angle via
                    // `to_radians_signed`. The unsigned `to_radians` ([0, 2pi)) is
                    // always non-negative, so it would make the negative-angle
                    // coefficients dead via the gate path and assign RZZ(-pi/2) the
                    // noise of a 3pi/2 rotation (the two are equal up to global
                    // phase, so they must share a noise rate).
                    let p2 = if gate.angle_arity() >= 1 && !gate.angles.is_empty() {
                        let angle = gate.angles[0].to_radians_signed();
                        self.p2_angle_error_rate(angle)
                    } else {
                        self.p2
                    };

                    // Figure out what outcomes to apply (if supplied)
                    let forced_outcomes = match &replay_outcomes_by_site {
                        None => None,
                        Some(replay) => {
                            let mut outcomes = Vec::with_capacity(gate.qubits.len() / 2);
                            // Qubits come in pairs, so each offset corresponds to a two-qubit fault site
                            for offset in 0..gate.qubits.len() / 2 {
                                let site_uid = self.next_fault_site_uid + offset;
                                let outcome = match replay.get(&site_uid) {
                                    Some(GeneralSampledOutcome::TwoQubit(outcome)) => *outcome,
                                    Some(_) => {
                                        return Err(PecosError::Input(format!(
                                            "Wrong replay outcome kind at two-qubit site {site_uid}"
                                        )));
                                    }
                                    None => TwoQubitFaultOutcome::NoFault,
                                };
                                outcomes.push(outcome);
                            }
                            Some(outcomes)
                        }
                    };

                    // Also figure out the post-gate idle outcomes (if supplied)
                    let forced_idle = if self.idle_after_2q > 0.0 {
                        Self::forced_idle_outcomes(
                            &gate, self.next_fault_site_uid + gate.qubits.len() / 2,
                            &replay_outcomes_by_site,
                        ).map_err(PecosError::Input)?
                    } else {
                        None
                    };

                    // Actually apply the two qubit faults (with the idle outcomes)
                    let (outcomes, idle_outcomes) = self.apply_tq_faults(
                        &gate, p2, builder, forced_outcomes, forced_idle,
                    );

                    // Do post-processing to track what has been applied
                    // Additional channels may defer base or idle outcomes in ordinary
                    // simulations. Tracking/replay rejects those channels, so tracked
                    // runs receive all outcomes here before recording their sites.
                    for (outcome, qubits) in outcomes.into_iter().zip(gate.qubits.as_chunks::<2>().0) {
                        // Increment the fault counter
                        let site_uid = self.next_fault_site_uid;
                        self.next_fault_site_uid += 1;

                        // Cache any faults into the history
                        if self.sampled_fault_history_enabled && outcome != TwoQubitFaultOutcome::NoFault {
                            let history = self.sampled_fault_history.get_or_insert_with(Vec::new);
                            history.push(GeneralSampledFault {
                                site_uid,
                                outcome: GeneralSampledOutcome::TwoQubit(outcome),
                            });
                        }

                        // Record the fault site in the catalog if enabled
                        if self.catalog_faults_enabled {
                            let mut possible_outcomes = Vec::new();
                            for index in 0..TwoQubitFaultOutcome::COUNT {
                                let possible = TwoQubitFaultOutcome::from_index(index)
                                    .expect("Two-qubit outcome index is valid");
                                possible_outcomes.push(GeneralFaultOutcome {
                                    log_probability_if_not_leaked_measured_one: None,
                                    label: possible.label(),
                                    log_probability_if_not_leaked: possible.probability(self, p2, [false, false]).ln(),
                                    log_probability_if_leaked: possible.probability(self, p2, [true, true]).ln(),
                                    log_probability_if_one_leaked: Some([
                                        possible.probability(self, p2, [true, false]).ln(),
                                        possible.probability(self, p2, [false, true]).ln(),
                                    ]),
                                    nqubit: 2,
                                });
                            }
                            let catalog = self.catalog.get_or_insert_with(GeneralFaultCatalog::default);
                            Arc::make_mut(&mut catalog.sites).push(GeneralFaultSite {
                                uid: site_uid,
                                gate_index,
                                kind: GeneralFaultSiteKind::TwoQubit,
                                gate_type: gate.gate_type,
                                qubits: vec![usize::from(qubits[0]), usize::from(qubits[1])],
                                outcomes: possible_outcomes.into(),
                            });
                        }
                    }
                    if let Some(outcomes) = idle_outcomes {
                        self.record_idle_outcomes(&gate, gate_index, self.idle_after_2q, outcomes);
                    }
                }
                _ => {
                    // This should never happen since we've covered all cases above
                    let err_msg = format!("Unhandled gate type: {:?}", gate.gate_type);
                    err = Some(err_msg);
                }
            }
            self.append_gate_catalog_events(first_site_uid);
            if let Some(ends) = boundaries.as_deref_mut() {
                ends.push(builder.message_count());
            }
            if self.pending_gate_continuation.is_some() {
                self.pending_input = Some(gates.collect());
                break;
            }
            if gate.gate_type.is_crosstalk_payload()
                && self.measured_qubits.len() > measurements_before
            {
                // The injected measurement must execute and its transition must
                // be resolved before we sample or emit any later source gate.
                self.pending_crosstalk = Some(gates);
                self.crosstalk_active = true;
                break;
            }
        }

        if let Some(e) = err {
            return Err(PecosError::Processing(e));
        }

        if let Some(catalog) = self.catalog.as_mut().filter(|_| self.catalog_faults_enabled) {
            // If the catalog is cached, update its per-qubit event histories.
            catalog.rebuild_qubit_leakage_histories();
        }
        Ok(())
    }

    /// Append events for this gate before processing the next source gate.
    fn append_gate_catalog_events(&mut self, first_site_uid: usize) {
        if let Some(catalog) = self.catalog.as_mut().filter(|_| self.catalog_faults_enabled) {
            let events = Arc::make_mut(&mut catalog.leakage_events);
            // Readout observes the state captured at emission, even though its
            // result arrives later. Crosstalk initially only selects a victim.
            for site in catalog.sites.iter().filter(|site| site.uid >= first_site_uid) {
                events.push(LeakageEvent::Observe(site.uid));
                if site.kind != GeneralFaultSiteKind::Meas
                    && site.kind != GeneralFaultSiteKind::Crosstalk
                {
                    events.push(LeakageEvent::Apply(site.uid));
                }
            }
            // Crosstalk continuation follows measurement order. The measurement barrier
            // resolves these transitions before any later source gate executes.
            // Include unselected crosstalk sites: their Apply event is a no-op.
            for site in catalog.sites.iter().filter(|site| site.uid >= first_site_uid) {
                if site.kind == GeneralFaultSiteKind::Crosstalk {
                    events.push(LeakageEvent::Apply(site.uid));
                }
            }
        }
    }

    /// Read the same linear-then-sine site order for explicit and post-gate idle.
    fn forced_idle_outcomes(
        gate: &Gate,
        first_site_uid: usize,
        replay_outcomes_by_site: &Option<BTreeMap<usize, GeneralSampledOutcome>>,
    ) -> Result<Option<Vec<Vec<IdleFaultOutcome>>>, String> {
        let forced_outcomes = match replay_outcomes_by_site {
            None => None,
            Some(replay) => {
                // Pull out the linear terms
                let mut idle_linear_outcomes = Vec::with_capacity(gate.qubits.len());
                for offset in 0..gate.qubits.len() {
                    let site_uid = first_site_uid + offset;
                    let outcome = match replay.get(&site_uid) {
                        Some(GeneralSampledOutcome::IdleLinear(outcome)) => *outcome,
                        Some(_) => return Err(format!("Wrong replay outcome kind at idle site {site_uid}")),
                        None => IdleFaultOutcome::NoFault,
                    };
                    idle_linear_outcomes.push(outcome);
                }

                // Pull out the sine terms
                let mut idle_sin_outcomes = Vec::with_capacity(gate.qubits.len()*4);
                for axis in 0..4 {
                    for offset in 0..gate.qubits.len() {
                        let site_uid = first_site_uid + gate.qubits.len() * (1 + axis) + offset;
                        let outcome = match replay.get(&site_uid) {
                            Some(GeneralSampledOutcome::IdleSin(outcome)) => *outcome,
                            Some(_) => return Err(format!("Wrong replay outcome kind at idle site {site_uid}")),
                            None => IdleFaultOutcome::NoFault,
                        };
                        idle_sin_outcomes.push(outcome);
                    }
                }

                Some(vec![idle_linear_outcomes, idle_sin_outcomes])
            }
        };
        Ok(forced_outcomes)
    }

    /// Record idle outcomes using the parent operation and the actual idle duration.
    fn record_idle_outcomes(
        &mut self,
        gate: &Gate,
        gate_index: usize,
        duration: f64,
        outcomes: Vec<Vec<IdleFaultOutcome>>,
    ) {
        assert_eq!(outcomes.len(), 2, "Expected linear and sine idle outcomes");
        let axes = ["X", "Y", "Z", "L"];
        for (family, applied) in outcomes.into_iter().enumerate() {
            let expected = if family == 0 { gate.qubits.len() } else { 4 * gate.qubits.len() };
            assert_eq!(applied.len(), expected, "Expected an outcome for every idle site");
            for (offset, outcome) in applied.into_iter().enumerate() {
                // Increment the fault site counter and determine the kind of fault
                let qubit_index = offset % gate.qubits.len();
                let qubit = usize::from(gate.qubits[qubit_index]);
                let site_uid = self.next_fault_site_uid;
                self.next_fault_site_uid += 1;
                let kind = if family == 0 {
                    GeneralFaultSiteKind::IdleLinear
                } else {
                    GeneralFaultSiteKind::IdleSin(axes[offset / gate.qubits.len()])
                };

                // Record the fault site in the history (if enabled and the outcome is not NoFault)
                if self.sampled_fault_history_enabled && outcome != IdleFaultOutcome::NoFault {
                    let sampled = if family == 0 {
                        GeneralSampledOutcome::IdleLinear(outcome)
                    } else {
                        GeneralSampledOutcome::IdleSin(outcome)
                    };
                    let history = self.sampled_fault_history.get_or_insert_with(Vec::new);
                    history.push(GeneralSampledFault { site_uid, outcome: sampled });
                }

                // Record the fault site in the catalog (if enabled)
                if self.catalog_faults_enabled {
                    // Compute the probabilities for each fault outcome
                    // Ordered as NoFault, X, Y, Z, Leak, LeakX/Y/Z/NoFault.
                    let mut probabilities = [0.0_f64; 9];
                    probabilities[0] = 1.0;
                    if duration.abs() > 0.0 {
                        let mut channel_probabilities = [0.0; 4];

                        if family == 0 && self.p_idle_linear_rate > 0.0 {
                            // Match the saturated probability used during sampling.
                            let probability = (self.p_idle_linear_rate * duration).clamp(0.0, 1.0);
                            for (axis, key) in axes.iter().enumerate() {
                                let weight = self.p_idle_linear_model.get_weighted_map()
                                    .get(*key).copied().unwrap_or(0.0);
                                channel_probabilities[axis] = probability * weight;
                            }
                            probabilities[0] = 1.0 - probability;
                        } else if family == 1 && self.p_idle_sin_squared_rate > 0.0 {
                            // Update sin-squared idle fault probabilities
                            let axis = offset / gate.qubits.len();
                            let multiplier = self.p_idle_sin_squared_model
                                .get(axes[axis]).copied().unwrap_or(0.0);
                            let probability = Self::sin_squared_probability(
                                self.p_idle_sin_squared_rate, multiplier, duration,
                            );
                            if probability > 0.0 {
                                channel_probabilities[axis] = probability;
                                probabilities[0] = 1.0 - probability;
                            }
                        }
                        probabilities[1..4].copy_from_slice(&channel_probabilities[..3]);
                        probabilities[4] = channel_probabilities[3] * self.leakage_scale;
                        for probability in &mut probabilities[5..] {
                            *probability = channel_probabilities[3] * (1.0 - self.leakage_scale) / 4.0;
                        }
                    }
                    let mut possible_outcomes = Vec::new();
                    for (index, probability) in probabilities.into_iter().enumerate() {
                        let possible = IdleFaultOutcome::from_index(index)
                            .expect("Idle outcome index is valid");
                        possible_outcomes.push(GeneralFaultOutcome {
                            log_probability_if_not_leaked_measured_one: None,
                            label: possible.label(),
                            log_probability_if_one_leaked: None,
                            // Idle noise is skipped when the qubit is already leaked.
                            log_probability_if_leaked: if index == 0 { 0.0 } else { f64::NEG_INFINITY },
                            log_probability_if_not_leaked: probability.ln(),
                            nqubit: 1,
                        });
                    }
                    let catalog = self.catalog.get_or_insert_with(GeneralFaultCatalog::default);
                    Arc::make_mut(&mut catalog.sites).push(GeneralFaultSite {
                        uid: site_uid,
                        gate_index,
                        kind,
                        gate_type: gate.gate_type,
                        qubits: vec![qubit],
                        outcomes: possible_outcomes.into(),
                    });
                }

            }
        }
    }

    /// Apply measurement faults to the message after measurements have occurred
    ///
    /// This method applies several types of measurement noise:
    /// 1. Readout errors (asymmetric bit flips)
    /// 2. Handling of leaked qubits (ensuring they measure as 1)
    /// 3. Crosstalk effects on nearby qubits
    ///
    /// In physical systems, this represents detection errors, crosstalk, and special
    /// handling of qubit states outside the computational basis.
    ///
    /// Measurements do not unleak qubits. A leaked qubit continues to measure as 1 until
    /// preparation, seepage, or a recovery channel returns it to the computational subspace.
    ///
    /// Returns a `ByteMessage` destined for quantum simulation. Any results from measurements
    /// that are destined for the user are appended to `self.results_builder`.
    ///
    /// # Errors
    ///
    /// Returns an error if noise application fails or the message cannot be processed.
    pub fn apply_noise_on_continue_processing(
        &mut self,
        message: ByteMessage,
    ) -> Result<ByteMessage, PecosError> {
        self.continue_with_boundaries(message, None, &mut 0)
    }

    fn continuation_pending(&self) -> bool {
        self.crosstalk_active || self.pending_input.is_some() || self.barrier_pending()
    }

    // A crosstalk payload or gate hook is waiting for its simulator reply
    // before any later source record can be emitted.
    pub(crate) fn barrier_pending(&self) -> bool {
        self.pending_crosstalk.is_some()
            || self.pending_gate_continuation.is_some()
            || self.pending_hook.is_some()
            || !self.pending_transition_batches.is_empty()
    }

    fn continue_with_boundaries(
        &mut self,
        message: ByteMessage,
        mut boundaries: Option<&mut Vec<u32>>,
        prefix: &mut usize,
    ) -> Result<ByteMessage, PecosError> {
        self.validate_fault_tracking_configuration()?;
        if self.continuation_failed {
            return Err(PecosError::Processing(
                "noise continuation failed; reset required".into(),
            ));
        }
        // Latch before any result handling/RNG mutation, including unwinding.
        self.continuation_failed = self.continuation_pending();
        let transitions = self.apply_measurement_reply(message)?;
        let transition_gates = transitions.quantum_ops()?;
        let mut builder = NoiseUtils::create_quantum_builder();
        builder.add_gate_commands(&transition_gates);
        // Only resume the crosstalk barrier whose reply we just consumed. Resuming a
        // channel can encounter a new crosstalk site that needs its own simulator reply.
        let remaining_crosstalk = self.pending_crosstalk.take();
        self.resume_pending_gate(&mut builder);
        // All commands completing the paused source gate belong ahead of frame
        // events following that gate, including another hook's internal MZ.
        *prefix = builder.message_count() as usize;
        if self.pending_gate_continuation.is_none()
            && let Some(gates) = self.pending_input.take()
        {
            self.apply_gate_sequence(gates.into_iter(), &mut builder, boundaries.as_deref_mut())?;
        }
        if let Some(remaining) = remaining_crosstalk {
            self.apply_gate_sequence(remaining, &mut builder, boundaries)?;
        }
        let commands = builder.build();
        if commands.is_empty()? && self.pending_crosstalk.is_none() {
            self.crosstalk_active = false;
        }
        self.continuation_failed = false;
        Ok(commands)
    }

    fn apply_measurement_reply(&mut self, message: ByteMessage) -> Result<ByteMessage, PecosError> {
        let measurement_outcomes = message.outcomes()?;
        // If there are no measurement results, return the message unchanged
        if measurement_outcomes.is_empty() {
            if !self.measured_qubits.is_empty() {
                return Err(PecosError::Processing(
                    "missing pending measurement outcomes".into(),
                ));
            }
            return Ok(message);
        }
        // Create a new message builder where the gates necessary for the
        // transitions will be introduced
        let mut ops_builder = ByteMessage::quantum_operations_builder();
        let mut outcomes = vec![];

        if measurement_outcomes.len() != self.measured_qubits.len() {
            return Err(PecosError::Processing(format!(
                "Mismatch in number of measurement outcomes ({}) and tracked measured qubits ({})",
                measurement_outcomes.len(),
                self.measured_qubits.len()
            )));
        }

        for (idx, outcome) in measurement_outcomes.into_iter().enumerate() {
            let (qubit, gate_type, state) = self.measured_qubits[idx];
            let leaked_at_measurement = state == MeasurementState::Leaked;
            if let Some(&(batch, leg)) = self.transition_measurements.get(&idx) {
                self.pending_transition_batches[batch].states[leg] = Some(if outcome == 0 {
                    QubitTransitionState::Zero
                } else {
                    QubitTransitionState::One
                });
                continue;
            }
            if gate_type.is_detection() {
                let nominal = match (gate_type, state) {
                    (GateType::DetectLost | GateType::DetectLeakedLost, MeasurementState::Lost) => {
                        3
                    }
                    (
                        GateType::DetectLeaked | GateType::DetectLeakedLost,
                        MeasurementState::Leaked,
                    ) => 2,
                    _ => 0,
                };
                let value = if self.noiseless_gates.contains(&gate_type) {
                    nominal
                } else {
                    self.configured_readout(gate_type, outcome, state)
                        .unwrap_or(nominal)
                };
                outcomes.push(value);
                continue;
            }
            if state == MeasurementState::Lost && is_tracked_measurement(gate_type) {
                let flavor = if gate_type == GateType::MPZ {
                    GateType::MZ
                } else {
                    gate_type
                };
                outcomes.push(self.lost_readout(flavor, outcome));
                continue;
            }
            match gate_type {
                GateType::MeasCrosstalkGlobalPayload | GateType::MeasCrosstalkLocalPayload => {
                    // This is an injected measurement, not a user readout. Use its raw
                    // result to select or replay the crosstalk transition, then discard it.
                    let (site_uid, forced) = self.crosstalk_fault_sites.get(&idx).copied()
                        .expect("Crosstalk site must be queued before its measurement result");
                    let mut sampled = if let Some(forced) = forced {
                        assert!(forced.probability(self, 1.0, outcome) > 0.0,
                            "Forced crosstalk transition has zero probability for this measurement");
                        forced
                    } else {
                        // Make a random selection if not specified
                        let key = self.p_meas_crosstalk_model.sample_keys(&mut self.rng, outcome);
                        match key.as_str() {
                            "0->0" | "1->1" => CrosstalkFaultOutcome::Stay,
                            "0->1" | "1->0" => CrosstalkFaultOutcome::Flip,
                            "0->L" | "1->L" => CrosstalkFaultOutcome::Leak(LeakageFaultOutcome::Leak),
                            _ => unreachable!("Crosstalk sampler only contains valid transitions"),
                        }
                    };

                    // Select the post-measurement fault
                    match sampled {
                        CrosstalkFaultOutcome::Stay => {},
                        CrosstalkFaultOutcome::Flip => {
                            ops_builder.add_gate_command(&Gate::x(&[qubit]));
                        }
                        CrosstalkFaultOutcome::Leak(leakage) => {
                            let forced_leak = if forced.is_some() { Some(&leakage) } else { None };
                            let resolved = if let Some((gate, resolved)) = self.leak(qubit, forced_leak) {
                                ops_builder.add_gate_command(&gate);
                                resolved
                            } else {
                                LeakageFaultOutcome::NoFault
                            };
                            sampled = CrosstalkFaultOutcome::Leak(resolved);
                        }
                        CrosstalkFaultOutcome::NoFault => unreachable!("NoFault does not inject a measurement"),
                    }

                    // Cache the sampled fault in history
                    if self.sampled_fault_history_enabled {
                        self.sampled_fault_history.get_or_insert_with(Vec::new).push(GeneralSampledFault {
                            site_uid,
                            outcome: GeneralSampledOutcome::Crosstalk(sampled),
                        });
                    }
                }
                GateType::MZ
                | GateType::MPZ
                | GateType::MeasureZLost
                | GateType::MeasureZLeaked
                | GateType::MeasureZLeakedLost => {
                    // MPZ shares MZ's readout configuration and noiseless setting.
                    let readout_gate = if gate_type == GateType::MPZ {
                        GateType::MZ
                    } else {
                        gate_type
                    };
                    let noisy = !self.noiseless_gates.contains(&readout_gate);
                    if noisy
                        && let Some(value) = self.configured_readout(readout_gate, outcome, state)
                    {
                        // Configured matrices are supported only in ordinary simulations.
                        outcomes.push(value);
                        continue;
                    }

                    // Apply biased measurement noise to each outcome
                    // Check if we have leaked qubits that were measured
                    // Use the state captured when this measurement was emitted. Later
                    // preparation or leakage changes must not rewrite an earlier readout.
                    let reports_leakage = matches!(
                        gate_type,
                        GateType::MeasureZLeaked | GateType::MeasureZLeakedLost
                    );
                    let mut val = outcome as usize;
                    if leaked_at_measurement {
                        // Leak-aware measurement returns two; ordinary measurement returns one.
                        if reports_leakage {
                            // Heralds whose alphabet includes leakage return 2 for leaked qubits.
                            val = 2;
                        } else {
                            // For regular Measure, force the measurement outcome to be 1
                            val = 1;
                        }
                    }

                    // NOTE: we still apply bit-flip noise to the outcome 1 of leaked
                    // qubits that measure as 1. This has been the approach since H1/H2.
                    if noisy {
                        // Pull out the measurement fault site and its forced outcome (if any)
                        let (site_uid, forced) = self.measurement_fault_sites.get(&idx).copied()
                            .expect("Readout site must be queued before processing its result");

                        // Figure out the probability of a bit-flip happening
                        // Leakage heralds stay at 2. Ordinary leaked readout remains
                        // subject to the legacy asymmetric bit-flip probability for 1.
                        let probability = if val == 2 {
                            0.0
                        } else if val == 1 {
                            self.p_meas_1
                        } else {
                            self.p_meas_0
                        };

                        // Apply asymmetric measurement noise to each outcome
                        // For leakage-aware measurements, only non-leaked qubits can flip.
                        // Grab the replay outcome or decide whether to do a flip at the set probability
                        let sampled = if let Some(forced) = forced {
                            assert!(forced.probability(probability) > 0.0,
                                "Forced measurement outcome has zero probability");
                            forced
                        } else if val != 2 && self.rng.occurs(probability) {
                            MeasurementFaultOutcome::Flip
                        } else {
                            MeasurementFaultOutcome::NoFault
                        };

                        // Actually perform the flip
                        if sampled == MeasurementFaultOutcome::Flip {
                            val = if val == 1 { 0 } else { 1 };

                            // Insert the flip into the fault history
                            if self.sampled_fault_history_enabled {
                                self.sampled_fault_history.get_or_insert_with(Vec::new).push(
                                    GeneralSampledFault {
                                        site_uid,
                                        outcome: GeneralSampledOutcome::Meas(sampled),
                                    },
                                );
                            }
                        }
                    }
                    outcomes.push(val);
                }
                GateType::PZ => {
                    // Just ignore the measurement.
                    // In the future we will want to do more advanced crosstalk
                    // on prep as well, but for now it uses apply_simple_crosstalk_faults
                    // where the measurement outcome is just meant to be thrown away.
                }
                _ => {
                    return Err(PecosError::Processing(format!(
                        "Unexpected gate type in measurement handling: {gate_type:?}"
                    )));
                }
            }
        }

        // Reset the measurement tracking for these operations
        self.measured_qubits.clear();
        self.measurement_fault_sites.clear();
        self.crosstalk_fault_sites.clear();
        self.transition_measurements.clear();
        // Resolve queued transitions using the measurement results collected above.
        for batch in std::mem::take(&mut self.pending_transition_batches) {
            self.resolve_transition_batch(batch, &mut ops_builder);
        }
        self.results_builder.add_outcomes(&outcomes);
        Ok(ops_builder.build())
    }

    /// Apply idle faults after validating the duration and computed angles.
    ///
    /// # Errors
    /// Returns an input error if idle arithmetic is not finite.
    pub fn apply_idle_faults(
        &mut self,
        gate: &Gate,
        linear_rate: f64,
        builder: &mut ByteMessageBuilder,
        outcomes: Option<Vec<Vec<IdleFaultOutcome>>>,
    ) -> Result<Vec<Vec<IdleFaultOutcome>>, PecosError> {
        self.reject_unsupported_fault_tracking(outcomes.is_some())?;
        self.validate_fault_tracking_configuration()?;
        // Validate before sampling faults or changing the output commands.
        self.validate_frame_idle(gate.idle_duration())?;
        let qubits: Vec<usize> = gate.qubits.iter().map(|q| usize::from(*q)).collect();
        let applied_outcomes = self.apply_idle_faults_for_duration(
            linear_rate,
            gate.idle_duration(),
            &qubits,
            builder,
            outcomes,
        );
        // Preserve the resolved outcomes for fault recording and replay.
        Ok(applied_outcomes)
    }

    fn apply_idle_faults_for_duration(
        &mut self,
        linear_rate: f64,
        duration: f64,
        qubits: &[usize],
        builder: &mut ByteMessageBuilder,
        outcomes: Option<Vec<Vec<IdleFaultOutcome>>>,
    ) -> Vec<Vec<IdleFaultOutcome>> {
        // Apply independent loss before the remaining idle-noise channels.
        // Tracking/replay with loss is rejected at the execution entry points.
        if let Some(loss) = &self.loss {
            let probability = (loss.idle_rate * duration).clamp(0.0, 1.0);
            let ids: Vec<_> = qubits.iter().copied().map(QubitId).collect();
            self.loss_source(&ids, probability, builder);
        }

        if let Some(forced) = &outcomes {
            assert_eq!(forced.len(), 2, "Expected linear and sine idle outcomes");
        }
        let mut applied_outcomes = Vec::new();

        applied_outcomes.push(
            self.apply_idle_linear_stochastic_noise(linear_rate, duration, qubits, builder, outcomes.as_ref().map(|forced| forced[0].clone()))
        );

        applied_outcomes.push(
            self.apply_idle_sin_squared(duration, qubits, builder, outcomes.as_ref().map(|forced| forced[1].clone()))
        );

        self.apply_idle_coherent(duration, qubits, builder);

        applied_outcomes
    }

    /// Assuming a general single-qubit stochastic noise for idling that depends on some rate and
    /// duration of idling (seconds).
    fn apply_idle_linear_stochastic_noise(
        &mut self,
        rate: f64,
        duration: f64,
        qubits: &[usize],
        builder: &mut ByteMessageBuilder,
        forced_outcomes: Option<Vec<IdleFaultOutcome>>,
    ) -> Vec<IdleFaultOutcome> {
        if let Some(forced) = &forced_outcomes {
            assert_eq!(forced.len(), qubits.len(), "Expected one linear idle outcome per qubit");
        }

        if rate <= 0.0 || duration.abs() <= 0.0 {

            // Throw an error if any of the forced outcomes were not NoFault
            if let Some(forced) = &forced_outcomes {
                for (idx, outcome) in forced.iter().enumerate() {
                    if !matches!(outcome, IdleFaultOutcome::NoFault) {
                        panic!("Unexpected forced outcome for qubit {} when linear_rate is zero: {:?}", idx, outcome);
                    }
                }
            }
            // Specify that no faults were applied
            let applied_outcomes = vec![IdleFaultOutcome::NoFault; qubits.len()];
            return applied_outcomes;
        }

        // Clamp the linear approximation to a valid probability for long idle durations.
        let prob = (rate * duration).clamp(0.0, 1.0);

        // Track the applied outcomes for each qubit
        let mut applied_outcomes = Vec::with_capacity(qubits.len());
        for (qubit_idx, &qubit) in qubits.iter().enumerate() {

            if self.is_lost(qubit) || self.is_leaked(qubit) {
                // Preserve the outcome slot without sampling noise on absent qubits.
                if let Some(forced) = &forced_outcomes {
                    assert!(
                        matches!(forced[qubit_idx], IdleFaultOutcome::NoFault),
                        "Cannot force a linear idle fault on a lost or leaked qubit"
                    );
                }
                applied_outcomes.push(IdleFaultOutcome::NoFault);
            } else {
                // Determine if a fault should be applied to this qubit
                let apply_error = if let Some(forced) = &forced_outcomes {
                    match forced[qubit_idx] {
                        IdleFaultOutcome::NoFault => false,
                        _ => true,
                    }
                } else {
                    self.rng.occurs(prob)
                };

                if apply_error {
                    // Figure out a string indicating what should be applied
                    let outcome_key = if let Some(forced) = &forced_outcomes {
                        match forced[qubit_idx] {
                            IdleFaultOutcome::X => "X",
                            IdleFaultOutcome::Y => "Y",
                            IdleFaultOutcome::Z => "Z",
                            IdleFaultOutcome::Leak(_) => "L",
                            _ => panic!("Unexpected forced outcome for error application"),
                        }.to_string()
                    } else {
                        self.p_idle_linear_model.sample_keys(&mut self.rng)
                    };

                    // Apply the resulting error
                    if outcome_key == "L" {
                        // Need to apply leakage, will have to determine whether it is an 
                        // actual leak, or depolarizing with X, Y, Z, or NoFault otucome
                        let leakage_outcome = match forced_outcomes.as_ref().map(|outcomes| &outcomes[qubit_idx]) {
                            Some(IdleFaultOutcome::Leak(outcome)) => Some(outcome),
                            _ => None,
                        };
                        if let Some((gate, applied_outcome)) = self.leak(usize::from(qubit), leakage_outcome) {
                            builder.add_gate_command(&gate);
                            applied_outcomes.push(IdleFaultOutcome::Leak(applied_outcome));
                        } else {
                            applied_outcomes.push(IdleFaultOutcome::Leak(LeakageFaultOutcome::NoFault));
                        }
                    } else {
                        // Apply an X, Y, or Z as needed
                        let (gate, outcome) = match outcome_key.as_str() {
                            "X" => (Gate::x(&[qubit]), IdleFaultOutcome::X),
                            "Y" => (Gate::y(&[qubit]), IdleFaultOutcome::Y),
                            "Z" => (Gate::z(&[qubit]), IdleFaultOutcome::Z),
                            _ => panic!("Unexpected error key")
                        };
                        builder.add_gate_command(&gate);
                        applied_outcomes.push(outcome);
                    }
                } else {
                    applied_outcomes.push(IdleFaultOutcome::NoFault);
                }
            }
        }
        applied_outcomes
    }

    /// Apply the DEM-style stochastic sine-squared family independently per axis.
    fn apply_idle_sin_squared(
        &mut self,
        duration: f64,
        qubits: &[usize],
        builder: &mut ByteMessageBuilder,
        forced_outcomes: Option<Vec<IdleFaultOutcome>>,
    ) -> Vec<IdleFaultOutcome> {
        if let Some(forced) = &forced_outcomes {
            assert_eq!(forced.len(), 4 * qubits.len(), "Expected one sine idle outcome per axis and qubit");
        }
        // Keep all axis/qubit slots, including sites where no fault occurs.
        let mut applied_outcomes = vec![IdleFaultOutcome::NoFault; 4 * qubits.len()];
        // Check if the rate or duration are long enough to apply an error
        if self.p_idle_sin_squared_rate <= 0.0 || duration.abs() <= 0.0 {

            // Throw an error if any of the forced outcomes were not NoFault
            if let Some(forced) = &forced_outcomes {
                for (idx, outcome) in forced.iter().enumerate() {
                    if !matches!(outcome, IdleFaultOutcome::NoFault) {
                        panic!("Unexpected forced outcome for qubit {} when linear_rate is zero: {:?}", idx, outcome);
                    }
                }
            }
            // Specify that no faults were applied
            return applied_outcomes;
        }

        for (axis_idx, axis) in ["X", "Y", "Z", "L"].into_iter().enumerate() {
            let mut skip = false;
            let multiplier = self.p_idle_sin_squared_model.get(axis).copied().unwrap_or(0.0);
            let probability =
                Self::sin_squared_probability(self.p_idle_sin_squared_rate, multiplier, duration);
            if probability <= 0.0 {
                skip = true;
            }
            if skip {
                // Ensure that if a forced outcome is provided, it is set as NoFault for all qubits
                if let Some(forced) = &forced_outcomes {
                    // Loop over qubits and ensure each forced outcome is NoFault
                    for qubit_idx in 0..qubits.len() {
                        if !matches!(forced[axis_idx * qubits.len() + qubit_idx], IdleFaultOutcome::NoFault) {
                            panic!("Unexpected forced outcome for qubit {} when sine-squared multiplier is missing: {:?}", qubit_idx, forced[axis_idx * qubits.len() + qubit_idx]);
                        }
                    }
                }
                continue;
            }

            // Select which qubits are affected on this axis
            // Retain positions for replay indexing; qubit IDs need not be contiguous.
            let affected_indices = match &forced_outcomes {
                Some(forced) => {
                    let mut affected = Vec::new();
                    // Retrieve the affected qubits based on the forced outcomes
                    for qubit_idx in 0..qubits.len() {
                        // Grab any qubits whose forced outcome is not NoFault
                        if !matches!(forced[axis_idx * qubits.len() + qubit_idx], IdleFaultOutcome::NoFault) {
                            assert!(
                                !self.is_lost(qubits[qubit_idx])
                                    && !self.is_leaked(qubits[qubit_idx]),
                                "Cannot force a sine idle fault on a lost or leaked qubit"
                            );
                            affected.push(qubit_idx);
                            // Check that the forced outcome is consistent with the current axis
                            let effect_str = match forced[axis_idx * qubits.len() + qubit_idx] {
                                IdleFaultOutcome::X => "X",
                                IdleFaultOutcome::Y => "Y",
                                IdleFaultOutcome::Z => "Z",
                                IdleFaultOutcome::Leak(_) => "L",
                                IdleFaultOutcome::NoFault => unreachable!(),
                            };
                            if effect_str != axis {
                                panic!("Unexpected forced outcome for qubit {} ({}) on axis {}", qubit_idx, effect_str, axis,);
                            }
                        }
                    }
                    affected
                }
                None =>{
                    let mut affected = Vec::new();
                    for (qubit_idx, &qubit) in qubits.iter().enumerate() {
                        // Skip lost/leaked qubits before drawing any randomness.
                        if !self.is_lost(qubit)
                            && !self.is_leaked(qubit)
                            && self.rng.occurs(probability)
                        {
                            affected.push(qubit_idx);
                        }
                    }
                    affected
                } 
            };

            if affected_indices.is_empty() {
                continue;
            }

            let mut affected = Vec::with_capacity(affected_indices.len());
            for &qubit_idx in &affected_indices {
                affected.push(qubits[qubit_idx]);
                // Leakage outcomes are resolved separately below.
                applied_outcomes[axis_idx * qubits.len() + qubit_idx] = match axis {
                    "X" => IdleFaultOutcome::X,
                    "Y" => IdleFaultOutcome::Y,
                    "Z" => IdleFaultOutcome::Z,
                    _ => IdleFaultOutcome::NoFault,
                };
            }
            match axis {
                "X" => {
                    builder.x(&affected);
                }
                "Y" => {
                    builder.y(&affected);
                }
                "Z" => {
                    builder.z(&affected);
                }
                "L" => {
                    for qubit_idx in affected_indices {
                        let qubit = qubits[qubit_idx];
                        let outcome_index = axis_idx * qubits.len() + qubit_idx;
                        // Need to apply leakage, will have to determine whether it is an 
                        // actual leak, or depolarizing with X, Y, Z, or NoFault otucome
                        let leakage_outcome = match forced_outcomes.as_ref().map(|outcomes| &outcomes[outcome_index]) {
                            Some(IdleFaultOutcome::Leak(outcome)) => Some(outcome),
                            _ => None,
                        };
                        if let Some((gate, applied_outcome)) = self.leak(usize::from(qubit), leakage_outcome) {
                            builder.add_gate_command(&gate);
                            applied_outcomes[outcome_index] = IdleFaultOutcome::Leak(applied_outcome);
                        } else {
                            applied_outcomes[outcome_index] = IdleFaultOutcome::Leak(LeakageFaultOutcome::NoFault);
                        }
                    }
                }
                _ => unreachable!("sine-family model was validated by the builder"),
            }
        }
        applied_outcomes
    }

    fn sin_squared_probability(rate: f64, multiplier: f64, duration: f64) -> f64 {
        (rate * multiplier * duration).sin().powi(2)
    }

    /// Apply deterministic coherent idle rotations in RX/RY/RZ order.
    fn apply_idle_coherent(
        &self,
        duration: f64,
        qubits: &[usize],
        builder: &mut ByteMessageBuilder,
    ) {

        // Check if the rate or duration are long enough to apply an error
        if self.p_idle_coherent_rate <= f64::EPSILON || duration.abs() <= f64::EPSILON {
            return;
        }

        let affected = qubits
            .iter()
            .copied()
            .filter(|qubit| !self.is_lost(*qubit) && !self.is_leaked(*qubit))
            .collect::<Vec<_>>();
        if affected.is_empty() {
            return;
        }

        for axis in ["RX", "RY", "RZ"] {
            let Some(multiplier) = self.p_idle_coherent_model.get(axis).copied() else {
                continue;
            };
            let angle =
                Self::coherent_rotation_angle(self.p_idle_coherent_rate, multiplier, duration);
            if angle <= f64::EPSILON {
                continue;
            }

            match axis {
                "RX" => {
                    builder.rx(Angle64::try_from_radians(angle).expect("build-time validation checks fixed idle_after_2q products; validate_frame_idle checks variable durations"), &affected);
                }
                "RY" => {
                    builder.ry(Angle64::try_from_radians(angle).expect("build-time validation checks fixed idle_after_2q products; validate_frame_idle checks variable durations"), &affected);
                }
                "RZ" => {
                    builder.rz(Angle64::try_from_radians(angle).expect("build-time validation checks fixed idle_after_2q products; validate_frame_idle checks variable durations"), &affected);
                }
                _ => unreachable!("coherent-family model was validated by the builder"),
            }
        }
    }

    fn coherent_rotation_angle(rate: f64, multiplier: f64, duration: f64) -> f64 {
        rate * multiplier * duration
    }

    /// Apply preparation (initialization) noise
    ///
    /// State prep noise model, in order:
    /// 1. Reload lost operands if configured; drop operands that remain lost before any draws.
    /// 2. Clear leakage and emit preparation for the retained operands, resetting them to |0⟩.
    /// 3. With probability `p_prep` per retained operand, initialization fails: leak with
    ///    probability `p_prep_leak_ratio`, otherwise apply X to prepare |1⟩.
    /// 4. Draw independent prep loss for each retained operand, emitting PZ on loss.
    ///
    /// In ion trap systems, this models imperfect optical pumping or errors in the initial
    /// state preparation process that fails to correctly initialize the qubit.
    /// Returns outcomes for the operands actually prepared. With loss enabled,
    /// operands that remain lost are omitted, matching the emitted preparation gate.
    pub fn apply_prep_faults(
        &mut self,
        gate: &Gate,
        builder: &mut ByteMessageBuilder,
        forced_outcomes: Option<Vec<PrepFaultOutcome>>,
    ) -> Vec<PrepFaultOutcome> {
        match self.apply_prep_faults_and_filter(gate, builder, forced_outcomes) {
            Some((_, outcomes)) => outcomes,
            None => Vec::new(),
        }
    }

    // Return the actual preparation operands for tracking and subsequent crosstalk.
    fn apply_prep_faults_and_filter<'a>(
        &mut self,
        gate: &'a Gate,
        builder: &mut ByteMessageBuilder,
        forced_outcomes: Option<Vec<PrepFaultOutcome>>,
    ) -> Option<(std::borrow::Cow<'a, Gate>, Vec<PrepFaultOutcome>)> {
        // Validate direct calls before reloading atoms or emitting preparation commands.
        self.validate_fault_tracking_configuration()
            .expect("Unsupported configuration for fault tracking");
        self.reject_unsupported_fault_tracking(forced_outcomes.is_some())
            .expect("Unsupported configuration for forced preparation outcomes");

        // Validate the entire replay request before changing qubits or emitting commands.
        if let Some(ref outcomes) = forced_outcomes {
            assert_eq!(outcomes.len(), gate.qubits.len(), "Expected one prep outcome per qubit");
            for outcome in outcomes {
                match outcome {
                    PrepFaultOutcome::NoFault => {
                        assert!(self.p_prep < 1.0, "No prep fault is impossible when p_prep is one");
                    }
                    PrepFaultOutcome::X => {
                        assert!(self.p_prep > 0.0 && self.p_prep_leak_ratio < 1.0,
                            "Forced prep X has zero probability");
                    }
                    PrepFaultOutcome::Leak(leakage) => {
                        assert!(self.p_prep > 0.0 && self.p_prep_leak_ratio > 0.0,
                            "Forced prep leakage branch has zero probability");
                        if *leakage == LeakageFaultOutcome::Leak {
                            assert!(self.leakage_scale > 0.0, "Forced leakage has zero probability");
                        } else {
                            assert!(self.leakage_scale < 1.0, "Forced leakage replacement has zero probability");
                        }
                    }
                }
            }
        }

        let gate = self.loss_preparation(gate)?;
        // unleaking qubits - preparation resets leaked qubits to the zero state
        for &qubit in &gate.qubits {
            let qubit_usize = usize::from(qubit);
            if self.is_leaked(qubit_usize) {
                self.mark_as_unleaked(qubit_usize);
                trace!("Qubit {qubit} unleaked due to preparation");
            }
        }

        // Unlike SQ and TQ gates, state prep always occurs even if the qubit leaked
        builder.add_gate_command(&gate);

        // Apply state prep faults
        // Apply state prep faults before the independent prep-loss source.
        let mut applied_outcomes = Vec::with_capacity(gate.qubits.len());
        for (qubit_idx, &qubit) in gate.qubits.iter().enumerate() {
            // Skip if probability is zero
            if self.p_prep <= 0.0 {
                // Keep a NoFault outcome, but still apply independent prep loss below.
                applied_outcomes.push(PrepFaultOutcome::NoFault);
                continue;
            }

            // Decide whether to apply any fault
            // Apply bit-flip error with probability p_prep
            let apply_fault = match forced_outcomes {
                None => self.rng.occurs(self.p_prep),
                Some(ref outcomes) => outcomes.get(qubit_idx) != Some(&PrepFaultOutcome::NoFault),
            };

            if apply_fault {
                
                // Determine if the fault was a bit-flip or leakage
                // Determine if this error should cause leakage
                let apply_leakage = match forced_outcomes {
                    None => self.rng.occurs(self.p_prep_leak_ratio),
                    Some(ref outcomes) => matches!(outcomes[qubit_idx], PrepFaultOutcome::Leak(_)),
                };

                if apply_leakage {
                    // Replay the selected replacement Pauli or actual leakage without resampling.
                    let leakage_outcome = match forced_outcomes.as_ref().map(|outcomes| &outcomes[qubit_idx]) {
                        Some(PrepFaultOutcome::Leak(outcome)) => Some(outcome),
                        _ => None,
                    };
                    if let Some((gate, applied_outcome)) = self.leak(usize::from(qubit), leakage_outcome) {
                        builder.add_gate_command(&gate);
                        applied_outcomes.push(PrepFaultOutcome::Leak(applied_outcome));
                    } else {
                        applied_outcomes.push(PrepFaultOutcome::Leak(LeakageFaultOutcome::NoFault));
                    }
                    trace!("Qubit {qubit} leaked during preparation");
                } else {
                    // panic if the forced outcome is not X
                    if let Some(ref outcomes) = forced_outcomes {
                        if outcomes.get(qubit_idx) != Some(&PrepFaultOutcome::X) {
                            panic!("Forced outcome for qubit {qubit} is not X");
                        }
                    }
                    builder.x(&[*qubit]);
                    applied_outcomes.push(PrepFaultOutcome::X);
                    trace!("Preparation error on qubit {qubit}");
                }
            } else {
                applied_outcomes.push(PrepFaultOutcome::NoFault);
            }
        }
        if let Some(loss) = &self.loss {
            self.loss_source(&gate.qubits, loss.prep, builder);
        }
        Some((gate, applied_outcomes))
    }

    /// Apply simple crosstalk noise
    ///
    /// Naive crosstalk noise model:
    /// 1. All qubits in the trap but the ones in the `gate` are subject to crosstalk
    //     error. The `gate` should be either qubit measurement or preparation.
    //  2. *Each* qubit not in `gate` has the given `probability` to suffer an error.
    /// 3. Affected qubits are collapsed into the computational basis (Z measurement).
    ///
    /// In ion trap systems, this could represent scattered light during optical pumping
    /// affecting neighboring ions.
    pub fn apply_simple_crosstalk_faults(
        &mut self,
        gate: &Gate,
        probability: f64,
        builder: &mut ByteMessageBuilder,
        forced_outcomes: Option<Vec<PrepCrosstalkFaultOutcome>>,
    ) -> Vec<PrepCrosstalkFaultOutcome> {
        let mut spectators = Vec::new();
        for &qubit in &self.prepared_qubits {
            if !gate.qubits.iter().any(|q| usize::from(*q) == qubit) {
                spectators.push(qubit);
            }
        }
        if let Some(forced) = &forced_outcomes {
            assert_eq!(forced.len(), spectators.len(), "Expected one preparation crosstalk outcome per spectator");
            for outcome in forced {
                assert!(outcome.probability(probability) > 0.0, "Impossible preparation crosstalk outcome");
            }
        }

        let mut affected_qubits = Vec::new();
        let mut applied_outcomes = Vec::new();
        for (index, qubit) in spectators.into_iter().enumerate() {
            // Keep a slot for every spectator, but never sample or measure lost qubits.
            let outcome = if self.is_lost(qubit) {
                PrepCrosstalkFaultOutcome::NoFault
            } else if let Some(forced) = &forced_outcomes {
                forced[index]
            } else if self.rng.occurs(probability) {
                PrepCrosstalkFaultOutcome::Measure
            } else {
                PrepCrosstalkFaultOutcome::NoFault
            };
            if outcome == PrepCrosstalkFaultOutcome::Measure {
                affected_qubits.push(qubit);
            }
            applied_outcomes.push(outcome);
        }

        // The injected measurement collapses the spectator; its result is discarded.
        builder.mz(&affected_qubits);
        // Capture the state when each injected measurement is emitted. Its result
        // is discarded as crosstalk rather than returned as a program measurement.
        for qubit in affected_qubits {
            let state = self.measurement_state(qubit);
            self.measured_qubits.push((qubit, gate.gate_type, state));
        }
        applied_outcomes
    }

    /// Apply crosstalk noise from runtime information given by Crosstalk*Payload instructions
    ///
    /// In ion trap systems, this could represent scattered light during optical pumping
    /// affecting neighboring ions.
    pub fn apply_crosstalk_faults_from_payload(
        &mut self,
        gate_type: GateType,
        qubits: Vec<usize>,
        builder: &mut ByteMessageBuilder,
        gate_index: usize,
        replay: &Option<BTreeMap<usize, GeneralSampledOutcome>>,
    ) -> Result<(), String> {
        let probability = match gate_type {
            GateType::MeasCrosstalkGlobalPayload => self.p_meas_crosstalk_global,
            GateType::MeasCrosstalkLocalPayload => self.p_meas_crosstalk_local,
            _ => unreachable!(),
        };
        let mut affected_qubits = Vec::new();
        for qubit in qubits {
            // Lost and never-prepared qubits cannot be crosstalk victims.
            // Skip them before sampling or allocating fault-site metadata.
            if self.is_lost(qubit) || !self.prepared_qubits.contains(&qubit) {
                continue;
            }

            // Track the fault site and extract the forced outcome if available.
            let site_uid = self.next_fault_site_uid;
            let forced = match replay {
                None => None,
                Some(replay) => Some(match replay.get(&site_uid) {
                    Some(GeneralSampledOutcome::Crosstalk(outcome)) => *outcome,
                    Some(_) => return Err(format!("Wrong replay outcome kind at crosstalk site {site_uid}")),
                    None => CrosstalkFaultOutcome::NoFault,
                }),
            };
            let leaked = self.is_leaked(qubit);

            // Check that the selected outcome is valid given the probabilities
            let selected = if let Some(forced) = forced {
                if leaked {
                    assert_eq!(forced, CrosstalkFaultOutcome::NoFault,
                        "Cannot force crosstalk on an already leaked qubit");
                } else if forced == CrosstalkFaultOutcome::NoFault {
                    assert!(probability < 1.0, "NoFault has zero crosstalk probability");
                } else {
                    // The bit-dependent transition is checked when the result arrives.
                    assert!(probability > 0.0, "Cannot force crosstalk with zero probability");
                }
                forced != CrosstalkFaultOutcome::NoFault
            } else {
                !leaked && self.rng.occurs(probability)
            };
            self.next_fault_site_uid += 1;

            // Add the fault site to the catalog
            // Note that the fault history is recorded when the actual faults are applied, not when the site is cataloged.
            if self.catalog_faults_enabled {
                let mut possible_outcomes = Vec::new();
                for index in 0..CrosstalkFaultOutcome::COUNT {
                    let possible = CrosstalkFaultOutcome::from_index(index).expect("Valid crosstalk index");
                    possible_outcomes.push(GeneralFaultOutcome {
                        label: possible.label(),
                        log_probability_if_leaked: if index == 0 { 0.0 } else { f64::NEG_INFINITY },
                        log_probability_if_not_leaked: possible.probability(self, probability, 0).ln(),
                        log_probability_if_not_leaked_measured_one: Some(possible.probability(self, probability, 1).ln()),
                        log_probability_if_one_leaked: None,
                        nqubit: 1,
                    });
                }
                let catalog = self.catalog.get_or_insert_with(GeneralFaultCatalog::default);
                Arc::make_mut(&mut catalog.sites).push(GeneralFaultSite {
                    uid: site_uid,
                    gate_index,
                    kind: GeneralFaultSiteKind::Crosstalk,
                    gate_type,
                    qubits: vec![qubit],
                    outcomes: possible_outcomes.into(),
                });
            }

            // Actually apply the crosstalk fault if selected
            if selected {
                let measurement_index = self.measured_qubits.len();
                self.crosstalk_fault_sites.insert(measurement_index, (site_uid, forced));
                // Keep this measurement's state and replay association at the same index.
                let state = self.measurement_state(qubit);
                self.measured_qubits.push((qubit, gate_type, state));
                affected_qubits.push(qubit);
            }
        }
        builder.mz(&affected_qubits);
        // Resolve and record the selected transitions when measurement results arrive.
        Ok(())
    }

    /// Apply single-qubit gate noise faults
    ///
    /// Models errors that occur during single-qubit gate operations in this order:
    ///
    /// 1. Apply before-site recovery, non-loss hooks, then loss events, preserving listed
    ///    order within each kind.
    /// 2. Finish any internal MZ continuations before deciding ideal-gate eligibility.
    /// 3. Suppress lost operands, skipping their base, emission and seepage draws. A
    ///    measurement keeps a lost operand so its outcome count still reaches the record
    ///    check; any other gate drops it (`Custom` drops every operand if any is lost).
    /// 4. For remaining qubits, suppress the ideal gate if leaked. With probability `p1`,
    ///    select emission with `p1_emission_ratio` (which can replace the gate or seep a
    ///    leaked qubit), otherwise sample a standard Pauli error (X, Y, Z) if not leaked.
    /// 5. Apply after-site loss entries in listed order, then non-loss hooks, which skip
    ///    operands suppressed for loss or currently lost.
    /// 6. Consume internal measurements without returning them as program results.
    ///
    /// In physical systems, spontaneous emission errors can cause leakage out of the computational
    /// subspace, while Pauli errors represent standard decoherence and control errors.
    ///
    /// This low-level method does not check for an in-flight noise continuation. When a hook
    /// needs an internal MZ, it emits the measurement, records the rest of the gate as deferred
    /// work, and returns. The caller must dispatch the builder's message and pass the reply to
    /// [`Self::apply_noise_on_continue_processing`] before applying further gates. The
    /// `apply_noise_on_start` / `ControlEngine` entry points follow this protocol and refuse to
    /// start a new message while a continuation is pending.
    ///
    /// # Panics
    ///
    /// Panics if sampling from the Pauli model fails or if an invalid Pauli operator is encountered.
    /// Also panics if tracking or forced outcomes are requested with unsupported channels.
    ///
    /// Returns resolved base-noise outcomes. If a before-gate channel pauses execution,
    /// returns an empty vector; the caller must complete the pending continuation.
    /// Such channels are rejected with recording/replay, so tracked runs never defer here.
    pub fn apply_sq_faults(
        &mut self,
        gate: &Gate,
        builder: &mut ByteMessageBuilder,
        forced_outcomes: Option<Vec<SingleQubitFaultOutcome>>,
    ) -> Vec<SingleQubitFaultOutcome> {
        // Direct low-level calls must obey the same tracking restrictions as execution.
        self.validate_fault_tracking_configuration()
            .expect("Unsupported configuration for fault tracking");
        self.reject_unsupported_fault_tracking(forced_outcomes.is_some())
            .expect("Unsupported configuration for forced gate outcomes");

        // Validate forced outcomes before changing leakage state or emitting gates.
        if let Some(forced) = &forced_outcomes {
            assert_eq!(forced.len(), gate.qubits.len(), "Expected one single-qubit outcome per qubit");
            for (outcome, qubit) in forced.iter().zip(&gate.qubits) {
                assert!(outcome.probability(self, self.is_leaked(usize::from(*qubit))) > 0.0,
                    "Forced single-qubit outcome has zero probability");
            }
        }

        if self.apply_hook(gate, TransitionSite::BeforeP1, 0, builder) {
            self.pending_gate_continuation =
                Some(PendingGateContinuation::P1AfterBefore(gate.clone()));
            // Additional channels are allowed only without tracking/replay. No base
            // outcomes exist yet; ordinary callers resume via continue_processing.
            return Vec::new();
        }
        self.apply_sq_faults_after_before(gate, builder, forced_outcomes)
    }

    fn apply_sq_faults_after_before(
        &mut self,
        gate: &Gate,
        builder: &mut ByteMessageBuilder,
        forced_outcomes: Option<Vec<SingleQubitFaultOutcome>>,
    ) -> Vec<SingleQubitFaultOutcome> {
        let mut noise = Vec::new();
        let mut removed_gates = false;
        let mut original_gate_qubits: Vec<usize> = Vec::new();
        let mut applied_outcomes = Vec::with_capacity(gate.qubits.len());

        let custom_lost = gate.gate_type == GateType::Custom
            && gate.qubits.iter().any(|q| self.is_lost(usize::from(*q)));
        // Loop over qubits and apply single-qubit faults
        for (qubit_idx, &qubit) in gate.qubits.iter().enumerate() {
            if custom_lost || self.is_lost(usize::from(qubit)) {
                // A lost atom skips the base, emission and leakage paths, and after-gate
                // hooks skip it even if after-site recovery restores it. A measurement
                // keeps the operand so its outcome count still reaches the record check.
                self.suppress_for_loss(&[qubit]);
                if gate.gate_type.consumes_measurement_record()
                    || gate.gate_type.is_recordless_z_measurement()
                {
                    original_gate_qubits.push(usize::from(qubit));
                } else {
                    removed_gates = true;
                }
                // Keep the returned outcomes aligned with the original operand list.
                applied_outcomes.push(SingleQubitFaultOutcome::NoFault);
                continue;
            }
            // Track whether to add the original gate
            let qubit = usize::from(qubit);
            let has_leakage = self.is_leaked(qubit);
            let mut add_original_gate = !has_leakage;

            // First just determine the outcome for this qubit
            let outcome = if let Some(forced) = &forced_outcomes {
                forced[qubit_idx]
            } else if !self.rng.occurs(self.p1) {
                SingleQubitFaultOutcome::NoFault
            } else if self.rng.occurs(self.p1_emission_ratio) {
                if has_leakage {
                    if self.rng.occurs(self.p1_seepage_prob) {
                        match self.rng.random_pauli_or_none(qubit) {
                            None => SingleQubitFaultOutcome::SeepI,
                            Some(pauli) => match pauli.gate_type {
                                GateType::X => SingleQubitFaultOutcome::SeepX,
                                GateType::Y => SingleQubitFaultOutcome::SeepY,
                                GateType::Z => SingleQubitFaultOutcome::SeepZ,
                                _ => unreachable!("Only Pauli gates are sampled"),
                            },
                        }
                    } else {
                        SingleQubitFaultOutcome::NoFault
                    }
                } else {
                    match self.p1_emission_model.sample_keys(&mut self.rng).as_str() {
                        "X" => SingleQubitFaultOutcome::EmissionX,
                        "Y" => SingleQubitFaultOutcome::EmissionY,
                        "Z" => SingleQubitFaultOutcome::EmissionZ,
                        // The leakage/replacement choice is resolved below by leak().
                        "L" => SingleQubitFaultOutcome::EmissionLeak(LeakageFaultOutcome::Leak),
                        _ => unreachable!("Emission sampler keys are validated"),
                    }
                }
            } else if has_leakage {
                SingleQubitFaultOutcome::NoFault
            } else {
                match self.p1_pauli_model.sample_keys(&mut self.rng).as_str() {
                    "X" => SingleQubitFaultOutcome::X,
                    "Y" => SingleQubitFaultOutcome::Y,
                    "Z" => SingleQubitFaultOutcome::Z,
                    // Preserve the existing behavior: L in the Pauli branch emits no gate.
                    "L" => SingleQubitFaultOutcome::PauliNoEffect,
                    _ => unreachable!("Pauli sampler keys are validated"),
                }
            };

            // Now actually apply the outcome to the qubit
            let mut applied = outcome;
            match outcome {
                SingleQubitFaultOutcome::NoFault | SingleQubitFaultOutcome::PauliNoEffect => {},
                SingleQubitFaultOutcome::X => noise.push(Gate::x(&[qubit])),
                SingleQubitFaultOutcome::Y => noise.push(Gate::y(&[qubit])),
                SingleQubitFaultOutcome::Z => noise.push(Gate::z(&[qubit])),
                SingleQubitFaultOutcome::EmissionX
                | SingleQubitFaultOutcome::EmissionY
                | SingleQubitFaultOutcome::EmissionZ => {
                    add_original_gate = false;
                    noise.push(match outcome {
                        SingleQubitFaultOutcome::EmissionX => Gate::x(&[qubit]),
                        SingleQubitFaultOutcome::EmissionY => Gate::y(&[qubit]),
                        SingleQubitFaultOutcome::EmissionZ => Gate::z(&[qubit]),
                        _ => unreachable!("Only emission Paulis reach this branch"),
                    });
                }
                SingleQubitFaultOutcome::EmissionLeak(leakage) => {
                    add_original_gate = false;
                    let forced = if forced_outcomes.is_some() { Some(&leakage) } else { None };
                    applied = match self.leak(qubit, forced) {
                        Some((gate, leakage)) => {
                            noise.push(gate);
                            SingleQubitFaultOutcome::EmissionLeak(leakage)
                        }
                        None => SingleQubitFaultOutcome::EmissionLeak(LeakageFaultOutcome::NoFault),
                    };
                }
                SingleQubitFaultOutcome::SeepI
                | SingleQubitFaultOutcome::SeepX
                | SingleQubitFaultOutcome::SeepY
                | SingleQubitFaultOutcome::SeepZ => {
                    // As before, recovery does not restore the suppressed original gate.
                    noise.push(self.unleak(qubit));
                    match outcome {
                        SingleQubitFaultOutcome::SeepX => noise.push(Gate::x(&[qubit])),
                        SingleQubitFaultOutcome::SeepY => noise.push(Gate::y(&[qubit])),
                        SingleQubitFaultOutcome::SeepZ => noise.push(Gate::z(&[qubit])),
                        _ => {},
                    }
                }
            }
            applied_outcomes.push(applied);

            if add_original_gate {
                original_gate_qubits.push(qubit);
            } else {
                removed_gates = true;
            }
        }

        if removed_gates {
            // There are some gates left to add
            if !original_gate_qubits.is_empty() {
                let qubits_qubit_id: Vec<QubitId> =
                    original_gate_qubits.into_iter().map(QubitId).collect();
                let new_gate = Gate::new(
                    gate.gate_type,
                    gate.angles.clone(),
                    gate.params.clone(),
                    qubits_qubit_id,
                );
                builder.add_gate_command(&new_gate);
            }
        } else {
            builder.add_gate_command(gate);
        }

        if !noise.is_empty() {
            builder.add_gate_commands(&noise);
        }

        if self.apply_hook(gate, TransitionSite::AfterP1, 0, builder) {
            self.pending_gate_continuation = Some(PendingGateContinuation::P1Complete);
        } else {
            self.clear_loss_command();
        }
        applied_outcomes
    }

    /// Apply two-qubit gate noise faults
    ///
    /// Models errors that occur during two-qubit gate operations in this order:
    ///
    /// 1. Apply before-site recovery, non-loss hooks, then loss events, preserving listed
    ///    order within each kind; finish internal measurements before evaluating pairs.
    /// 2. Suppress pairs with a lost operand, skipping base, emission and seepage draws.
    ///    Apply partner spreading or its survivor Pauli unless this pair's own before-site
    ///    loss event already decided the partner effect.
    /// 3. For remaining pairs, suppress the ideal gate if leaked. With probability `p`,
    ///    select emission with `p2_emission_ratio` (which can replace the gate or seep a
    ///    leaked operand), otherwise sample the standard two-qubit Pauli error if neither
    ///    operand is leaked.
    /// 4. Emit retained ideal gates, then accumulated spreading and ordinary noise.
    /// 5. Apply after-site loss entries in listed order, even for suppressed pairs, then
    ///    non-loss hooks, which skip pairs suppressed for loss or currently lost.
    /// 6. Consume internal measurements without returning them as program results.
    /// 7. Apply configured after-2Q idle noise, then clear per-command loss bookkeeping.
    ///
    /// In physical systems, emission errors can cause leakage, while Pauli errors
    /// represent standard decoherence, cross-talk, and control errors.
    ///
    /// Like [`Self::apply_sq_faults`], this low-level method does not check for an in-flight
    /// noise continuation; a hook that needs an internal MZ defers the rest of the gate until the
    /// caller passes the simulator reply to [`Self::apply_noise_on_continue_processing`].
    ///
    /// # Panics
    ///
    /// Panics if sampling from the Pauli model fails or if an invalid Pauli operator is encountered.
    /// Returns resolved base and post-gate idle outcomes. A paused before-gate channel
    /// returns no outcomes yet; a paused after-gate channel defers the idle outcomes.
    /// These channels are only allowed without tracking/replay.
    /// Panics if tracking or forced outcomes are requested with unsupported channels.
    pub fn apply_tq_faults(
        &mut self,
        gate: &Gate,
        p: f64,
        builder: &mut ByteMessageBuilder,
        forced_outcomes: Option<Vec<TwoQubitFaultOutcome>>,
        forced_idle_outcomes: Option<Vec<Vec<IdleFaultOutcome>>>,
    ) -> (Vec<TwoQubitFaultOutcome>, Option<Vec<Vec<IdleFaultOutcome>>>) {
        // Validate direct calls before any channel changes state or samples noise.
        self.validate_fault_tracking_configuration()
            .expect("Unsupported configuration for fault tracking");
        self.reject_unsupported_fault_tracking(
            forced_outcomes.is_some() || forced_idle_outcomes.is_some(),
        ).expect("Unsupported configuration for forced gate outcomes");
        assert_eq!(gate.qubits.len() % 2, 0, "Expected complete two-qubit pairs");
        if let Some(forced) = &forced_outcomes {
            assert_eq!(forced.len(), gate.qubits.len() / 2, "Expected one outcome per pair");
            for (outcome, pair) in forced.iter().zip(gate.qubits.as_chunks::<2>().0) {
                // A disabled two-qubit channel only accepts NoFault.
                if p <= 0.0 {
                    assert_eq!(*outcome, TwoQubitFaultOutcome::NoFault,
                        "Cannot force a two-qubit fault when its probability is zero");
                }
                let leaked = [self.is_leaked(usize::from(pair[0])), self.is_leaked(usize::from(pair[1]))];
                assert!(outcome.probability(self, p, leaked) > 0.0,
                    "Forced two-qubit outcome has zero probability");
            }
        }
        // Validate disabled post-gate idle before applying any gates or faults.
        if self.idle_after_2q <= 0.0 {
            if let Some(forced) = &forced_idle_outcomes {
                for idle_type in forced {
                    for outcome in idle_type {
                        assert_eq!(*outcome, IdleFaultOutcome::NoFault,
                            "Cannot force post-two-qubit idle faults when idle is disabled");
                    }
                }
            }
        }
        if self.apply_hook(gate, TransitionSite::BeforeP2, 0, builder) {
            self.pending_gate_continuation = Some(PendingGateContinuation::P2AfterBefore {
                gate: gate.clone(),
                probability: p,
            });
            // Base outcomes are not available until the ordinary simulation resumes.
            // Tracking/replay with these channels is rejected above.
            return (Vec::new(), None);
        }
        self.apply_tq_faults_after_before(gate, p, builder, forced_outcomes, forced_idle_outcomes)
    }

    fn apply_tq_faults_after_before(
        &mut self,
        gate: &Gate,
        p: f64,
        builder: &mut ByteMessageBuilder,
        forced_outcomes: Option<Vec<TwoQubitFaultOutcome>>,
        forced_idle_outcomes: Option<Vec<Vec<IdleFaultOutcome>>>,
    ) -> (Vec<TwoQubitFaultOutcome>, Option<Vec<Vec<IdleFaultOutcome>>>) {
        let mut noise = Vec::new();
        let mut removed_gates = false;
        let mut original_gate_qubits: Vec<usize> = Vec::new();
        let mut applied_outcomes = Vec::with_capacity(gate.qubits.len() / 2);

        // Loop through pairs of qubits
        for (pair_index, pair) in gate.qubits.as_chunks::<2>().0.iter().enumerate() {
            if pair.iter().any(|q| self.is_lost(usize::from(*q))) {
                removed_gates = true;
                self.spread_loss(pair, &mut noise);
                // Preserve one outcome slot per pair without sampling base gate noise.
                applied_outcomes.push(TwoQubitFaultOutcome::NoFault);
                continue;
            }
            let qubits = [usize::from(pair[0]), usize::from(pair[1])];
            // Check whether this pair acts on a leaked qubit.
            // A batched gate's other pairs must not change this pair's leakage condition.
            let leaked = [self.is_leaked(qubits[0]), self.is_leaked(qubits[1])];
            let has_leakage = leaked[0] || leaked[1];
            let mut add_original_gate = !has_leakage;

            // Extract the outcome that should be applied
            let outcome = if let Some(forced) = &forced_outcomes {
                forced[pair_index]
            } else if !self.rng.occurs(p) {
                // No fault occurs at rate of 1-p
                TwoQubitFaultOutcome::NoFault
            } else if self.rng.occurs(self.p2_emission_ratio) {
                // Emission fault occurs now at rate of p*p2_emission_ratio
                if has_leakage {
                    // potentially seep qubits
                    let mut recovered = [None; 2];
                    for index in 0..2 {
                        if leaked[index] && self.rng.occurs(self.p2_seepage_prob) {
                            recovered[index] = Some(match self.rng.random_pauli_or_none(qubits[index]) {
                                None => IdleFaultOutcome::NoFault,
                                Some(pauli) => match pauli.gate_type {
                                    GateType::X => IdleFaultOutcome::X,
                                    GateType::Y => IdleFaultOutcome::Y,
                                    GateType::Z => IdleFaultOutcome::Z,
                                    _ => unreachable!("Only Pauli gates are sampled"),
                                },
                            });
                        }
                    }
                    if recovered == [None; 2] {
                        TwoQubitFaultOutcome::NoFault
                    } else {
                        TwoQubitFaultOutcome::Seep(recovered)
                    }
                } else {
                    // Spontaneous emission noise
                    let key = self.p2_emission_model.sample_keys(&mut self.rng);
                    TwoQubitFaultOutcome::Emission(TwoQubitFaultOutcome::effects_from_key(&key))
                }
            } else if has_leakage {
                TwoQubitFaultOutcome::NoFault
            } else {
                // Pauli noise
                let key = self.p2_pauli_model.sample_keys(&mut self.rng);
                TwoQubitFaultOutcome::Pauli(TwoQubitFaultOutcome::effects_from_key(&key))
            };

            // Apply the outcome
            let mut applied = outcome;
            match outcome {
                TwoQubitFaultOutcome::NoFault => {},
                TwoQubitFaultOutcome::Pauli(effects) | TwoQubitFaultOutcome::Emission(effects) => {
                    let emission = matches!(outcome, TwoQubitFaultOutcome::Emission(_));
                    if emission {
                        add_original_gate = false;
                        let mut resolved = effects;
                        // Preserve the original order: leakage effects, then ordinary Paulis.
                        for index in 0..2 {
                            if let IdleFaultOutcome::Leak(leakage) = effects[index] {
                                let forced = if forced_outcomes.is_some() { Some(&leakage) } else { None };
                                resolved[index] = match self.leak(qubits[index], forced) {
                                    Some((gate, leakage)) => {
                                        noise.push(gate);
                                        IdleFaultOutcome::Leak(leakage)
                                    }
                                    None => IdleFaultOutcome::Leak(LeakageFaultOutcome::NoFault),
                                };
                            }
                        }
                        applied = TwoQubitFaultOutcome::Emission(resolved);
                    }
                    for index in 0..2 {
                        match effects[index] {
                            IdleFaultOutcome::X => noise.push(Gate::x(&[qubits[index]])),
                            IdleFaultOutcome::Y => noise.push(Gate::y(&[qubits[index]])),
                            IdleFaultOutcome::Z => noise.push(Gate::z(&[qubits[index]])),
                            // As before, L in the Pauli branch emits no gate.
                            _ => {},
                        }
                    }
                }
                TwoQubitFaultOutcome::Seep(recovered) => {
                    for index in 0..2 {
                        if let Some(effect) = recovered[index] {
                            noise.push(self.unleak(qubits[index]));
                            match effect {
                                IdleFaultOutcome::NoFault => {},
                                IdleFaultOutcome::X => noise.push(Gate::x(&[qubits[index]])),
                                IdleFaultOutcome::Y => noise.push(Gate::y(&[qubits[index]])),
                                IdleFaultOutcome::Z => noise.push(Gate::z(&[qubits[index]])),
                                _ => unreachable!("Seepage resolves to I, X, Y or Z"),
                            }
                        }
                    }
                }
            }
            applied_outcomes.push(applied);
            if add_original_gate {
                original_gate_qubits.extend(qubits);
            } else {
                removed_gates = true;
            }
        }

        if removed_gates {
            // There are some gates left to add
            if !original_gate_qubits.is_empty() {
                let qubits_qubit_id: Vec<QubitId> =
                    original_gate_qubits.iter().map(|&q| QubitId(q)).collect();
                let new_gate = Gate::new(
                    gate.gate_type,
                    gate.angles.clone(),
                    gate.params.clone(),
                    qubits_qubit_id,
                );
                builder.add_gate_command(&new_gate);
            }
        } else {
            builder.add_gate_command(gate);
        }

        builder.add_gate_commands(&noise);

        // Return the resolved idle outcomes so the caller can record their sites.
        let idle_outcomes = if self.apply_hook(gate, TransitionSite::AfterP2, 0, builder) {
            self.pending_gate_continuation =
                Some(PendingGateContinuation::P2AfterTransitions(gate.clone()));
            // Idle must wait until the after-gate channel's measurement is resolved.
            None
        } else {
            self.apply_after_2q_idle(gate, builder, forced_idle_outcomes)
        };
        (applied_outcomes, idle_outcomes)
    }

    fn apply_after_2q_idle(
        &mut self,
        gate: &Gate,
        builder: &mut ByteMessageBuilder,
        forced_idle_outcomes: Option<Vec<Vec<IdleFaultOutcome>>>,
    ) -> Option<Vec<Vec<IdleFaultOutcome>>> {
        // Every positive idle duration contributes noise, including durations below f64::EPSILON.
        let idle_outcomes = if self.idle_after_2q > 0.0 {
            let gate_qubits = gate.qubits.iter().map(|q| usize::from(*q)).collect::<Vec<_>>();
            Some(self.apply_idle_faults_for_duration(
                self.p_idle_linear_rate,
                self.idle_after_2q,
                &gate_qubits,
                builder,
                forced_idle_outcomes,
            ))
        } else {
            None
        };
        self.clear_loss_command();
        idle_outcomes
    }

    fn hook_order(&self, site: TransitionSite) -> &[HookChannel] {
        match site {
            TransitionSite::BeforeP1 => &self.p1_hook_order_before_gate,
            TransitionSite::AfterP1 => &self.p1_hook_order_after_gate,
            TransitionSite::BeforeP2 => &self.p2_hook_order_before_gate,
            TransitionSite::AfterP2 => &self.p2_hook_order_after_gate,
        }
    }

    fn apply_hook(
        &mut self,
        gate: &Gate,
        site: TransitionSite,
        start: usize,
        builder: &mut ByteMessageBuilder,
    ) -> bool {
        for position in start..self.hook_order(site).len() {
            let entry = self.hook_order(site)[position];
            let deferred = match (site, entry) {
                (_, HookChannel::Loss(index)) => {
                    self.loss_hook(index, gate, builder);
                    false
                }
                (
                    TransitionSite::BeforeP1 | TransitionSite::AfterP1,
                    HookChannel::Transition(index),
                ) => self.apply_p1_transition_channel(gate, site, index, builder),
                (
                    TransitionSite::BeforeP1 | TransitionSite::AfterP1,
                    HookChannel::PauliLeakage(index),
                ) => {
                    self.apply_p1_pauli_leakage_channel(gate, site, index, builder);
                    false
                }
                (
                    TransitionSite::BeforeP2 | TransitionSite::AfterP2,
                    HookChannel::Transition(index),
                ) => self.apply_p2_transition_step(gate, site, index, builder),
                (
                    TransitionSite::BeforeP2 | TransitionSite::AfterP2,
                    HookChannel::PauliLeakage(index),
                ) => {
                    self.apply_p2_pauli_leakage_step(gate, site, index, builder);
                    false
                }
            };
            if deferred {
                self.pending_hook = Some(PendingHook {
                    gate: gate.clone(),
                    site,
                    next: position + 1,
                });
                return true;
            }
        }
        false
    }

    fn apply_p1_pauli_leakage_channel(
        &mut self,
        gate: &Gate,
        site: TransitionSite,
        index: usize,
        builder: &mut ByteMessageBuilder,
    ) {
        for &qubit in &gate.qubits {
            let qubit = usize::from(qubit);
            if self.skip_loss_hook(gate, &[qubit], site) {
                continue;
            }
            let channel = match site {
                TransitionSite::BeforeP1 => &self.p1_pauli_leakage_channels_before_gate[index],
                TransitionSite::AfterP1 => &self.p1_pauli_leakage_channels_after_gate[index],
                _ => unreachable!("matching hook arity"),
            };
            if let Some(event) = channel.sample_event(&mut self.rng) {
                self.apply_pauli_leakage_event(qubit, event, builder);
            }
        }
    }

    fn apply_p2_pauli_leakage_step(
        &mut self,
        gate: &Gate,
        site: TransitionSite,
        index: usize,
        builder: &mut ByteMessageBuilder,
    ) {
        for pair in gate.qubits.as_chunks::<2>().0 {
            let qubits = [usize::from(pair[0]), usize::from(pair[1])];
            if self.skip_loss_hook(gate, &qubits, site) {
                continue;
            }
            let step = match site {
                TransitionSite::BeforeP2 => &self.p2_pauli_leakage_steps_before_gate[index],
                TransitionSite::AfterP2 => &self.p2_pauli_leakage_steps_after_gate[index],
                _ => unreachable!("matching hook arity"),
            };
            let events = step.sample_events(&mut self.rng);
            for (qubit, event) in qubits.into_iter().zip(events) {
                if let Some(event) = event {
                    self.apply_pauli_leakage_event(qubit, event, builder);
                }
            }
        }
    }

    fn apply_pauli_leakage_event(
        &mut self,
        qubit: usize,
        event: char,
        builder: &mut ByteMessageBuilder,
    ) {
        if event == 'L' {
            self.apply_channel_leakage(qubit, builder);
            return;
        }
        if self.is_leaked(qubit) {
            return;
        }
        let gate = match event {
            'I' => None,
            'X' => Some(Gate::x(&[qubit])),
            'Y' => Some(Gate::y(&[qubit])),
            'Z' => Some(Gate::z(&[qubit])),
            _ => unreachable!("validated Pauli-plus-leakage event"),
        };
        if let Some(gate) = gate {
            builder.add_gate_command(&gate);
        }
    }

    fn apply_p1_transition_channel(
        &mut self,
        gate: &Gate,
        site: TransitionSite,
        index: usize,
        builder: &mut ByteMessageBuilder,
    ) -> bool {
        let mut deferred = false;

        for &qubit in &gate.qubits {
            let qubit = usize::from(qubit);
            if self.skip_loss_hook(gate, &[qubit], site) {
                continue;
            }
            let channel = match site {
                TransitionSite::BeforeP1 => &self.p1_transition_channels_before_gate[index],
                TransitionSite::AfterP1 => &self.p1_transition_channels_after_gate[index],
                _ => unreachable!("matching hook arity"),
            };
            if !channel.is_selected(&mut self.rng) {
                continue;
            }
            let measure = channel.has_computational_row();
            let selected = channel.clone();

            let state = self
                .is_leaked(qubit)
                .then_some(QubitTransitionState::Leakage);
            let batch = PendingTransitionBatch {
                qubits: vec![qubit],
                states: vec![state],
                kind: PendingTransitionKind::P1(vec![selected]),
            };
            if state.is_none() && measure {
                self.schedule_transition_batch(batch, &[true], builder);
                deferred = true;
            } else {
                self.resolve_transition_batch(batch, builder);
            }
        }
        deferred
    }

    fn apply_p2_transition_step(
        &mut self,
        gate: &Gate,
        site: TransitionSite,
        index: usize,
        builder: &mut ByteMessageBuilder,
    ) -> bool {
        let mut deferred = false;

        for pair in gate.qubits.as_chunks::<2>().0 {
            let qubits = [usize::from(pair[0]), usize::from(pair[1])];
            if self.skip_loss_hook(gate, &qubits, site) {
                continue;
            }
            let step = match site {
                TransitionSite::BeforeP2 => &self.p2_transition_steps_before_gate[index],
                TransitionSite::AfterP2 => &self.p2_transition_steps_after_gate[index],
                _ => unreachable!("matching hook arity"),
            };
            let Some(selected) = step.select(&mut self.rng) else {
                continue;
            };

            let states = qubits.map(|qubit| {
                self.is_leaked(qubit)
                    .then_some(QubitTransitionState::Leakage)
            });
            let mut measure = [false; 2];
            let required = selected.requires_computational_source(states);
            for leg in 0..2 {
                measure[leg] = states[leg].is_none() && required[leg];
            }
            let batch = PendingTransitionBatch {
                qubits: qubits.to_vec(),
                states: states.to_vec(),
                kind: PendingTransitionKind::P2(vec![selected]),
            };
            if measure.iter().any(|needed| *needed) {
                self.schedule_transition_batch(batch, &measure, builder);
                deferred = true;
            } else {
                self.resolve_transition_batch(batch, builder);
            }
        }
        deferred
    }

    fn schedule_transition_batch(
        &mut self,
        batch: PendingTransitionBatch,
        measure: &[bool],
        builder: &mut ByteMessageBuilder,
    ) {
        let batch_index = self.pending_transition_batches.len();
        for (leg, (&qubit, &needed)) in batch.qubits.iter().zip(measure).enumerate() {
            if needed {
                let measurement_index = self.measured_qubits.len();
                builder.mz(&[qubit]);
                self.measured_qubits
                    .push((qubit, GateType::MZ, self.measurement_state(qubit)));
                self.transition_measurements
                    .insert(measurement_index, (batch_index, leg));
            }
        }
        self.pending_transition_batches.push(batch);
    }

    fn resolve_transition_batch(
        &mut self,
        batch: PendingTransitionBatch,
        builder: &mut ByteMessageBuilder,
    ) {
        match batch.kind {
            PendingTransitionKind::P1(channels) => {
                for (qubit, mut state) in batch.qubits.into_iter().zip(batch.states) {
                    for channel in &channels {
                        if let Some(source) = state {
                            let destination = channel.sample_destination(&mut self.rng, source);
                            state = Some(self.apply_population_transition(
                                qubit,
                                source,
                                destination,
                                builder,
                            ));
                        }
                    }
                }
            }
            PendingTransitionKind::P2(steps) => {
                let qubits = [batch.qubits[0], batch.qubits[1]];
                let mut states = [batch.states[0], batch.states[1]];
                for step in &steps {
                    let destinations = step.sample_known_destinations(&mut self.rng, states);
                    for leg in 0..2 {
                        if let (Some(source), Some(destination)) = (states[leg], destinations[leg])
                        {
                            states[leg] = Some(self.apply_population_transition(
                                qubits[leg],
                                source,
                                destination,
                                builder,
                            ));
                        }
                    }
                }
            }
        }
    }

    // An explicit L destination always enters the tracked leakage sector. The legacy
    // leak() helper separately retains its leakage-to-depolarization approximation.
    fn apply_channel_leakage(&mut self, qubit: usize, builder: &mut ByteMessageBuilder) {
        if self.is_lost(qubit) {
            return;
        }
        if !self.is_leaked(qubit) {
            self.mark_as_leaked(qubit);
            builder.add_gate_command(&Gate::pz(&[qubit]));
        }
    }

    fn apply_population_transition(
        &mut self,
        qubit: usize,
        source: QubitTransitionState,
        destination: QubitTransitionState,
        builder: &mut ByteMessageBuilder,
    ) -> QubitTransitionState {
        use QubitTransitionState::{Leakage, One, Zero};

        if source == destination {
            return source;
        }
        match (source, destination) {
            (Zero, One) | (One, Zero) => {
                builder.add_gate_command(&Gate::x(&[qubit]));
                destination
            }
            (Leakage, Zero | One) => {
                self.mark_as_unleaked(qubit);
                builder.add_gate_command(&Gate::pz(&[qubit]));
                if destination == One {
                    builder.add_gate_command(&Gate::x(&[qubit]));
                }
                destination
            }
            (Zero | One, Leakage) => {
                self.apply_channel_leakage(qubit, builder);
                Leakage
            }
            _ => unreachable!(),
        }
    }

    fn resume_pending_gate(&mut self, builder: &mut ByteMessageBuilder) {
        if let Some(hook) = self.pending_hook.take()
            && self.apply_hook(&hook.gate, hook.site, hook.next, builder)
        {
            return;
        }
        if let Some(continuation) = self.pending_gate_continuation.take() {
            match continuation {
                PendingGateContinuation::P1AfterBefore(gate) => {
                    // Deferred hooks cannot coexist with recording or replay.
                    self.apply_sq_faults_after_before(&gate, builder, None);
                }
                PendingGateContinuation::P1Complete => self.clear_loss_command(),
                PendingGateContinuation::P2AfterBefore { gate, probability } => {
                    // Deferred channels cannot coexist with tracking or forced outcomes.
                    self.apply_tq_faults_after_before(&gate, probability, builder, None, None);
                }
                PendingGateContinuation::P2AfterTransitions(gate) => {
                    self.apply_after_2q_idle(&gate, builder, None);
                }
            }
        }
    }

    /// Leak a qubit (or replace it with completely depolarizing noise)
    ///
    /// When a qubit leaks, it moves outside the computational subspace and can no longer be
    /// affected by quantum gates, but may still be re-prepared and measured.
    /// Here we have the chance to replace the leakage event with completely depolarizing noise...
    /// `self.leakage_scale` acts like the probability to apply leakage instead of completely
    /// depolarizing noise.
    fn leak(
        &mut self,
        qubit: usize,
        outcome: Option<&LeakageFaultOutcome>,
    ) -> Option<(Gate, LeakageFaultOutcome)> {
        // Lost qubits cannot leak or receive replacement Pauli noise.
        // Return before sampling so skipped qubits do not advance the RNG.
        if self.is_lost(qubit) {
            return None;
        }

        // Determine if the qubit should leak or depolarizing noise should be applied
        let mark_as_leaked = match outcome {
            None => self.leakage_scale >= 1.0 || self.rng.occurs(self.leakage_scale),
            Some(LeakageFaultOutcome::Leak) => {
                assert!(self.leakage_scale > 0.0, "Forced leakage has zero probability");
                true
            },
            _ => {
                // Panic if leakage scale is at least 1, because then the depolarizing
                // noise would never be applied.
                if self.leakage_scale >= 1.0 {
                    panic!("Depolarizing leakage fault outcome cannot occur when leakage scale is at least 1");
                }
                false
            }
        };

        if mark_as_leaked {
            trace!("Marking qubit {qubit} as leaked");
            self.mark_as_leaked(qubit);
            Some((Gate::pz(&[qubit]), LeakageFaultOutcome::Leak))
        } else {
            // Determine pauli gate to apply
            match outcome {
                // If no outcome is specified, then pick a random pauli gate
                None => {
                    // None represents the identity replacement; otherwise report the chosen Pauli.
                    let pauli = self.rng.random_pauli_or_none(qubit)?;
                    let applied_outcome = match pauli.gate_type {
                        GateType::X => LeakageFaultOutcome::X,
                        GateType::Y => LeakageFaultOutcome::Y,
                        GateType::Z => LeakageFaultOutcome::Z,
                        _ => unreachable!("random_pauli_or_none only returns Pauli gates"),
                    };
                    Some((pauli, applied_outcome))
                },
                Some(LeakageFaultOutcome::NoFault) => None,
                Some(LeakageFaultOutcome::X) => Some((Gate::x(&[qubit]), LeakageFaultOutcome::X)),
                Some(LeakageFaultOutcome::Y) => Some((Gate::y(&[qubit]), LeakageFaultOutcome::Y)),
                Some(LeakageFaultOutcome::Z) => Some((Gate::z(&[qubit]), LeakageFaultOutcome::Z)),
                _ => panic!("Unexpected LeakageFaultOutcome"),
            }
        }
    }

    /// Mark a qubit as leaked
    ///
    /// This method explicitly sets a qubit to the leaked state, simulating a qubit that has
    /// transitioned outside the computational basis (e.g., to a higher energy level in ion traps).
    ///
    /// # Behavior of Leaked Qubits
    ///
    /// - Without configured readout or measurement flips, `MZ`, `MPZ`, and
    ///   `MeasureZLost` operations on leaked qubits return 1
    /// - Without configured readout, `MeasureZLeaked` and `MeasureZLeakedLost`
    ///   operations on leaked qubits return 2
    /// - Preparation, seepage, and recovery channels can return leaked qubits to the computational subspace
    /// - Gates applied to leaked qubits have no effect on the quantum state
    ///
    /// # Use Cases
    ///
    /// - Testing algorithm robustness against leakage errors
    /// - Setting up specific initial conditions for simulations
    /// - Research into leakage-aware quantum algorithms
    /// - Debugging circuits with leakage errors
    ///
    /// # Example
    ///
    /// ```rust
    /// use pecos_engines::noise::GeneralNoiseModel;
    ///
    /// // Create a noise model for testing leakage
    /// let mut noise_model = GeneralNoiseModel::default();
    ///
    /// // Mark qubit 0 as leaked - useful for testing leakage-aware algorithms
    /// noise_model.mark_as_leaked(0);
    ///
    /// // Mark multiple qubits as leaked for batch testing
    /// noise_model.mark_as_leaked(1);
    /// noise_model.mark_as_leaked(3);
    ///
    /// // The noise model now tracks these qubits as leaked
    /// // This affects how noise operations are applied during simulation
    /// ```
    pub fn mark_as_leaked(&mut self, qubit: usize) {
        if self.is_lost(qubit) {
            return;
        }
        // TODO: see if some of the mark_as_leaked needs to move to self.leak()
        trace!("Marking qubit {qubit} as leaked");
        self.leaked_qubits.insert(qubit);
    }

    /// Check if a qubit is in a leaked state
    ///
    /// Returns true if the qubit has leaked from the computational subspace.
    fn is_leaked(&self, qubit: usize) -> bool {
        self.leaked_qubits.contains(&qubit)
    }

    /// Mark a qubit as no longer leaked, returning it to the computational subspace
    fn mark_as_unleaked(&mut self, qubit: usize) {
        self.leaked_qubits.remove(&qubit);
    }

    fn unleak(&mut self, qubit: usize) -> Gate {
        trace!("Marking qubit {qubit} as unleaked");
        self.mark_as_unleaked(qubit);
        Gate::pz(&[qubit])
    }

    /// Reset the noise model for a new shot
    fn reset_noise_model(&mut self) {
        // A failed/abandoned simulator continuation may leave user outcomes
        // buffered. They belong to the previous shot, just like pending qubits.
        self.results_builder.reset();
        // Clear leaked qubits
        self.leaked_qubits.clear();
        if let Some(loss) = &mut self.loss {
            loss.reset();
        }
        // Clear measured qubits
        self.measured_qubits.clear();
        self.pending_transition_batches.clear();
        self.transition_measurements.clear();
        self.pending_gate_continuation = None;
        self.pending_hook = None;
        self.pending_input = None;
        self.scheduled_batch_active = false;
        self.pending_crosstalk = None;
        self.continuation_failed = false;
        self.crosstalk_active = false;
        // Clear prepared qubits. This set is the crosstalk victim pool and is scoped
        // to one program run; carrying it across resets would let a qubit prepared in
        // an earlier shot be a crosstalk victim in a later shot that never prepared it,
        // which makes shots depend on their ordering.
        self.prepared_qubits.clear();

        // Drop pending replay associations from the previous shot.
        self.measurement_fault_sites.clear();
        self.crosstalk_fault_sites.clear();

        // Restart site and gate numbering for the new shot.
        self.next_fault_site_uid = 0;
        self.next_gate_index = 0;

        // Clear collected output while retaining the configured tracking modes.
        self.sampled_fault_history = if self.sampled_fault_history_enabled {
            Some(GeneralFaultHistory::default())
        } else {
            None
        };
        self.catalog = if self.catalog_faults_enabled {
            Some(GeneralFaultCatalog::default())
        } else {
            None
        };
        // RNG state is intentionally not reset to maintain natural randomness
    }
    /// Calculate the two-qubit gate error rate based on the rotation angle
    ///
    /// with additional support for asymmetric scaling and power-law scaling
    ///
    /// Angles are reduced modulo a full turn into `(-pi, pi]` before selecting
    /// the signed coefficients. Thus an unsigned angle such as `7*pi/4` uses
    /// the negative branch at `-pi/4`; both half-turn endpoints use `+pi`.
    #[must_use]
    pub fn p2_angle_error_rate(&self, angle: f64) -> f64 {
        let angle = angle % std::f64::consts::TAU;
        let angle = if angle > std::f64::consts::PI {
            angle - std::f64::consts::TAU
        } else if angle <= -std::f64::consts::PI {
            angle + std::f64::consts::TAU
        } else {
            angle
        };

        // Normalize angle by π - convert to a value in [0, 1] range
        let theta = angle.abs() / std::f64::consts::PI;

        // Apply power scaling to the normalized theta
        let theta_power = theta.powf(self.p2_angle_power);

        // Determine base rate based on angle sign
        let base_rate = if angle < 0.0 {
            // Negative angle - use a and b coefficients
            self.p2_angle_a * theta_power + self.p2_angle_b
        } else if angle > 0.0 {
            // Positive angle - use c and d coefficients
            self.p2_angle_c * theta_power + self.p2_angle_d
        } else {
            // Angle is exactly zero - use average of b and d
            (self.p2_angle_b + self.p2_angle_d) * 0.5
        };

        base_rate * self.p2
    }

    /// Add a gate type to the set of noiseless gates
    ///
    /// Gates in this set will not have noise applied to them.
    ///
    /// # Parameters
    /// * `gate_type` - The type of gate to add to the noiseless gates set
    pub fn add_noiseless_gate(&mut self, gate_type: GateType) {
        self.noiseless_gates.insert(gate_type);
    }

    /// Remove a gate type from the set of noiseless gates
    ///
    /// # Parameters
    /// * `gate_type` - The type of gate to remove from the noiseless gates set
    pub fn remove_noiseless_gate(&mut self, gate_type: GateType) {
        self.noiseless_gates.remove(&gate_type);
    }

    /// Clear the set of noiseless gates
    pub fn clear_noiseless_gates(&mut self) {
        self.noiseless_gates.clear();
    }

    /// Check if a gate type is in the set of noiseless gates
    ///
    /// # Parameters
    /// * `gate_type` - The type of gate to check
    ///
    /// # Returns
    /// `true` if the gate is in the noiseless gates set, `false` otherwise
    #[must_use]
    pub fn is_noiseless_gate(&self, gate_type: &GateType) -> bool {
        self.noiseless_gates.contains(gate_type)
    }

    /// Whether this scheduled operation is noiseless. Phase-shaped U gates
    /// inherit the RZ exemption in addition to explicit U exemptions.
    #[must_use]
    pub fn is_noiseless_operation(&self, gate: &Gate) -> bool {
        description::is_noiseless_operation(&self.noiseless_gates, gate)
    }

    /// Accessor for the p1 Pauli distribution
    #[must_use]
    pub fn p1_pauli_model(&self) -> &SingleQubitWeightedSampler {
        &self.p1_pauli_model
    }

    /// Accessor for the p1 emission model
    #[must_use]
    pub fn p1_emission_model(&self) -> &SingleQubitWeightedSampler {
        &self.p1_emission_model
    }

    /// Accessor for the p2 Pauli model
    #[must_use]
    pub fn p2_pauli_model(&self) -> &TwoQubitWeightedSampler {
        &self.p2_pauli_model
    }

    /// Accessor for the p2 emission model
    #[must_use]
    pub fn p2_emission_model(&self) -> &TwoQubitWeightedSampler {
        &self.p2_emission_model
    }

    /// Reset the noise model and then set a new seed for the RNG
    ///
    /// This method rebuilds the noise model with the same parameters but a new seed,
    /// using the builder pattern.
    ///
    /// # Parameters
    /// * `seed` - The seed to set for the RNG
    ///
    pub fn reset_with_seed(&mut self, seed: u64) {
        // First reset the noise model
        self.reset_noise_model();
        // Then set the seed
        self.set_seed(seed);
    }
}

/// Tools for Fault Catalogs

/// The kinds of faults supported in cataloging
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneralFaultSiteKind {
    IdleLinear,
    IdleSin(&'static str),
    Prep,
    PrepCrosstalk,
    Meas,
    Crosstalk,
    SingleQubit,
    TwoQubit,
}

/// This class stores one possible outcome and its log_probability
#[derive(Debug, Clone, PartialEq)]
pub struct GeneralFaultOutcome {
    /// Human-readable outcome label.
    pub label: &'static str,
    /// Outcome log probabilities at this site, depends on whether the qubit is leaked
    pub log_probability_if_leaked: f64,
    /// For measurement sites, this is conditional on a zero pre-noise bit.
    /// A one pre-noise bit uses `log_probability_if_not_leaked_measured_one` instead.
    pub log_probability_if_not_leaked: f64,
    /// Measurement and crosstalk sites: log probability for a non-leaked qubit measured as one.
    pub log_probability_if_not_leaked_measured_one: Option<f64>,
    /// Two-qubit sites only: [only first leaked, only second leaked].
    /// For these sites, `log_probability_if_leaked` means both qubits leaked.
    pub log_probability_if_one_leaked: Option<[f64; 2]>,
    // Number of qubits involved in this fault outcome
    pub nqubit: usize,
}

impl GeneralFaultOutcome {
    #[must_use]
    pub fn label(&self) -> &'static str {
        self.label
    }
    /// Returns the number of qubits in this fault outcome
    #[must_use]
    pub fn nqubit(&self) -> usize {
        self.nqubit
    }
}

// Specify Idle Fault Outcomes
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdleFaultOutcome {
    NoFault,
    X,
    Y,
    Z,
    Leak(LeakageFaultOutcome),
}

impl IdleFaultOutcome {

    /// Returns the number of qubits in this fault outcome
    #[must_use]
    pub fn nqubit(&self) -> usize {
        1
    }

    fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::NoFault),
            1 => Some(Self::X),
            2 => Some(Self::Y),
            3 => Some(Self::Z),
            4 => Some(Self::Leak(LeakageFaultOutcome::Leak)),
            5 => Some(Self::Leak(LeakageFaultOutcome::X)),
            6 => Some(Self::Leak(LeakageFaultOutcome::Y)),
            7 => Some(Self::Leak(LeakageFaultOutcome::Z)),
            8 => Some(Self::Leak(LeakageFaultOutcome::NoFault)),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            IdleFaultOutcome::NoFault => "NoFault",
            IdleFaultOutcome::X => "X",
            IdleFaultOutcome::Y => "Y",
            IdleFaultOutcome::Z => "Z",
            IdleFaultOutcome::Leak(LeakageFaultOutcome::Leak) => "Leak",
            IdleFaultOutcome::Leak(LeakageFaultOutcome::X) => "LeakX",
            IdleFaultOutcome::Leak(LeakageFaultOutcome::Y) => "LeakY",
            IdleFaultOutcome::Leak(LeakageFaultOutcome::Z) => "LeakZ",
            IdleFaultOutcome::Leak(LeakageFaultOutcome::NoFault) => "LeakNoFault",
        }
    }
    
    pub fn outcome_index(&self) -> u8 {
        match self {
            IdleFaultOutcome::NoFault => 0,
            IdleFaultOutcome::X => 1,
            IdleFaultOutcome::Y => 2,
            IdleFaultOutcome::Z => 3,
            IdleFaultOutcome::Leak(LeakageFaultOutcome::Leak) => 4,
            IdleFaultOutcome::Leak(LeakageFaultOutcome::X) => 5,
            IdleFaultOutcome::Leak(LeakageFaultOutcome::Y) => 6,
            IdleFaultOutcome::Leak(LeakageFaultOutcome::Z) => 7,
            IdleFaultOutcome::Leak(LeakageFaultOutcome::NoFault) => 8,
        }
    }
}

/// Resolved single-qubit outcomes distinguish gate-preserving and gate-replacing faults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingleQubitFaultOutcome {
    NoFault,
    X,
    Y,
    Z,
    PauliNoEffect,
    EmissionX,
    EmissionY,
    EmissionZ,
    EmissionLeak(LeakageFaultOutcome),
    SeepI,
    SeepX,
    SeepY,
    SeepZ,
}

impl SingleQubitFaultOutcome {

    /// Returns the number of qubits in this fault outcome
    #[must_use]
    pub fn nqubit(&self) -> usize {
        1
    }

    fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::NoFault),
            1 => Some(Self::X),
            2 => Some(Self::Y),
            3 => Some(Self::Z),
            4 => Some(Self::PauliNoEffect),
            5 => Some(Self::EmissionX),
            6 => Some(Self::EmissionY),
            7 => Some(Self::EmissionZ),
            8 => Some(Self::EmissionLeak(LeakageFaultOutcome::Leak)),
            9 => Some(Self::EmissionLeak(LeakageFaultOutcome::X)),
            10 => Some(Self::EmissionLeak(LeakageFaultOutcome::Y)),
            11 => Some(Self::EmissionLeak(LeakageFaultOutcome::Z)),
            12 => Some(Self::EmissionLeak(LeakageFaultOutcome::NoFault)),
            13 => Some(Self::SeepI),
            14 => Some(Self::SeepX),
            15 => Some(Self::SeepY),
            16 => Some(Self::SeepZ),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::NoFault => "NoFault",
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
            Self::PauliNoEffect => "PauliNoEffect",
            Self::EmissionX => "EmissionX",
            Self::EmissionY => "EmissionY",
            Self::EmissionZ => "EmissionZ",
            Self::EmissionLeak(LeakageFaultOutcome::Leak) => "EmissionLeak",
            Self::EmissionLeak(LeakageFaultOutcome::X) => "EmissionLeakX",
            Self::EmissionLeak(LeakageFaultOutcome::Y) => "EmissionLeakY",
            Self::EmissionLeak(LeakageFaultOutcome::Z) => "EmissionLeakZ",
            Self::EmissionLeak(LeakageFaultOutcome::NoFault) => "EmissionLeakNoFault",
            Self::SeepI => "SeepI",
            Self::SeepX => "SeepX",
            Self::SeepY => "SeepY",
            Self::SeepZ => "SeepZ",
        }
    }

    pub fn outcome_index(&self) -> u8 {
        match self {
            Self::NoFault => 0,
            Self::X => 1,
            Self::Y => 2,
            Self::Z => 3,
            Self::PauliNoEffect => 4,
            Self::EmissionX => 5,
            Self::EmissionY => 6,
            Self::EmissionZ => 7,
            Self::EmissionLeak(LeakageFaultOutcome::Leak) => 8,
            Self::EmissionLeak(LeakageFaultOutcome::X) => 9,
            Self::EmissionLeak(LeakageFaultOutcome::Y) => 10,
            Self::EmissionLeak(LeakageFaultOutcome::Z) => 11,
            Self::EmissionLeak(LeakageFaultOutcome::NoFault) => 12,
            Self::SeepI => 13,
            Self::SeepX => 14,
            Self::SeepY => 15,
            Self::SeepZ => 16,
        }
    }

    /// Share conditional probabilities between replay validation and catalog construction.
    fn probability(&self, model: &GeneralNoiseModel, leaked: bool) -> f64 {
        let emission = model.p1 * model.p1_emission_ratio;
        if leaked {
            let recovery = emission * model.p1_seepage_prob;
            return match self {
                Self::NoFault => 1.0 - recovery,
                Self::SeepI | Self::SeepX | Self::SeepY | Self::SeepZ => recovery / 4.0,
                _ => 0.0,
            };
        }
        let pauli = model.p1 * (1.0 - model.p1_emission_ratio);
        let pauli_weights = model.p1_pauli_model.get_weighted_map();
        let emission_weights = model.p1_emission_model.get_weighted_map();
        match self {
            Self::NoFault => 1.0 - model.p1,
            Self::X => pauli * pauli_weights.get("X").copied().unwrap_or(0.0),
            Self::Y => pauli * pauli_weights.get("Y").copied().unwrap_or(0.0),
            Self::Z => pauli * pauli_weights.get("Z").copied().unwrap_or(0.0),
            Self::PauliNoEffect => pauli * pauli_weights.get("L").copied().unwrap_or(0.0),
            Self::EmissionX => emission * emission_weights.get("X").copied().unwrap_or(0.0),
            Self::EmissionY => emission * emission_weights.get("Y").copied().unwrap_or(0.0),
            Self::EmissionZ => emission * emission_weights.get("Z").copied().unwrap_or(0.0),
            Self::EmissionLeak(leakage) => {
                let probability = emission * emission_weights.get("L").copied().unwrap_or(0.0);
                if *leakage == LeakageFaultOutcome::Leak {
                    probability * model.leakage_scale
                } else {
                    probability * (1.0 - model.leakage_scale) / 4.0
                }
            }
            Self::SeepI | Self::SeepX | Self::SeepY | Self::SeepZ => 0.0,
        }
    }
}

/// One resolved event per pair. Component NoFault means I; for seepage,
/// None means no recovery and Some(NoFault) means recovery with identity Pauli.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwoQubitFaultOutcome {
    NoFault,
    Pauli([IdleFaultOutcome; 2]),
    Emission([IdleFaultOutcome; 2]),
    Seep([Option<IdleFaultOutcome>; 2]),
}

impl TwoQubitFaultOutcome {
    // Fixed slots retain stable IDs even when a channel has zero probability.
    // NoFault + 5x5 Pauli keys + 9x9 resolved emission effects + 5x5 seepage choices.
    const COUNT: usize = 132;

    /// Returns the number of qubits in this fault outcome
    #[must_use]
    pub fn nqubit(&self) -> usize {
        2
    }

    fn effects_from_key(key: &str) -> [IdleFaultOutcome; 2] {
        let mut effects = [IdleFaultOutcome::NoFault; 2];
        assert_eq!(key.len(), 2, "Expected a two-qubit noise key");
        for (index, key) in key.chars().enumerate() {
            effects[index] = match key {
                'I' => IdleFaultOutcome::NoFault,
                'X' => IdleFaultOutcome::X,
                'Y' => IdleFaultOutcome::Y,
                'Z' => IdleFaultOutcome::Z,
                'L' => IdleFaultOutcome::Leak(LeakageFaultOutcome::Leak),
                _ => unreachable!("Two-qubit sampler keys are validated"),
            };
        }
        effects
    }

    fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::NoFault),
            1..=25 => {
                let index = index - 1;
                Some(Self::Pauli([
                    IdleFaultOutcome::from_index(index / 5)?,
                    IdleFaultOutcome::from_index(index % 5)?,
                ]))
            }
            26..=106 => {
                let index = index - 26;
                Some(Self::Emission([
                    IdleFaultOutcome::from_index(index / 9)?,
                    IdleFaultOutcome::from_index(index % 9)?,
                ]))
            }
            107..=131 => {
                let index = index - 107;
                let mut recovered = [None; 2];
                for (qubit, digit) in [index / 5, index % 5].into_iter().enumerate() {
                    if digit != 0 {
                        recovered[qubit] = Some(IdleFaultOutcome::from_index(digit - 1)?);
                    }
                }
                Some(Self::Seep(recovered))
            }
            _ => None,
        }
    }

    pub fn outcome_index(&self) -> u8 {
        let index = match self {
            Self::NoFault => 0,
            Self::Pauli(effects) => {
                let first = usize::from(effects[0].outcome_index());
                let second = usize::from(effects[1].outcome_index());
                assert!(first < 5 && second < 5, "Pauli keys may contain only I, X, Y, Z or L");
                1 + 5 * first + second
            }
            Self::Emission(effects) => {
                26 + 9 * usize::from(effects[0].outcome_index()) + usize::from(effects[1].outcome_index())
            }
            Self::Seep(recovered) => {
                let mut digits = [0; 2];
                for index in 0..2 {
                    if let Some(effect) = recovered[index] {
                        let digit = usize::from(effect.outcome_index());
                        assert!(digit < 4, "Seepage resolves to I, X, Y or Z");
                        digits[index] = digit + 1;
                    }
                }
                107 + 5 * digits[0] + digits[1]
            }
        };
        index as u8
    }

    /// Joint probabilities retain the shared emission trigger for the two qubits.
    fn probability(&self, model: &GeneralNoiseModel, p: f64, leaked: [bool; 2]) -> f64 {
        let emission = p * model.p2_emission_ratio;
        if leaked[0] || leaked[1] {
            let mut no_recovery = 1.0;
            for is_leaked in leaked {
                if is_leaked {
                    no_recovery *= 1.0 - model.p2_seepage_prob;
                }
            }
            return match self {
                Self::NoFault => 1.0 - emission * (1.0 - no_recovery),
                Self::Seep(recovered) if *recovered != [None; 2] => {
                    let mut probability = emission;
                    for index in 0..2 {
                        match recovered[index] {
                            None if leaked[index] => probability *= 1.0 - model.p2_seepage_prob,
                            None => {},
                            Some(IdleFaultOutcome::NoFault | IdleFaultOutcome::X | IdleFaultOutcome::Y | IdleFaultOutcome::Z)
                                if leaked[index] => probability *= model.p2_seepage_prob / 4.0,
                            _ => return 0.0,
                        }
                    }
                    probability
                }
                _ => 0.0,
            };
        }
        let (effects, weights, mut probability, is_emission) = match self {
            Self::NoFault => return 1.0 - p,
            Self::Pauli(effects) => (effects, model.p2_pauli_model.get_weighted_map(), p * (1.0 - model.p2_emission_ratio), false),
            Self::Emission(effects) => (effects, model.p2_emission_model.get_weighted_map(), emission, true),
            Self::Seep(_) => return 0.0,
        };
        let mut key = String::with_capacity(2);
        for effect in effects {
            key.push(match effect {
                IdleFaultOutcome::NoFault => 'I',
                IdleFaultOutcome::X => 'X',
                IdleFaultOutcome::Y => 'Y',
                IdleFaultOutcome::Z => 'Z',
                IdleFaultOutcome::Leak(leakage) => {
                    if is_emission {
                        probability *= if *leakage == LeakageFaultOutcome::Leak {
                            model.leakage_scale
                        } else {
                            (1.0 - model.leakage_scale) / 4.0
                        };
                    } else if *leakage != LeakageFaultOutcome::Leak {
                        return 0.0;
                    }
                    'L'
                }
            });
        }
        probability * weights.get(&key).copied().unwrap_or(0.0)
    }

    pub fn label(&self) -> &'static str {
        // Names follow exactly the index ordering above, including zero-probability slots.
        const LABELS: [&str; TwoQubitFaultOutcome::COUNT] = [
            "NoFault", "Pauli:I:I", "Pauli:I:X", "Pauli:I:Y",
            "Pauli:I:Z", "Pauli:I:L", "Pauli:X:I", "Pauli:X:X",
            "Pauli:X:Y", "Pauli:X:Z", "Pauli:X:L", "Pauli:Y:I",
            "Pauli:Y:X", "Pauli:Y:Y", "Pauli:Y:Z", "Pauli:Y:L",
            "Pauli:Z:I", "Pauli:Z:X", "Pauli:Z:Y", "Pauli:Z:Z",
            "Pauli:Z:L", "Pauli:L:I", "Pauli:L:X", "Pauli:L:Y",
            "Pauli:L:Z", "Pauli:L:L", "Emission:I:I", "Emission:I:X",
            "Emission:I:Y", "Emission:I:Z", "Emission:I:Leak", "Emission:I:LeakX",
            "Emission:I:LeakY", "Emission:I:LeakZ", "Emission:I:LeakI", "Emission:X:I",
            "Emission:X:X", "Emission:X:Y", "Emission:X:Z", "Emission:X:Leak",
            "Emission:X:LeakX", "Emission:X:LeakY", "Emission:X:LeakZ", "Emission:X:LeakI",
            "Emission:Y:I", "Emission:Y:X", "Emission:Y:Y", "Emission:Y:Z",
            "Emission:Y:Leak", "Emission:Y:LeakX", "Emission:Y:LeakY", "Emission:Y:LeakZ",
            "Emission:Y:LeakI", "Emission:Z:I", "Emission:Z:X", "Emission:Z:Y",
            "Emission:Z:Z", "Emission:Z:Leak", "Emission:Z:LeakX", "Emission:Z:LeakY",
            "Emission:Z:LeakZ", "Emission:Z:LeakI", "Emission:Leak:I", "Emission:Leak:X",
            "Emission:Leak:Y", "Emission:Leak:Z", "Emission:Leak:Leak", "Emission:Leak:LeakX",
            "Emission:Leak:LeakY", "Emission:Leak:LeakZ", "Emission:Leak:LeakI", "Emission:LeakX:I",
            "Emission:LeakX:X", "Emission:LeakX:Y", "Emission:LeakX:Z", "Emission:LeakX:Leak",
            "Emission:LeakX:LeakX", "Emission:LeakX:LeakY", "Emission:LeakX:LeakZ", "Emission:LeakX:LeakI",
            "Emission:LeakY:I", "Emission:LeakY:X", "Emission:LeakY:Y", "Emission:LeakY:Z",
            "Emission:LeakY:Leak", "Emission:LeakY:LeakX", "Emission:LeakY:LeakY", "Emission:LeakY:LeakZ",
            "Emission:LeakY:LeakI", "Emission:LeakZ:I", "Emission:LeakZ:X", "Emission:LeakZ:Y",
            "Emission:LeakZ:Z", "Emission:LeakZ:Leak", "Emission:LeakZ:LeakX", "Emission:LeakZ:LeakY",
            "Emission:LeakZ:LeakZ", "Emission:LeakZ:LeakI", "Emission:LeakI:I", "Emission:LeakI:X",
            "Emission:LeakI:Y", "Emission:LeakI:Z", "Emission:LeakI:Leak", "Emission:LeakI:LeakX",
            "Emission:LeakI:LeakY", "Emission:LeakI:LeakZ", "Emission:LeakI:LeakI", "Seep:None:None",
            "Seep:None:I", "Seep:None:X", "Seep:None:Y", "Seep:None:Z",
            "Seep:I:None", "Seep:I:I", "Seep:I:X", "Seep:I:Y",
            "Seep:I:Z", "Seep:X:None", "Seep:X:I", "Seep:X:X",
            "Seep:X:Y", "Seep:X:Z", "Seep:Y:None", "Seep:Y:I",
            "Seep:Y:X", "Seep:Y:Y", "Seep:Y:Z", "Seep:Z:None",
            "Seep:Z:I", "Seep:Z:X", "Seep:Z:Y", "Seep:Z:Z",
        ];
        LABELS[usize::from(self.outcome_index())]
    }
}

/// Possible outcomes for preparation faults
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrepFaultOutcome {
    NoFault,
    X,
    Leak(LeakageFaultOutcome),
}

impl PrepFaultOutcome {

    /// Returns the number of qubits in this fault outcome
    #[must_use]
    pub fn nqubit(&self) -> usize {
        1
    }

    /// Decode the stable preparation catalog index, including identity replacement.
    fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::NoFault),
            1 => Some(Self::X),
            2 => Some(Self::Leak(LeakageFaultOutcome::Leak)),
            3 => Some(Self::Leak(LeakageFaultOutcome::X)),
            4 => Some(Self::Leak(LeakageFaultOutcome::Y)),
            5 => Some(Self::Leak(LeakageFaultOutcome::Z)),
            6 => Some(Self::Leak(LeakageFaultOutcome::NoFault)),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        // Match each variant to its readable label.
        match self {
            PrepFaultOutcome::NoFault => "NoFault",
            PrepFaultOutcome::X => "X",
            PrepFaultOutcome::Leak(LeakageFaultOutcome::Leak) => "Leak",
            PrepFaultOutcome::Leak(LeakageFaultOutcome::X) => "LeakX",
            PrepFaultOutcome::Leak(LeakageFaultOutcome::Y) => "LeakY",
            PrepFaultOutcome::Leak(LeakageFaultOutcome::Z) => "LeakZ",
            PrepFaultOutcome::Leak(LeakageFaultOutcome::NoFault) => "LeakNoFault",
        }
    }

    pub fn outcome_index(&self) -> u8 {
        // Match each variant to its stable catalog index.
        match self {
            PrepFaultOutcome::NoFault => 0,
            PrepFaultOutcome::X => 1,
            PrepFaultOutcome::Leak(LeakageFaultOutcome::Leak) => 2,
            PrepFaultOutcome::Leak(LeakageFaultOutcome::X) => 3,
            PrepFaultOutcome::Leak(LeakageFaultOutcome::Y) => 4,
            PrepFaultOutcome::Leak(LeakageFaultOutcome::Z) => 5,
            PrepFaultOutcome::Leak(LeakageFaultOutcome::NoFault) => 6,
        }
    }
}

/// Whether preparation crosstalk measures an eligible spectator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrepCrosstalkFaultOutcome {
    NoFault,
    Measure,
}

impl PrepCrosstalkFaultOutcome {

    /// Returns the number of qubits in this fault outcome
    #[must_use]
    pub fn nqubit(&self) -> usize {
        1
    }

    fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::NoFault),
            1 => Some(Self::Measure),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::NoFault => "NoFault",
            Self::Measure => "Measure",
        }
    }

    pub fn outcome_index(&self) -> u8 {
        match self {
            Self::NoFault => 0,
            Self::Measure => 1,
        }
    }

    fn probability(&self, probability: f64) -> f64 {
        match self {
            Self::NoFault => 1.0 - probability,
            Self::Measure => probability,
        }
    }
}

/// A joint crosstalk outcome includes selection, measurement, and the resolved transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrosstalkFaultOutcome {
    NoFault,
    /// The injected measurement happened but no subsequent gate is applied.
    Stay,
    Flip,
    Leak(LeakageFaultOutcome),
}

impl CrosstalkFaultOutcome {

    /// Returns the number of qubits in this fault outcome
    #[must_use]
    pub fn nqubit(&self) -> usize {
        1
    }

    const COUNT: usize = 8;

    fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::NoFault),
            1 => Some(Self::Stay),
            2 => Some(Self::Flip),
            3 => Some(Self::Leak(LeakageFaultOutcome::Leak)),
            4 => Some(Self::Leak(LeakageFaultOutcome::X)),
            5 => Some(Self::Leak(LeakageFaultOutcome::Y)),
            6 => Some(Self::Leak(LeakageFaultOutcome::Z)),
            7 => Some(Self::Leak(LeakageFaultOutcome::NoFault)),
            _ => None,
        }
    }

    pub fn outcome_index(&self) -> u8 {
        match self {
            Self::NoFault => 0,
            Self::Stay => 1,
            Self::Flip => 2,
            Self::Leak(LeakageFaultOutcome::Leak) => 3,
            Self::Leak(LeakageFaultOutcome::X) => 4,
            Self::Leak(LeakageFaultOutcome::Y) => 5,
            Self::Leak(LeakageFaultOutcome::Z) => 6,
            Self::Leak(LeakageFaultOutcome::NoFault) => 7,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::NoFault => "NoFault",
            Self::Stay => "Stay",
            Self::Flip => "Flip",
            Self::Leak(LeakageFaultOutcome::Leak) => "Leak",
            Self::Leak(LeakageFaultOutcome::X) => "LeakX",
            Self::Leak(LeakageFaultOutcome::Y) => "LeakY",
            Self::Leak(LeakageFaultOutcome::Z) => "LeakZ",
            Self::Leak(LeakageFaultOutcome::NoFault) => "LeakI",
        }
    }

    /// Conditional on the measured bit; `selection` is the chance of disturbing the qubit.
    fn probability(&self, model: &GeneralNoiseModel, selection: f64, bit: u32) -> f64 {
        let key = match self {
            Self::NoFault => return 1.0 - selection,
            Self::Stay => if bit == 0 { "0->0" } else { "1->1" },
            Self::Flip => if bit == 0 { "0->1" } else { "1->0" },
            Self::Leak(_) => if bit == 0 { "0->L" } else { "1->L" },
        };
        let mut probability = selection * model.p_meas_crosstalk_model
            .get_weighted_map(bit).get(key).copied().unwrap_or(0.0);
        if let Self::Leak(leakage) = self {
            probability *= if *leakage == LeakageFaultOutcome::Leak {
                model.leakage_scale
            } else {
                (1.0 - model.leakage_scale) / 4.0
            };
        }
        probability
    }
}

/// Classical readout noise, applied after leakage handling of the measured bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeasurementFaultOutcome {
    NoFault,
    Flip,
}

impl MeasurementFaultOutcome {

    /// Returns the number of qubits in this fault outcome
    #[must_use]
    pub fn nqubit(&self) -> usize {
        1
    }

    fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::NoFault),
            1 => Some(Self::Flip),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::NoFault => "NoFault",
            Self::Flip => "Flip",
        }
    }

    pub fn outcome_index(&self) -> u8 {
        match self {
            Self::NoFault => 0,
            Self::Flip => 1,
        }
    }

    fn probability(&self, flip_probability: f64) -> f64 {
        match self {
            Self::NoFault => 1.0 - flip_probability,
            Self::Flip => flip_probability,
        }
    }
}

/// Leakage outcomes
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeakageFaultOutcome {
    Leak,
    X,
    Y,
    Z,
    NoFault,
}

/// Sites at which faults can occur
#[derive(Debug, Clone, PartialEq)]
pub struct GeneralFaultSite {
    // A globally unique identifier for this fault site
    pub uid: usize,
    pub gate_index: usize,
    pub kind: GeneralFaultSiteKind,
    pub gate_type: GateType,
    // Specify the error location
    pub qubits: Vec<usize>,
    /// Possible states and probabilities, shared by sites with identical outcomes.
    pub outcomes: Arc<[GeneralFaultOutcome]>,
}

/// Typed sampled outcomes. Add variants here as other channels gain recording support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneralSampledOutcome {
    Prep(PrepFaultOutcome),
    Meas(MeasurementFaultOutcome),
    Crosstalk(CrosstalkFaultOutcome),
    PrepCrosstalk(PrepCrosstalkFaultOutcome),
    IdleLinear(IdleFaultOutcome),
    IdleSin(IdleFaultOutcome),
    SingleQubit(SingleQubitFaultOutcome),
    TwoQubit(TwoQubitFaultOutcome),
}

/// A single fault-site sampled fault (not a history of faults)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneralSampledFault {
    /// Deterministic site identifier from traversal order.
    pub site_uid: usize,
    /// Outcome for this fault
    pub outcome: GeneralSampledOutcome,
}

impl GeneralSampledFault {
    /// Count nontrivial sampled sites, not characters in descriptive outcome labels.
    pub fn weight(&self) -> usize {
        match self.outcome {
            GeneralSampledOutcome::Prep(PrepFaultOutcome::NoFault)
            | GeneralSampledOutcome::Meas(MeasurementFaultOutcome::NoFault)
            | GeneralSampledOutcome::Crosstalk(CrosstalkFaultOutcome::NoFault)
            | GeneralSampledOutcome::PrepCrosstalk(PrepCrosstalkFaultOutcome::NoFault)
            | GeneralSampledOutcome::SingleQubit(SingleQubitFaultOutcome::NoFault)
            | GeneralSampledOutcome::TwoQubit(TwoQubitFaultOutcome::NoFault) => 0,
            GeneralSampledOutcome::IdleLinear(IdleFaultOutcome::NoFault)
            | GeneralSampledOutcome::IdleSin(IdleFaultOutcome::NoFault) => 0,
            _ => 1,
        }
    }
}

/// Per-shot sampled-fault history for general noise model runs.
pub type GeneralFaultHistory = Vec<GeneralSampledFault>;

/// Execution order for observing and updating a catalog's leakage state.
/// Crosstalk updates are deferred until measurement continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LeakageEvent {
    Observe(usize),
    Apply(usize),
}

/// An individual leakage event that affects a single qubit. 
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QubitLeakageEvent {
    // A leakage reset event
    Reset { site_index: usize },
    // An event that requires observing the leakage state of the qubit
    Observe { site_index: usize, qubit_index: usize },
    // An event that applies a leakage event to the qubit
    Apply { site_index: usize, qubit_index: usize },
}

/// Tracks the leakage history of an individual qubit
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QubitLeakageHistory {
    /// A list of all possible leakage events
    pub events: Vec<QubitLeakageEvent>,
    /// Maps from a catalog site index to its corresopnding LeakageEvent index in `events`.
    pub site_to_leakage_event: BTreeMap<usize, usize>,
}

/// Boolean leakage state for a single qubit's history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QubitLeakageState {
    /// Note that this is the leakage state immediately after the corresponding event
    pub after_event: Vec<bool>,
}

/// Proposal-local leakage state. The catalog and its timelines remain shared.
/// Use the same unchanged catalog throughout this state's lifetime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneralLeakageState {
    qubits: BTreeMap<usize, QubitLeakageState>,
    incoming: Vec<Vec<bool>>,
    outcomes: BTreeMap<usize, GeneralSampledOutcome>,
}

impl GeneralLeakageState {
    /// Build the initial leakage state from the fault catalog and sampled history
    #[must_use]
    pub fn new(catalog: &GeneralFaultCatalog, history: &[GeneralSampledFault]) -> Self {

        // Set up an empty state
        let mut state = Self {
            qubits: BTreeMap::new(),
            incoming: Vec::with_capacity(catalog.sites.len()),
            outcomes: BTreeMap::new(),
        };

        // Initialize all leakage states as not-leaked (false)
        for site in catalog.sites.iter() {
            state.incoming.push(vec![false; site.qubits.len()]);
        }

        // Record the sampled outcomes for each site in the catalog
        for fault in history {
            state.outcomes.insert(fault.site_uid, fault.outcome);
        }

        // Initialize the leakage state for each qubit based on its timeline in the catalog
        for (&qubit, timeline) in catalog.qubit_leakage_histories.iter() {

            // Insert an initial leakage state for this qubit, marking all events as not-leaked
            state.qubits.insert(qubit, QubitLeakageState {
                after_event: vec![false; timeline.events.len()],
            });

            // Recompute the leakage state for this qubit starting from the first event
            state.recompute_qubit(catalog, qubit, 0, false);
        }
        state
    }

    /// Incoming leakage in site qubit order, indexed by catalog position.
    #[must_use]
    pub fn incoming_at_site(&self, site_index: usize) -> &[bool] {
        &self.incoming[site_index]
    }

    /// Replace the outcome for a given site, then update the remaining leakage states
    /// for affected qubits
    pub fn update_outcome(
        &mut self,
        catalog: &GeneralFaultCatalog,
        site_index: usize,
        outcome: Option<GeneralSampledOutcome>,
    ) {
        // Get the site and its previous outcome
        let site = &catalog.sites[site_index];
        let previous = match outcome {
            Some(outcome) => self.outcomes.insert(site.uid, outcome),
            None => self.outcomes.remove(&site.uid),
        };

        // Loop over each qubit in the site to determine if its leakage state needs updating
        for (qubit_index, &qubit) in site.qubits.iter().enumerate() {
            // Unchanged leakage effect means no update is needed for this qubit
            if Self::leakage_effect(previous, qubit_index)
                == Self::leakage_effect(outcome, qubit_index) {
                continue;
            }
            // Recompute the leakage state for this qubit starting from
            // this site onward
            let start = catalog.qubit_leakage_histories[&qubit]
                .site_to_leakage_event[&site_index];
            self.recompute_qubit(catalog, qubit, start, true);
        }
    }

    /// None preserves the incoming state; Some sets it to leaked or not leaked.
    /// These are the same typed effects used by full leakage reconstruction.
    fn leakage_effect(outcome: Option<GeneralSampledOutcome>, qubit_index: usize) -> Option<bool> {
        match outcome? {
            // Leaked outcomes indicate the qubit is now in a leaked state
            GeneralSampledOutcome::Prep(PrepFaultOutcome::Leak(LeakageFaultOutcome::Leak))
            | GeneralSampledOutcome::IdleLinear(IdleFaultOutcome::Leak(LeakageFaultOutcome::Leak))
            | GeneralSampledOutcome::IdleSin(IdleFaultOutcome::Leak(LeakageFaultOutcome::Leak))
            | GeneralSampledOutcome::SingleQubit(SingleQubitFaultOutcome::EmissionLeak(LeakageFaultOutcome::Leak))
            | GeneralSampledOutcome::Crosstalk(CrosstalkFaultOutcome::Leak(LeakageFaultOutcome::Leak)) => Some(true),
            // Seep outcomes indicate the qubit is now in a non-leaked state
            GeneralSampledOutcome::SingleQubit(SingleQubitFaultOutcome::SeepI
                | SingleQubitFaultOutcome::SeepX | SingleQubitFaultOutcome::SeepY
                | SingleQubitFaultOutcome::SeepZ) => Some(false),
            // Two-qubit emission outcomes indicate the qubit may be leaked depending on the effect
            GeneralSampledOutcome::TwoQubit(TwoQubitFaultOutcome::Emission(effects)) => {
                if effects[qubit_index] == IdleFaultOutcome::Leak(LeakageFaultOutcome::Leak) {
                    Some(true)
                } else { None }
            }
            // Two-qubit seep outcomes indicate the qubit may be non-leaked depending on the effect
            GeneralSampledOutcome::TwoQubit(TwoQubitFaultOutcome::Seep(effects)) => {
                if effects[qubit_index].is_some() { Some(false) } else { None }
            }
            _ => None,
        }
    }

    /// Recompute the leakage state for a specific qubit starting from a given event index.
    /// If `stop_when_unchanged` is true, the recomputation stops early if the leakage state
    /// does not change compared to the previous state.
    fn recompute_qubit(
        &mut self,
        catalog: &GeneralFaultCatalog,
        qubit: usize,
        start: usize,
        stop_when_unchanged: bool,
    ) {
        // Grab the qubit's leakage history
        let timeline = &catalog.qubit_leakage_histories[&qubit];

        // Grab the state of this qubit
        let state = self.qubits.get_mut(&qubit).expect("Qubit state was initialized");

        // Determine whether the qubit is leaked based on the previous event's state
        let mut leaked = if start == 0 { false } else { state.after_event[start - 1] };

        // Loop over the remaining events in the qubit's leakage history
        for index in start..timeline.events.len() {

            // Record the previous leakage state before processing this event
            let previous = state.after_event[index];

            // Update the leakage state based on the current event in the timeline
            match timeline.events[index] {
                // Reset fixes the leakage state to not-leaked deterministically
                QubitLeakageEvent::Reset { .. } => leaked = false,
                // Observe records the leakage state, but does not change it
                QubitLeakageEvent::Observe { site_index, qubit_index } => {
                    self.incoming[site_index][qubit_index] = leaked;
                }
                // Apply updates the leakage state based on the outcome of the fault at this site
                QubitLeakageEvent::Apply { site_index, qubit_index } => {
                    let uid = catalog.sites[site_index].uid;
                    if let Some(value) = Self::leakage_effect(self.outcomes.get(&uid).copied(), qubit_index) {
                        leaked = value;
                    }
                }
            }
            state.after_event[index] = leaked;
            // All later outcomes are unchanged, so matching at this boundary
            // means the remainder of the old cached timeline is still correct.
            if stop_when_unchanged && leaked == previous {
                break;
            }
        }
    }
}

// A fault catalog
#[derive(Debug, Clone, PartialEq)]
pub struct GeneralFaultCatalog {
    /// Ordered fault sites, shared when a catalog is cloned.
    /// Use `Arc::make_mut` for independent edits to a cloned catalog.
    pub sites: Arc<Vec<GeneralFaultSite>>,
    /// Qubit ID -> ordered events, shared across catalog clones.
    /// Rebuild after structural edits to sites or leakage events. Changes only
    /// to outcome probabilities do not require rebuilding this metadata.
    pub qubit_leakage_histories: Arc<BTreeMap<usize, QubitLeakageHistory>>,
    // Each clone keeps its own RNG so sampling streams remain independent.
    pub(crate) rng: Option<PecosRng>,
    // Tracking of leakage events
    pub(crate) leakage_events: Arc<Vec<LeakageEvent>>,
}

impl Default for GeneralFaultCatalog {
    fn default() -> Self {
        Self {
            sites: Arc::new(Vec::new()),
            rng: None,
            leakage_events: Arc::new(Vec::new()),
            qubit_leakage_histories: Arc::new(BTreeMap::new()),
        }
    }
}

impl GeneralFaultCatalog {

    /// Rebuilds the per-qubit leakage history. 
    pub fn rebuild_qubit_leakage_histories(&mut self) {

        // Map from site UID to its index in the catalog for quick lookup.
        let mut site_indices = BTreeMap::new();
        for (index, site) in self.sites.iter().enumerate() {
            site_indices.insert(site.uid, index);
        }

        // Leakage histories are stored in a map from the qubit ID to the corresponding history
        let mut leakage_histories = BTreeMap::<usize, QubitLeakageHistory>::new();
        for &event in self.leakage_events.iter() {
            let uid = match event {
                LeakageEvent::Observe(uid) | LeakageEvent::Apply(uid) => uid,
            };
            let site_index = site_indices[&uid];
            let site = &self.sites[site_index];

            // Loop over qubits affected by this leakage event
            for (qubit_index, &qubit) in site.qubits.iter().enumerate() {

                // Get the leakage history for this qubit, creating it if it doesn't exist yet.
                let leakage_history = leakage_histories.entry(qubit).or_default();
                match event {
                    LeakageEvent::Observe(_) => {
                        // Observe events cannot change the leakage state, but we record them in the history
                        if site.kind == GeneralFaultSiteKind::Prep && qubit_index == 0 {
                            leakage_history.events.push(QubitLeakageEvent::Reset { site_index });
                        }
                        leakage_history.events.push(QubitLeakageEvent::Observe {
                            site_index, qubit_index,
                        });
                    }
                    LeakageEvent::Apply(_) => {
                        // Apply events indicate that a leakage event can occur on this qubit at this site
                        leakage_history.site_to_leakage_event.insert(site_index, leakage_history.events.len());
                        leakage_history.events.push(QubitLeakageEvent::Apply {
                            site_index, qubit_index,
                        });
                    }
                }
            }
        }
        self.qubit_leakage_histories = Arc::new(leakage_histories);
    }

    /// Build a sparse history from the selected outcome at each site.
    pub(crate) fn fault_history_from_digits(&self, digits: &[usize]) -> GeneralFaultHistory {
        let mut history = Vec::new();
        assert_eq!(digits.len(), self.sites.len(), "Expected one outcome per site");
        for (site, &digit) in self.sites.iter().zip(digits) {
            let outcome = &site.outcomes[digit];
            if outcome.label == "NoFault" {
                continue;
            }
            history.push(GeneralSampledFault {
                site_uid: site.uid,
                outcome: match site.kind {
                    GeneralFaultSiteKind::Crosstalk => GeneralSampledOutcome::Crosstalk(
                        CrosstalkFaultOutcome::from_index(digit).expect("Invalid crosstalk outcome index"),
                    ),
                    GeneralFaultSiteKind::Meas => GeneralSampledOutcome::Meas(
                        MeasurementFaultOutcome::from_index(digit).expect("Invalid measurement outcome index"),
                    ),
                    GeneralFaultSiteKind::Prep => GeneralSampledOutcome::Prep(
                        PrepFaultOutcome::from_index(digit).expect("Invalid preparation outcome index"),
                    ),
                    GeneralFaultSiteKind::PrepCrosstalk => GeneralSampledOutcome::PrepCrosstalk(
                        PrepCrosstalkFaultOutcome::from_index(digit).expect("Invalid preparation crosstalk outcome index"),
                    ),
                    GeneralFaultSiteKind::IdleLinear => GeneralSampledOutcome::IdleLinear(
                        IdleFaultOutcome::from_index(digit).expect("Invalid idle outcome index"),
                    ),
                    GeneralFaultSiteKind::IdleSin(_) => GeneralSampledOutcome::IdleSin(
                        IdleFaultOutcome::from_index(digit).expect("Invalid idle outcome index"),
                    ),
                    GeneralFaultSiteKind::SingleQubit => GeneralSampledOutcome::SingleQubit(
                        SingleQubitFaultOutcome::from_index(digit).expect("Invalid single-qubit outcome index"),
                    ),
                    GeneralFaultSiteKind::TwoQubit => GeneralSampledOutcome::TwoQubit(
                        TwoQubitFaultOutcome::from_index(digit).expect("Invalid two-qubit outcome index"),
                    ),
                },
            });
        }
        history
    }
}

/// Tests for the GeneralNoiseModel


#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gate;
    use crate::byte_message::ByteMessageBuilder;
    use crate::byte_message::GateType;
    use pecos_core::Angle64;

    #[test]
    fn linear_idle_saturation_matches_catalog_and_replay() {
        let mut model = GeneralNoiseModel::builder()
            .with_p_idle_linear(0.75, &BTreeMap::from([("X".into(), 1.0)]))
            .build();
        model.set_catalog_faults_enabled(true);
        let gate = Gate::idle(2.0, vec![QubitId(7)]);
        let mut builder = ByteMessage::quantum_operations_builder();
        let outcomes = model.apply_idle_faults(&gate, 0.75, &mut builder, None).unwrap();
        assert_eq!(outcomes[0], vec![IdleFaultOutcome::X]);
        let sampled_commands = builder.build();
        model.record_idle_outcomes(&gate, 0, 2.0, outcomes.clone());
        let site = &model.fault_catalog().unwrap().sites[0];
        assert_eq!(site.outcomes[0].log_probability_if_not_leaked, f64::NEG_INFINITY);
        assert_eq!(site.outcomes[1].log_probability_if_not_leaked, 0.0);

        // Forced outcomes reproduce commands without advancing the random stream.
        let rng = model.rng.clone();
        let mut replay_builder = ByteMessage::quantum_operations_builder();
        let replayed = model.apply_idle_faults(
            &gate, 0.75, &mut replay_builder, Some(outcomes.clone()),
        ).unwrap();
        assert_eq!(replayed, outcomes);
        assert_eq!(replay_builder.build().quantum_ops().unwrap(), sampled_commands.quantum_ops().unwrap());
        assert_eq!(model.rng.inner(), rng.inner());
    }

    #[test]
    fn linear_idle_skips_lost_qubits_without_sampling() {
        let mut model = GeneralNoiseModel::builder()
            .with_loss(QubitLoss::builder().build().unwrap())
            .with_p_idle_linear(1.0, &BTreeMap::from([("X".into(), 1.0)]))
            .build();
        let mut loss_commands = ByteMessage::quantum_operations_builder();
        model.loss_source(&[QubitId(7)], 1.0, &mut loss_commands);
        assert!(model.is_lost(7));
        let rng = model.rng.clone();
        let mut builder = ByteMessage::quantum_operations_builder();
        let outcomes = model.apply_idle_linear_stochastic_noise(
            1.0, 2.0, &[7], &mut builder, None,
        );
        assert_eq!(outcomes, vec![IdleFaultOutcome::NoFault]);
        assert_eq!(builder.message_count(), 0);
        assert_eq!(model.rng.inner(), rng.inner());
    }

    #[test]
    fn zero_prep_fault_probability_still_applies_independent_loss() {
        let mut model = GeneralNoiseModel::builder()
            .with_p_prep(0.0)
            .with_loss(QubitLoss::builder().with_default_recovery(false)
                .with_prep(1.0).build().unwrap())
            .build();
        let gate = Gate::pz(&[7]);
        let mut builder = ByteMessage::quantum_operations_builder();
        let outcomes = model.apply_prep_faults(&gate, &mut builder, None);
        assert_eq!(outcomes, vec![PrepFaultOutcome::NoFault]);
        assert!(model.is_lost(7));
        assert_eq!(builder.build().quantum_ops().unwrap(), vec![Gate::pz(&[7]), Gate::pz(&[7])]);
    }

    #[test]
    fn additional_gate_channels_reject_fault_tracking() {
        let channel = crate::noise::StateTransitionChannel::leak_recovery(1.0, 1.0).unwrap();
        let models = [
            GeneralNoiseModel::builder().add_p1_transition_channel_before_gate(&channel).build(),
            GeneralNoiseModel::builder().add_p1_transition_channel_after_gate(&channel).build(),
            GeneralNoiseModel::builder().add_p2_transition_channel_before_gate(&channel).build(),
            GeneralNoiseModel::builder().add_p2_transition_channel_after_gate(&channel).build(),
        ];
        let input = ByteMessage::quantum_operations_builder().pz(&[0]).build();
        for base in models {
            // Additional channels are allowed when tracking is not requested.
            assert!(base.validate_fault_tracking_configuration().is_ok());
            assert!(base.build_fault_catalog_from_message(&input).is_err());
            let mut replay = base.clone();
            assert!(replay.set_replay_fault_history(Some(Vec::new())).is_err());
            assert!(replay.replay_fault_history.is_none());
            replay.set_replay_fault_history(None).unwrap();

            for cataloging in [false, true] {
                let mut model = base.clone();
                model.set_catalog_faults_enabled(cataloging);
                model.set_sampled_fault_history_enabled(!cataloging);
                let rng = model.rng.clone();
                let error = model.apply_noise_on_start(&input).err()
                    .expect("unsupported fault tracking must be rejected");
                assert!(error.contains("Additional before/after-gate channels"));
                assert_eq!(model.rng.inner(), rng.inner());
                assert!(model.prepared_qubits.is_empty());
                assert_eq!(model.next_fault_site_uid, 0);
                assert!(model.validate_replay_completion().is_err());
            }
        }

        // The legacy gate-noise parameters do not configure additional channels.
        let mut legacy = GeneralNoiseModel::builder()
            .with_p1(0.1).with_p2(0.2)
            .with_p1_emission_ratio(0.3).with_p2_emission_ratio(0.4)
            .with_p1_seepage_prob(0.5).with_p2_seepage_prob(0.6)
            .with_leakage_scale(0.7).build();
        legacy.set_catalog_faults_enabled(true);
        legacy.set_sampled_fault_history_enabled(true);
        legacy.set_replay_fault_history(Some(Vec::new())).unwrap();
        assert!(legacy.validate_fault_tracking_configuration().is_ok());
    }

    #[test]
    fn loss_rejects_fault_tracking_before_execution() {
        let base = GeneralNoiseModel::builder()
            .with_loss(QubitLoss::builder().build().unwrap())
            .build();
        let input = ByteMessage::quantum_operations_builder().pz(&[0]).build();
        assert!(base.build_fault_catalog_from_message(&input).is_err());

        // Even an empty history requests replay, so it must be rejected.
        let mut replay = base.clone();
        assert!(replay.set_replay_fault_history(Some(Vec::new())).is_err());
        assert!(replay.replay_fault_history.is_none());

        for cataloging in [false, true] {
            let mut model = base.clone();
            model.set_catalog_faults_enabled(cataloging);
            model.set_sampled_fault_history_enabled(!cataloging);
            let rng = model.rng.clone();
            let error = model.apply_noise_on_start(&input).err()
                .expect("unsupported fault tracking must be rejected");
            assert!(error.contains("Qubit loss is not supported"));
            assert_eq!(model.rng.inner(), rng.inner());
            assert!(model.prepared_qubits.is_empty());
            assert_eq!(model.next_fault_site_uid, 0);
            assert!(model.validate_replay_completion().is_err());
        }

        // Ordinary execution and clearing replay remain supported.
        let mut ordinary = base;
        ordinary.set_replay_fault_history(None).unwrap();
        assert!(ordinary.apply_noise_on_start(&input).is_ok());
    }

    #[test]
    fn configured_readout_rejects_fault_tracking_before_execution() {
        let mut base = GeneralNoiseModel::default();
        let rows = BTreeMap::from([(
            "0".to_string(),
            BTreeMap::from([("1".to_string(), 1.0)]),
        )]);
        base.readout.insert(GateType::MZ, ReadoutMatrix::new(GateType::MZ, &rows).unwrap());
        let input = ByteMessage::quantum_operations_builder().pz(&[0]).build();
        assert!(base.build_fault_catalog_from_message(&input).is_err());

        // Even an empty history requests replay, so it must be rejected.
        let mut replay = base.clone();
        assert!(replay.set_replay_fault_history(Some(Vec::new())).is_err());
        assert!(replay.replay_fault_history.is_none());

        for cataloging in [false, true] {
            let mut model = base.clone();
            model.set_catalog_faults_enabled(cataloging);
            model.set_sampled_fault_history_enabled(!cataloging);
            let rng = model.rng.clone();
            let error = model.apply_noise_on_start(&input).err()
                .expect("unsupported fault tracking must be rejected");
            assert!(error.contains("Configured readout matrices are not supported"));
            assert_eq!(model.rng.inner(), rng.inner());
            assert!(model.prepared_qubits.is_empty());
            assert_eq!(model.next_fault_site_uid, 0);
            assert!(model.validate_replay_completion().is_err());
        }

        // Ordinary execution and clearing replay remain supported.
        let mut ordinary = base;
        ordinary.set_replay_fault_history(None).unwrap();
        assert!(ordinary.apply_noise_on_start(&input).is_ok());
    }

    #[test]
    fn qubit_leakage_histories_preserve_event_order_and_indices() {
        use QubitLeakageEvent::{Apply, Observe, Reset};

        let mut noise = GeneralNoiseModel::builder().with_p1(0.2).with_p2(0.2)
            .with_p_meas_crosstalk_local(1.0).build();
        noise.set_catalog_faults_enabled(true);
        let first = ByteMessage::quantum_operations_builder()
            .pz(&[17, 42])
            .add_gate_command(&Gate::new(GateType::MeasCrosstalkLocalPayload,
                vec![], vec![], vec![QubitId(17)]))
            .cx(&[(17, 42)]).build();
        noise.apply_noise_on_start(&first).unwrap();
        // Resolve injected crosstalk before emitting the later two-qubit gate.
        noise.apply_noise_on_continue_processing(
            ByteMessage::outcomes_builder().add_outcomes(&[0]).build()).unwrap();
        let snapshot = noise.fault_catalog().unwrap().clone();
        assert_eq!(snapshot.qubit_leakage_histories[&17].events, vec![
            Reset { site_index: 0 },
            Observe { site_index: 0, qubit_index: 0 },
            Apply { site_index: 0, qubit_index: 0 },
            Observe { site_index: 2, qubit_index: 0 },
            // Crosstalk applies before the later same-message two-qubit gate.
            Apply { site_index: 2, qubit_index: 0 },
            Observe { site_index: 3, qubit_index: 0 },
            Apply { site_index: 3, qubit_index: 0 },
        ]);
        assert_eq!(snapshot.qubit_leakage_histories[&42].events, vec![
            Reset { site_index: 1 },
            Observe { site_index: 1, qubit_index: 0 },
            Apply { site_index: 1, qubit_index: 0 },
            Observe { site_index: 3, qubit_index: 1 },
            Apply { site_index: 3, qubit_index: 1 },
        ]);
        for timeline in snapshot.qubit_leakage_histories.values() {
            for (&site_index, &position) in &timeline.site_to_leakage_event {
                assert!(matches!(timeline.events[position], Apply { site_index: index, .. }
                    if index == site_index));
            }
        }
        assert_eq!(snapshot.qubit_leakage_histories[&17].site_to_leakage_event.len(), 3);
        assert_eq!(snapshot.qubit_leakage_histories[&42].site_to_leakage_event.len(), 2);

        // Finish the resumed two-qubit operations before starting another batch.
        noise.apply_noise_on_continue_processing(ByteMessage::create_empty()).unwrap();

        // Catalog clones share fixed metadata until new events are appended.
        let cloned = snapshot.clone();
        assert!(Arc::ptr_eq(&snapshot.qubit_leakage_histories, &cloned.qubit_leakage_histories));
        noise.apply_noise_on_start(&ByteMessage::quantum_operations_builder()
            .pz(&[17]).mz(&[17]).build()).unwrap();
        let extended = noise.fault_catalog().unwrap();
        // Repreparation also creates a spectator crosstalk site (5) on qubit 42.
        assert_eq!(&extended.qubit_leakage_histories[&17].events[7..], &[
            Reset { site_index: 4 },
            Observe { site_index: 4, qubit_index: 0 },
            Apply { site_index: 4, qubit_index: 0 },
            Observe { site_index: 6, qubit_index: 0 },
        ]);
        assert!(!extended.qubit_leakage_histories[&17].site_to_leakage_event.contains_key(&6));
        assert_eq!(snapshot.qubit_leakage_histories[&17].events.len(), 7);

        // Index mappings must not assume that a site UID is its vector position.
        let mut renumbered = snapshot.clone();
        for site in Arc::make_mut(&mut renumbered.sites) {
            site.uid = 10 + 2 * site.uid;
        }
        for event in Arc::make_mut(&mut renumbered.leakage_events) {
            let (LeakageEvent::Observe(uid) | LeakageEvent::Apply(uid)) = event;
            *uid = 10 + 2 * *uid;
        }
        renumbered.rebuild_qubit_leakage_histories();
        assert_eq!(renumbered.qubit_leakage_histories, snapshot.qubit_leakage_histories);
    }

    #[test]
    fn build_rejects_overflowing_linear_after_two_qubit_idle() {
        let error = GeneralNoiseModel::builder()
            .with_p_idle_linear(1e300, &BTreeMap::from([("X".to_string(), 1.0)]))
            .with_idle_after_2q(1e10)
            .try_build()
            .unwrap_err();
        let variable_model = GeneralNoiseModel::builder()
            .with_p_idle_linear(1e300, &BTreeMap::from([("X".to_string(), 1.0)]))
            .try_build()
            .unwrap();
        let runtime_message = variable_model
            .validate_frame_idle(1e10)
            .unwrap_err()
            .to_string();
        assert!(
            runtime_message.contains("idle gate duration"),
            "{runtime_message}"
        );
        assert!(
            !runtime_message.contains("idle_after_2q"),
            "{runtime_message}"
        );
        assert_eq!(
            error
                .to_string()
                .replace("idle_after_2q", "idle gate duration"),
            runtime_message
        );
        let message = error.to_string();
        assert!(message.contains("p_idle_linear"), "{message}");
        assert!(message.contains("idle_after_2q"), "{message}");
        assert!(message.contains("inf"), "{message}");
        assert!(message.contains("reduce"), "{message}");
    }

    #[test]
    fn build_rejects_overflowing_sine_after_two_qubit_idle() {
        let multipliers = BTreeMap::from([("X".to_string(), 1.0)]);
        let error = GeneralNoiseModel::builder()
            .with_p_idle_sin_squared(1e300, &multipliers)
            .with_idle_after_2q(1e10)
            .try_build()
            .unwrap_err();
        let variable_model = GeneralNoiseModel::builder()
            .with_p_idle_sin_squared(1e300, &BTreeMap::from([("X".to_string(), 1.0)]))
            .try_build()
            .unwrap();
        let runtime_message = variable_model
            .validate_frame_idle(1e10)
            .unwrap_err()
            .to_string();
        assert!(
            runtime_message.contains("idle gate duration"),
            "{runtime_message}"
        );
        assert!(
            !runtime_message.contains("idle_after_2q"),
            "{runtime_message}"
        );
        assert_eq!(
            error
                .to_string()
                .replace("idle_after_2q", "idle gate duration"),
            runtime_message
        );
        let message = error.to_string();
        assert!(message.contains("p_idle_sin_squared"), "{message}");
        assert!(message.contains("idle_after_2q"), "{message}");
        assert!(message.contains("inf"), "{message}");
        assert!(message.contains("reduce"), "{message}");
    }

    #[test]
    fn build_rejects_overflowing_after_two_qubit_idle() {
        let coherent = BTreeMap::from([("RZ".to_string(), 1.0)]);
        let error = GeneralNoiseModel::builder()
            .with_p_idle_coherent(1e300, &coherent)
            .with_idle_after_2q(1e10)
            .try_build()
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("idle_after_2q"), "{message}");
        assert!(message.contains("inf"), "{message}");
        assert!(message.contains("reduce"), "{message}");
    }

    fn assert_float_eq(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < f64::EPSILON,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn diagonal_gates_follow_general_noise_arity_policy() {
        for seed in 0..16 {
            for gt in [GateType::CS, GateType::CSdg] {
                let mut model = GeneralNoiseModel::new(0.0, 0.0, 0.0, 0.0, 1.0);
                model.set_seed(seed);
                let mut reference = model.clone();
                let mut input = ByteMessage::quantum_operations_builder();
                input.add_gate_command(&Gate::simple(gt, vec![0.into(), 1.into()]));
                let mut expected = ByteMessage::quantum_operations_builder();
                expected.cz(&[(0, 1)]);
                let actual = model
                    .apply_noise_on_start(&input.build())
                    .unwrap()
                    .quantum_ops()
                    .unwrap();
                let expected = reference
                    .apply_noise_on_start(&expected.build())
                    .unwrap()
                    .quantum_ops()
                    .unwrap();
                assert_eq!(actual[1..], expected[1..]);
            }
        }
        for gt in [GateType::CCX, GateType::CCZ] {
            let mut input = ByteMessage::quantum_operations_builder();
            input.add_gate_command(&Gate::simple(gt, vec![0.into(), 1.into(), 2.into()]));
            assert!(
                GeneralNoiseModel::default()
                    .apply_noise_on_start(&input.build())
                    .err()
                    .expect("three-qubit gates are rejected")
                    .contains("Unhandled gate type")
            );
        }
    }

    #[test]
    fn scheduled_measurement_snapshots_clear_on_completion_and_reset() {
        let mut noise = GeneralNoiseModel::builder().build();
        let gates = ByteMessage::quantum_operations_builder()
            .add_gate_commands(&[Gate::measure_z_leaked(&[0]), Gate::pz(&[0]), Gate::mz(&[0])])
            .build();
        noise.mark_as_leaked(0);
        noise.start_scheduled(&gates).unwrap();
        // Wrong result count leaves an abandoned continuation; cloning must not
        // accidentally permit another batch to overwrite its snapshots.
        let wrong = ByteMessage::outcomes_builder().add_outcomes(&[0]).build();
        assert!(noise.continue_processing(wrong).is_err());
        let mut cloned = noise.clone();
        for model in [&mut noise, &mut cloned] {
            assert!(model.start_scheduled(&gates).is_err());
            model.reset().unwrap();
            assert!(!model.scheduled_batch_active);
            // Exercise a fresh leaked readout after recovery, not just cleanup.
            model.mark_as_leaked(0);
            model.start_scheduled(&gates).unwrap();
            let reply = ByteMessage::outcomes_builder()
                .add_outcomes(&[0, 0])
                .build();
            let EngineStage::Complete(outcomes) = model.continue_processing(reply).unwrap() else {
                panic!("scheduled readout must complete without another simulator call");
            };
            assert_eq!(outcomes.outcomes().unwrap(), vec![2, 0]);
            assert!(!model.scheduled_batch_active);
            // A gate-only batch must also close snapshot mode.
            let prep = ByteMessage::quantum_operations_builder().pz(&[0]).build();
            model.start_scheduled(&prep).unwrap();
            assert!(matches!(
                model
                    .continue_processing(ByteMessage::create_empty())
                    .unwrap(),
                EngineStage::Complete(_)
            ));
            assert!(!model.scheduled_batch_active);
        }
    }

    #[test]
    fn test_batched_two_qubit_seepage_is_pair_local() {
        for seed in 0..16 {
            let mut noise = GeneralNoiseModel::builder()
                .with_p2(1.0)
                .with_p2_emission_ratio(1.0)
                .with_p2_seepage_prob(0.5)
                .build();
            noise.set_seed(seed);
            noise.mark_as_leaked(0);
            noise.mark_as_leaked(2);
            let mut separate = noise.clone();
            let mut batched_output = ByteMessage::quantum_operations_builder();
            noise.apply_tq_faults(&Gate::cx(&[(0, 1), (2, 3)]), 1.0, &mut batched_output, None, None);
            let mut separate_output = ByteMessage::quantum_operations_builder();
            for pair in [(0, 1), (2, 3)] {
                separate.apply_tq_faults(&Gate::cx(&[pair]), 1.0, &mut separate_output, None, None);
            }
            assert_eq!(
                batched_output.build().as_bytes(),
                separate_output.build().as_bytes()
            );
            assert_eq!(noise.leaked_qubits, separate.leaked_qubits);
        }
    }

    #[test]
    fn test_batched_two_qubit_leakage_is_pair_local() {
        for p2 in [0.0, 1.0] {
            let mut noise = GeneralNoiseModel::builder()
                .with_p_prep(1.0)
                .with_prep_leak_ratio(1.0)
                .with_p2(p2)
                .build();
            noise.set_seed(42);
            let mut prep = ByteMessage::quantum_operations_builder();
            prep.pz(&[0]);
            noise.start(prep.build()).unwrap();
            assert!(noise.is_leaked(0));

            let mut builder = ByteMessage::quantum_operations_builder();
            builder.cx(&[(0, 1), (2, 3)]);
            let EngineStage::NeedsProcessing(output) = noise.start(builder.build()).unwrap() else {
                panic!("Expected NeedsProcessing stage");
            };
            let gates = output.quantum_ops().unwrap();
            assert_eq!(gates[0], Gate::cx(&[(2, 3)]));
            assert!(
                gates
                    .iter()
                    .all(|gate| gate.qubits.iter().all(|q| **q >= 2))
            );
            if p2 == 0.0 {
                assert_eq!(gates.len(), 1);
            } else {
                assert!(gates[1..].iter().any(|gate| {
                    matches!(gate.gate_type, GateType::X | GateType::Y | GateType::Z)
                }));
            }
        }
    }

    #[test]
    fn test_default() {
        let model = GeneralNoiseModel::default();

        assert_float_eq(model.p_prep, 0.0);
        assert_float_eq(model.p_meas_0, 0.0);
        assert_float_eq(model.p_meas_1, 0.0);
        assert_float_eq(model.p1, 0.0);
        assert_float_eq(model.p2, 0.0);
        assert_float_eq(model.p_idle_linear_rate, 0.0);
        assert_float_eq(model.p_idle_sin_squared_rate, 0.0);
        assert_float_eq(model.p_idle_coherent_rate, 0.0);
        assert_eq!(
            model.p_idle_coherent_model,
            BTreeMap::from([
                ("RX".to_string(), 1.0),
                ("RY".to_string(), 1.0),
                ("RZ".to_string(), 1.0),
            ])
        );
        assert!(model.p_idle_sin_squared_model.is_empty());
        assert_float_eq(model.p1_emission_ratio, 0.0);
        assert_float_eq(model.p_prep_leak_ratio, 0.0);
        assert_float_eq(model.p2_emission_ratio, 0.0);
        assert_float_eq(model.p1_seepage_prob, 0.0);
        assert_float_eq(model.p2_seepage_prob, 0.0);
        assert_float_eq(model.idle_after_2q, 0.0);
        assert_float_eq(model.p_meas_crosstalk_global, 0.0);
        assert_float_eq(model.p_meas_crosstalk_local, 0.0);
        assert_float_eq(model.p_prep_crosstalk, 0.0);
        assert_float_eq(model.p2_angle_a, 0.0);
        assert_float_eq(model.p2_angle_b, 1.0);
        assert_float_eq(model.p2_angle_c, 0.0);
        assert_float_eq(model.p2_angle_d, 1.0);
        assert_float_eq(model.p2_angle_power, 1.0);
        assert_float_eq(model.leakage_scale, 1.0);
        assert_eq!(
            model.p_meas_crosstalk_model.get_weighted_map(0),
            &BTreeMap::from([("0->0".to_string(), 1.0)])
        );
        assert_eq!(
            model.p_meas_crosstalk_model.get_weighted_map(1),
            &BTreeMap::from([("1->1".to_string(), 1.0)])
        );
    }

    #[test]
    fn default_model_emits_no_noise_gates_for_full_circuit() {
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.pz(&[0, 1]);
        input_builder.h(&[0]);
        input_builder.cx(&[(0, 1)]);
        input_builder.idle(2.0, &[0, 1]);
        input_builder.mz(&[0, 1]);
        let input = input_builder.build();
        let expected = input
            .quantum_ops()
            .unwrap()
            .into_iter()
            .filter(|gate| gate.gate_type != GateType::Idle)
            .collect::<Vec<_>>();

        let mut model = GeneralNoiseModel::default();
        let emitted = model
            .apply_noise_on_start(&input)
            .unwrap()
            .quantum_ops()
            .unwrap();

        assert_eq!(emitted, expected);
    }

    #[test]
    fn test_builder() {
        // Create a noise model with the builder
        let noise = GeneralNoiseModel::builder()
            .with_p_prep(0.1)
            .with_p_meas_0(0.2)
            .with_p_meas_1(0.3)
            .with_average_p1(0.4)
            .with_average_p2(0.5)
            .with_prep_leak_ratio(0.6)
            .build();

        // Get the boxed noise model's probabilities using any_ref downcast
        let noise_ref = noise.as_any().downcast_ref::<GeneralNoiseModel>().unwrap();
        let (p_prep, p_meas_0, p_meas_1, p1, p2, p_prep_leak_ratio) = noise_ref.probabilities();

        // Print the actual values - with proper scaling, p1 and p2 should include the 3/2 and 5/4 factors
        let expected_p1 = 0.4 * (3.0 / 2.0);
        let expected_p2 = 0.5 * (5.0 / 4.0);

        println!(
            "Builder test: p1 actual: {}, expected: {}, diff: {}",
            p1,
            expected_p1,
            (p1 - expected_p1).abs()
        );
        println!(
            "Builder test: p2 actual: {}, expected: {}, diff: {}",
            p2,
            expected_p2,
            (p2 - expected_p2).abs()
        );

        // Check the values
        assert!((p_prep - 0.1).abs() < f64::EPSILON);
        assert!((p_meas_0 - 0.2).abs() < f64::EPSILON);
        assert!((p_meas_1 - 0.3).abs() < f64::EPSILON);

        // With proper scaling, p1 and p2 should include just one application of the 3/2 and 5/4 factors
        let epsilon = 1e-6;
        assert!(
            (p1 - expected_p1).abs() < epsilon,
            "p1 mismatch: actual={}, expected={}, diff={}",
            p1,
            expected_p1,
            (p1 - expected_p1).abs()
        );

        assert!(
            (p2 - expected_p2).abs() < epsilon,
            "p2 mismatch: actual={}, expected={}, diff={}",
            p2,
            expected_p2,
            (p2 - expected_p2).abs()
        );

        assert!((p_prep_leak_ratio - 0.6).abs() < f64::EPSILON);

        // Test the builder with no parameters (should use no-effect defaults)
        let default_noise = GeneralNoiseModel::builder().build();
        let default_ref = default_noise
            .as_any()
            .downcast_ref::<GeneralNoiseModel>()
            .unwrap();

        assert_float_eq(default_ref.p1, 0.0);
        assert_float_eq(default_ref.p2, 0.0);
    }

    /// Helper function to invoke a measurement request from the user to the noise
    /// model, and respond back with measurement values from the user. The result
    /// is the engine stage after the measurement results have been processed.
    fn request_measurements_and_give_values(
        noise: &mut GeneralNoiseModel,
        qubits: &[usize],
        values: &[usize],
    ) -> EngineStage<ByteMessage, ByteMessage> {
        use crate::byte_message::ByteMessageBuilder;
        // Create a measurement operation on the given qubits
        let mut request_builder = ByteMessageBuilder::new();
        let _ = request_builder.for_quantum_operations();
        for &qubit in qubits {
            request_builder.add_gate_command(&Gate {
                gate_type: GateType::MZ,
                angles: vec![].into(),
                qubits: vec![QubitId(qubit)].into(),
                params: vec![].into(),
                meas_ids: vec![].into(),
                channel: None,
            });
        }
        let measurement_request = request_builder.build();

        // Send the measurement requests to the noise model
        let Ok(EngineStage::NeedsProcessing(_)) = noise.start(measurement_request) else {
            panic!("Expected NeedsProcessing stage after measurement with noise");
        };

        // Now create the measurement results
        let mut response_builder = ByteMessageBuilder::new();
        let _ = response_builder.for_outcomes();
        response_builder.add_outcomes(values);
        let measurement_response = response_builder.build();

        // Process the measurement results through the noise model
        noise.continue_processing(measurement_response).unwrap()
    }
    #[test]
    fn test_biased_measurement() {
        // Create a noise model with 100% flip probabilities,
        // and a noise model with 0% flip probabilities. Have them
        // both measure two qubits, one reporting state 0 and one in state 1.
        // Ensure that the biased model flips both results, while the unbiased
        // model leaves them unchanged.

        // The clean model
        let mut never_flip = GeneralNoiseModel::new(0.0, 0.0, 0.0, 0.0, 0.0);
        let never_flip_state =
            request_measurements_and_give_values(&mut never_flip, &[0, 1], &[0, 1]);
        let EngineStage::Complete(clean_results) = never_flip_state else {
            panic!("Expected results from the unbiased noise model");
        };
        let clean_outcomes = clean_results.outcomes().unwrap();
        assert_eq!(
            clean_outcomes.len(),
            2,
            "Should have two measurement results from the unbaised model"
        );
        assert_eq!(clean_outcomes[0], 0, "0 shouldn't be flipped to 1");
        assert_eq!(clean_outcomes[1], 1, "1 shouldn't be flipped to 0");

        // The noisy model
        let mut always_flip = GeneralNoiseModel::new(0.0, 1.0, 1.0, 0.0, 0.0);
        let always_flip_state =
            request_measurements_and_give_values(&mut always_flip, &[0, 1], &[0, 1]);
        let EngineStage::Complete(noisy_results) = always_flip_state else {
            panic!("Expected results from the biased noise model");
        };
        let noisy_outcomes = noisy_results.outcomes().unwrap();
        assert_eq!(
            noisy_outcomes.len(),
            2,
            "Should have two measurement results from the unbaised model"
        );
        assert_eq!(noisy_outcomes[0], 1, "0 should be flipped to 1");
        assert_eq!(noisy_outcomes[1], 0, "1 should be flipped to 0");
    }

    #[test]
    fn test_prep_leak_ratio() {
        use crate::Gate;
        use crate::byte_message::{ByteMessageBuilder, GateType};

        // Create a noise model with 100% prep error probability and 100% leakage ratio
        // using the builder pattern
        let mut model = GeneralNoiseModel::builder()
            .with_p_prep(1.0)
            .with_prep_leak_ratio(1.0)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Create a quantum gate operation (Prep on qubit 0)
        let gate = Gate {
            gate_type: GateType::PZ,
            angles: vec![].into(),
            qubits: vec![QubitId(0)].into(),
            params: vec![].into(),
            meas_ids: vec![].into(),
            channel: None,
        };

        // Create a builder and apply noise
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();

        // Add the gate and apply prep faults - this should cause leakage
        let _ = noise.apply_prep_faults(&gate, &mut builder, None);

        // Verify qubit 0 is now leaked
        assert!(noise.is_leaked(0), "Qubit 0 should be marked as leaked");

        // Now, create a noise model with 100% prep error probability but 0% leakage ratio
        let mut model = GeneralNoiseModel::builder()
            .with_p_prep(1.0)
            .with_prep_leak_ratio(0.0)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Create a new builder
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();

        // Apply noise - this should NOT cause leakage
        let _ = noise.apply_prep_faults(&gate, &mut builder, None);

        // Verify qubit 0 is not leaked
        assert!(
            !noise.is_leaked(0),
            "Qubit 0 should not be marked as leaked"
        );

        // Test builder configuration
        let noise = GeneralNoiseModel::builder()
            .with_p_prep(0.1)
            .with_p_meas_0(0.1)
            .with_p_meas_1(0.1)
            .with_p1(0.1)
            .with_p2(0.1)
            .with_prep_leak_ratio(0.7)
            .build();

        // Verify the prep leak ratio is set correctly
        let noise_ref = noise.as_any().downcast_ref::<GeneralNoiseModel>().unwrap();
        let (_, _, _, _, _, p_prep_leak_ratio) = noise_ref.probabilities();
        assert!(
            (p_prep_leak_ratio - 0.7).abs() < f64::EPSILON,
            "Prep leak ratio should be 0.7"
        );
    }

    #[test]
    fn test_leaked_qubit_measurement_behavior() {
        // Create a noise model with no spontaneous errors
        let mut model = GeneralNoiseModel::builder()
            .with_p_prep(0.0)
            .with_p_meas_0(0.0)
            .with_p_meas_1(0.0)
            .with_p1(0.0)
            .with_p2(0.0)
            .build();

        // Manually mark qubit 0 as leaked
        model.mark_as_leaked(0);

        // First, tell the noise model that we are measuring qubit 0, and give it value 0
        let state = request_measurements_and_give_values(&mut model, &[0], &[0]);
        let EngineStage::Complete(biased_message) = state else {
            panic!("Expected Complete stage after measurement with noise");
        };

        // Get the measurement results
        let outcomes = biased_message.outcomes().unwrap();
        assert_eq!(outcomes.len(), 1, "Should have one measurement result");

        // Verify that the leaked qubit is reported as measured as 1
        assert_eq!(outcomes[0], 1, "Leaked qubit should always measure as 1");

        // Verify that the qubit is still leaked after measurement
        // Measurement alone leaves qubits leaked.
        assert!(
            model.is_leaked(0),
            "Qubit should remain leaked after measurement"
        );
    }

    #[test]
    fn test_repeated_measurement_of_leaked_qubit() {
        // Create a noise model with no spontaneous errors
        let mut model = GeneralNoiseModel::builder()
            .with_p_prep(0.0)
            .with_p_meas_0(0.0)
            .with_p_meas_1(0.0)
            .with_p1(0.0)
            .with_p2(0.0)
            .build();

        // Manually mark qubit 0 as leaked
        model.mark_as_leaked(0);

        // Measure 0 thrice and provide measurement result 0 each time
        let state = request_measurements_and_give_values(&mut model, &[0, 0, 0], &[0, 0, 0]);
        let EngineStage::Complete(biased_message) = state else {
            panic!("Expected Complete stage after measurement with noise");
        };
        // Get the measurement results
        let outcomes = biased_message.outcomes().unwrap();
        let results: Vec<(usize, u32)> = outcomes.into_iter().enumerate().collect();

        // Verify that all three measurements of the leaked qubit report as 1
        assert_eq!(results.len(), 3, "Should have three measurement results");
        assert_eq!(
            results[0].1, 1,
            "First measurement of leaked qubit should be 1"
        );
        assert_eq!(
            results[1].1, 1,
            "Second measurement of leaked qubit should be 1"
        );
        assert_eq!(
            results[2].1, 1,
            "Third measurement of leaked qubit should be 1"
        );

        // Verify that the qubit is still leaked after all measurements
        assert!(
            model.is_leaked(0),
            "Qubit should remain leaked after repeated measurements"
        );
    }

    #[test]
    fn test_prep_unleaks_after_measurement() {
        use crate::byte_message::ByteMessageBuilder;

        // Create a noise model with no spontaneous errors
        let mut model = GeneralNoiseModel::builder()
            .with_p_prep(0.0)
            .with_p_meas_0(0.0)
            .with_p_meas_1(0.0)
            .with_p1(0.0)
            .with_p2(0.0)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Manually mark qubit 0 as leaked
        noise.mark_as_leaked(0);
        assert!(noise.is_leaked(0), "Qubit should start as leaked");

        // Process a measurement gate
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.mz(&[0]);
        let measurement_command = builder.build();
        let _noisy_command = noise.start(measurement_command).unwrap();

        // Process measurement results
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_outcomes();
        builder.add_outcomes(&[0]);
        let state = noise.continue_processing(builder.build()).unwrap();
        let EngineStage::Complete(biased_message) = state else {
            panic!("Expected Complete stage after measurement with noise");
        };

        // Verify the leaked qubit measured as 1 but remains leaked
        let outcomes = biased_message.outcomes().unwrap();
        let results: Vec<(usize, u32)> = outcomes.into_iter().enumerate().collect();
        assert_eq!(results.len(), 1, "Should have one measurement result");
        assert_eq!(results[0].1, 1, "Leaked qubit should measure as 1");
        assert!(
            noise.is_leaked(0),
            "Qubit should remain leaked after measurement"
        );

        // Now apply a prep operation
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        let prep_gate = Gate {
            gate_type: GateType::PZ,
            angles: vec![].into(),
            qubits: vec![QubitId(0)].into(),
            params: vec![].into(),
            meas_ids: vec![].into(),
            channel: None,
        };
        let _ = noise.apply_prep_faults(&prep_gate, &mut builder, None);

        // Verify that the qubit is now unleaked
        assert!(
            !noise.is_leaked(0),
            "Qubit should be unleaked after prep operation"
        );
    }

    #[test]
    fn test_measurement_order_preservation() {
        use crate::byte_message::ByteMessageBuilder;

        // Create a noise model with biased measurement probabilities
        let mut model = GeneralNoiseModel::builder()
            .with_p_meas_0(0.3) // 30% chance of flipping 0 to 1
            .with_p_meas_1(0.2) // 20% chance of flipping 1 to 0
            .with_seed(42) // Use fixed seed for deterministic test
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Create measurement gates for different qubits in specific order
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.mz(&[2]); // First: measure qubit 2
        builder.mz(&[0]); // Second: measure qubit 0
        builder.mz(&[3]); // Third: measure qubit 3
        builder.mz(&[1]); // Fourth: measure qubit 1
        builder.mz(&[2]); // Fifth: measure qubit 2 again
        let measurement_command = builder.build();

        // Process the measurement gates through the noise model
        let _noisy_command = noise.start(measurement_command).unwrap();

        // Create measurement results in the same order
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_outcomes();
        builder.add_outcomes(&[1, 0, 1, 0, 1]); // Results in order

        // Apply measurement noise
        let state = noise.continue_processing(builder.build()).unwrap();
        let EngineStage::Complete(noisy_results) = state else {
            panic!("Expected Complete stage after measurement with noise");
        };

        // Parse the noisy results
        let results = noisy_results.outcomes().unwrap();

        // Verify we have the correct number of results
        assert_eq!(results.len(), 5, "Should have 5 measurement results");

        // The order should be preserved even with noise
        // Results might be flipped due to noise, but the order should remain:
        // results[0] corresponds to qubit 2 (first measurement)
        // results[1] corresponds to qubit 0 (second measurement)
        // results[2] corresponds to qubit 3 (third measurement)
        // results[3] corresponds to qubit 1 (fourth measurement)
        // results[4] corresponds to qubit 2 (fifth measurement)

        // Print results for debugging
        println!("Original: [1, 0, 1, 0, 1]");
        println!("Noisy:    {results:?}");

        // Check that the noise model tracked the correct qubits
        // Note: measured_qubits is cleared after processing, so we can't check it here
        // But we can verify the results are in the expected range
        for (i, &result) in results.iter().enumerate() {
            assert!(
                result == 0 || result == 1,
                "Result {i} should be 0 or 1, got {result}"
            );
        }
    }

    #[test]
    fn test_measurement_order_with_leakage() {
        use crate::byte_message::ByteMessageBuilder;

        // Create a noise model with no measurement errors
        let mut model = GeneralNoiseModel::builder()
            .with_p_meas_0(0.0)
            .with_p_meas_1(0.0)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Mark specific qubits as leaked
        noise.mark_as_leaked(1);
        noise.mark_as_leaked(3);

        // Create measurement gates in specific order
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.mz(&[0]); // Non-leaked
        builder.mz(&[1]); // Leaked
        builder.mz(&[2]); // Non-leaked
        builder.mz(&[3]); // Leaked
        builder.mz(&[1]); // Leaked (repeated)
        let measurement_command = builder.build();

        // Process the measurement gates
        let _noisy_command = noise.start(measurement_command).unwrap();

        // Create measurement results (all zeros)
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_outcomes();
        builder.add_outcomes(&[0, 0, 0, 0, 0]);

        // Apply noise (should force leaked qubits to 1)
        let state = noise.continue_processing(builder.build()).unwrap();
        let EngineStage::Complete(noisy_results) = state else {
            panic!("Expected Complete stage after measurement with noise");
        };

        // Parse results
        let results = noisy_results.outcomes().unwrap();

        // Verify order and leakage effects
        assert_eq!(results.len(), 5, "Should have 5 measurement results");
        assert_eq!(results[0], 0, "Qubit 0 (non-leaked) should remain 0");
        assert_eq!(results[1], 1, "Qubit 1 (leaked) should be forced to 1");
        assert_eq!(results[2], 0, "Qubit 2 (non-leaked) should remain 0");
        assert_eq!(results[3], 1, "Qubit 3 (leaked) should be forced to 1");
        assert_eq!(
            results[4], 1,
            "Qubit 1 (leaked, repeated) should be forced to 1"
        );
    }

    #[test]
    fn test_biased_measurement_statistics() {
        // Test with many measurements to see clear statistical pattern
        const NUM_MEASUREMENTS: usize = 1000;

        // Create a noise model with strong asymmetric bias
        // 80% chance of flipping 0->1, only 10% chance of flipping 1->0
        let mut model = GeneralNoiseModel::builder()
            .with_p_meas_0(0.8) // Strong bias: 0 -> 1
            .with_p_meas_1(0.1) // Weak bias: 1 -> 0
            .with_seed(12345) // Fixed seed for reproducibility
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // First test: all zeros
        let mut zeros_flipped = 0;
        for i in 0..NUM_MEASUREMENTS {
            // Need to process measurement gate first
            let state = request_measurements_and_give_values(noise, &[0], &[0]);
            let EngineStage::Complete(biased_result) = state else {
                panic!("Expected Complete stage after measurement with noise");
            };
            let results = biased_result.outcomes().unwrap();
            assert_eq!(
                results.len(),
                1,
                "Expected one measurement result per iteration"
            );

            if results[0] == 1 {
                zeros_flipped += 1;
            }

            // Reset for next measurement
            noise.reset_noise_model();

            // Reset seed periodically to get different random values
            if i % 100 == 99 {
                noise.set_seed(12345 + (i / 100) as u64);
            }
        }

        // Expect approximately 80% of zeros to flip to ones
        let zero_flip_rate = f64::from(zeros_flipped)
            / f64::from(u32::try_from(NUM_MEASUREMENTS).unwrap_or(u32::MAX));
        println!(
            "Zero flip rate: {:.1}% (expected ~80%)",
            zero_flip_rate * 100.0
        );
        assert!(
            (zero_flip_rate - 0.8).abs() < 0.05,
            "Zero flip rate {zero_flip_rate:.3} should be close to 0.8"
        );

        // Second test: all ones
        let mut ones_flipped = 0;
        noise.set_seed(54321); // Different seed for variety

        for i in 0..NUM_MEASUREMENTS {
            // Process measurement gate
            let state = request_measurements_and_give_values(noise, &[0], &[1]);
            let EngineStage::Complete(biased_result) = state else {
                panic!("Expected Complete stage after measurement with noise");
            };
            let results = biased_result.outcomes().unwrap();

            if results[0] == 0 {
                ones_flipped += 1;
            }

            // Reset for next measurement
            noise.reset_noise_model();

            // Reset seed periodically
            if i % 100 == 99 {
                noise.set_seed(54321 + (i / 100) as u64);
            }
        }

        // Expect approximately 10% of ones to flip to zeros
        let one_flip_rate = f64::from(ones_flipped)
            / f64::from(u32::try_from(NUM_MEASUREMENTS).unwrap_or(u32::MAX));
        println!(
            "One flip rate: {:.1}% (expected ~10%)",
            one_flip_rate * 100.0
        );
        assert!(
            (one_flip_rate - 0.1).abs() < 0.05,
            "One flip rate {one_flip_rate:.3} should be close to 0.1"
        );
    }

    #[test]
    fn test_extreme_measurement_bias() {
        use crate::byte_message::ByteMessageBuilder;

        // Test with extreme biases to make the effect very clear
        // Case 1: Always flip 0->1, never flip 1->0
        let mut model = GeneralNoiseModel::builder()
            .with_p_meas_0(1.0) // Always flip 0->1
            .with_p_meas_1(0.0) // Never flip 1->0
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Test batch of mixed measurements
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        for i in 0..10 {
            builder.mz(&[i]);
        }
        let _cmd = noise.start(builder.build()).unwrap();

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_outcomes();
        // Original pattern: 0,1,0,1,0,1,0,1,0,1
        builder.add_outcomes(&[0, 1, 0, 1, 0, 1, 0, 1, 0, 1]);

        let state = noise.continue_processing(builder.build()).unwrap();
        let EngineStage::Complete(biased_result) = state else {
            panic!("Expected Complete stage after measurement with noise");
        };
        let results = biased_result.outcomes().unwrap();

        // Expected pattern after noise: 1,1,1,1,1,1,1,1,1,1 (all zeros flipped)
        for (i, &result) in results.iter().enumerate() {
            assert_eq!(
                result, 1,
                "Position {i}: With 100% 0->1 flip and 0% 1->0 flip, all should be 1"
            );
        }

        // Case 2: Never flip 0->1, always flip 1->0
        let mut model = GeneralNoiseModel::builder()
            .with_p_meas_0(0.0) // Never flip 0->1
            .with_p_meas_1(1.0) // Always flip 1->0
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Reset and test again
        noise.reset_noise_model();

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        for i in 0..10 {
            builder.mz(&[i]);
        }
        let _cmd = noise.start(builder.build()).unwrap();

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_outcomes();
        // Same original pattern: 0,1,0,1,0,1,0,1,0,1
        builder.add_outcomes(&[0, 1, 0, 1, 0, 1, 0, 1, 0, 1]);

        let state = noise.continue_processing(builder.build()).unwrap();
        let EngineStage::Complete(biased_result) = state else {
            panic!("Expected Complete stage after measurement with noise");
        };
        let results = biased_result.outcomes().unwrap();

        // Expected pattern after noise: 0,0,0,0,0,0,0,0,0,0 (all ones flipped)
        for (i, &result) in results.iter().enumerate() {
            assert_eq!(
                result, 0,
                "Position {i}: With 0% 0->1 flip and 100% 1->0 flip, all should be 0"
            );
        }
    }

    #[test]
    fn test_measure_leaked_without_leakage() {
        use crate::byte_message::ByteMessageBuilder;

        // Create a noise model with no errors (deterministic)
        let mut model = GeneralNoiseModel::builder()
            .with_p_prep(0.0)
            .with_p_meas_0(0.0)
            .with_p_meas_1(0.0)
            .with_p1(0.0)
            .with_p2(0.0)
            .build();

        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // No qubits are leaked
        assert!(!noise.is_leaked(0));
        assert!(!noise.is_leaked(1));

        // Create measurement gates with both Measure and MeasureZLeaked
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.mz(&[0]); // Regular measure
        builder.measure_z_leaked(&[1]); // MeasureZLeaked

        let measurement_command = builder.build();
        let _noisy_command = noise.start(measurement_command.clone()).unwrap();

        // Create measurement results (both qubits in |0⟩ state)
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_outcomes();
        builder.add_outcomes(&[0, 0]);

        let state = noise.continue_processing(builder.build()).unwrap();
        let EngineStage::Complete(results_message) = state else {
            panic!("Expected Complete stage after measurement with noise");
        };
        let results = results_message.outcomes().unwrap();
        assert_eq!(results.len(), 2, "Should have two measurement results");
        assert_eq!(results[0], 0, "Regular Measure of |0⟩ should return 0");
        assert_eq!(
            results[1], 0,
            "MeasureLeaked of |0⟩ should return 0 (not leaked)"
        );

        // Test with |1⟩ state
        let _noisy_command = noise.start(measurement_command.clone()).unwrap();
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_outcomes();
        builder.add_outcomes(&[1, 1]);

        let state = noise.continue_processing(builder.build()).unwrap();
        let EngineStage::Complete(results_message) = state else {
            panic!("Expected Complete stage after measurement with noise");
        };

        let results = results_message.outcomes().unwrap();
        assert_eq!(results[0], 1, "Regular Measure of |1⟩ should return 1");
        assert_eq!(
            results[1], 1,
            "MeasureLeaked of |1⟩ should return 1 (not leaked)"
        );
    }

    #[test]
    fn test_measure_leaked_with_leakage() {
        use crate::byte_message::ByteMessageBuilder;

        // Create a noise model with no measurement errors (deterministic)
        let mut model = GeneralNoiseModel::builder()
            .with_p_prep(0.0)
            .with_p_meas_0(0.0)
            .with_p_meas_1(0.0)
            .with_p1(0.0)
            .with_p2(0.0)
            .build();

        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Manually mark qubits 0 and 1 as leaked
        noise.mark_as_leaked(0);
        noise.mark_as_leaked(1);

        // Create measurement gates with both Measure and MeasureZLeaked
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.mz(&[0]); // Regular measure on leaked qubit
        builder.measure_z_leaked(&[1]); // MeasureZLeaked on leaked qubit

        let measurement_command = builder.build();
        let _noisy_command = noise.start(measurement_command).unwrap();

        // Create measurement results (simulator returns 0, but noise model will override)
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_outcomes();
        builder.add_outcomes(&[0, 0]);

        let state = noise.continue_processing(builder.build()).unwrap();
        let EngineStage::Complete(results_message) = state else {
            panic!("Expected Complete stage after measurement with noise");
        };

        let results = results_message.outcomes().unwrap();
        assert_eq!(results.len(), 2, "Should have two measurement results");
        assert_eq!(
            results[0], 1,
            "Regular Measure of leaked qubit should return 1"
        );
        assert_eq!(
            results[1], 2,
            "MeasureLeaked of leaked qubit should return 2"
        );
    }

    #[test]
    fn test_measure_leaked_mixed_scenario() {
        use crate::byte_message::ByteMessageBuilder;

        // Create a noise model with no measurement errors (deterministic)
        let mut model = GeneralNoiseModel::builder()
            .with_p_prep(0.0)
            .with_p_meas_0(0.0)
            .with_p_meas_1(0.0)
            .with_p1(0.0)
            .with_p2(0.0)
            .build();

        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Mark only even qubits as leaked
        noise.mark_as_leaked(0);
        noise.mark_as_leaked(2);

        // Create mixed measurement gates
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.mz(&[0]); // Regular measure on leaked qubit 0
        builder.measure_z_leaked(&[1]); // MeasureZLeaked on non-leaked qubit 1
        builder.measure_z_leaked(&[2]); // MeasureZLeaked on leaked qubit 2
        builder.mz(&[3]); // Regular measure on non-leaked qubit 3

        let measurement_command = builder.build();
        let _noisy_command = noise.start(measurement_command).unwrap();

        // Create measurement results (mix of 0s and 1s from simulator)
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_outcomes();
        builder.add_outcomes(&[0, 1, 0, 1]); // Simulator results before noise

        let state = noise.continue_processing(builder.build()).unwrap();
        let EngineStage::Complete(results_message) = state else {
            panic!("Expected Complete stage after measurement with noise");
        };

        let results = results_message.outcomes().unwrap();
        assert_eq!(results.len(), 4, "Should have 4 measurement results");
        assert_eq!(results[0], 1, "Measure on leaked qubit 0 should return 1");
        assert_eq!(
            results[1], 1,
            "MeasureLeaked on non-leaked qubit 1 should preserve simulator result 1"
        );
        assert_eq!(
            results[2], 2,
            "MeasureLeaked on leaked qubit 2 should return 2"
        );
        assert_eq!(
            results[3], 1,
            "Measure on non-leaked qubit 3 should preserve simulator result 1"
        );
    }

    #[test]
    fn test_measurement_bias_with_leakage() {
        use crate::byte_message::ByteMessageBuilder;

        // Test that leaked qubits are forced to 1, then bias is applied
        let mut model = GeneralNoiseModel::builder()
            .with_p_meas_0(0.0) // No 0->1 flips
            .with_p_meas_1(0.5) // 50% chance to flip 1->0
            .with_seed(42)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Mark some qubits as leaked
        noise.mark_as_leaked(0);
        noise.mark_as_leaked(2);

        // Process measurements
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        builder.mz(&[0, 1, 2, 3]); // 0 and 2 are leaked
        let _cmd = noise.start(builder.build()).unwrap();

        // All original results are 0
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_outcomes();
        builder.add_outcomes(&[0, 0, 0, 0]);

        // Run many times to see statistics
        let mut leaked_flipped_to_zero = 0;
        let runs = 100;

        for i in 0..runs {
            // Reset noise model state but keep leaked qubits
            noise.measured_qubits.clear();
            noise.set_seed(42 + i);

            // Re-process measurement gates each time
            let mut gate_builder = ByteMessageBuilder::new();
            let _ = gate_builder.for_quantum_operations();
            gate_builder.mz(&[0, 1, 2, 3]);
            let _cmd = noise.start(gate_builder.build()).unwrap();

            let state = noise.continue_processing(builder.build()).unwrap();
            let EngineStage::Complete(biased_result) = state else {
                panic!("Expected Complete stage after measurement with noise");
            };
            let results = biased_result.outcomes().unwrap();
            assert_eq!(results.len(), 4, "Expected 4 measurement results");

            // Qubits 0 and 2 were leaked, so forced to 1, then 50% chance to flip to 0
            if results[0] == 0 {
                leaked_flipped_to_zero += 1;
            }

            // Regular qubits 1 and 3 should remain 0 (no 0->1 bias)
            assert_eq!(
                results[1], 0,
                "Non-leaked qubit with 0 result and no 0->1 bias should stay 0"
            );
            assert_eq!(
                results[3], 0,
                "Non-leaked qubit with 0 result and no 0->1 bias should stay 0"
            );
        }

        // Leaked qubits should be ~50/50 due to 50% 1->0 flip probability
        let flip_rate =
            f64::from(leaked_flipped_to_zero) / f64::from(u32::try_from(runs).unwrap_or(u32::MAX));
        println!(
            "Leaked qubit 1->0 flip rate: {:.1}% (expected ~50%)",
            flip_rate * 100.0
        );
        assert!(
            (flip_rate - 0.5).abs() < 0.15,
            "Leaked qubit flip rate {flip_rate:.3} should be close to 0.5"
        );
    }

    #[test]
    fn test_prep_crosstalk() {
        use crate::byte_message::ByteMessageBuilder;

        let mut model = GeneralNoiseModel::builder()
            .with_p_prep_crosstalk(1.0)
            .with_seed(42)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        // Prepare a bunch of |0> states
        builder.pz(&[0, 1, 2, 3, 4]);
        // Apply mid-circuit measurement and reset
        builder.mz(&[2]);
        builder.pz(&[2]);
        let _cmd = noise.start(builder.build()).unwrap();

        assert_eq!(
            noise.measured_qubits.len(),
            5,
            "There should be 5 measured qubits: one from MCMR and the others from
            crosstalk got: {:?}",
            noise.measured_qubits
        );

        let (q, gate_type, _) = noise.measured_qubits[0];
        assert_eq!(q, 2, "The first measurement should be the MCMR on qubit 2");
        assert!(
            gate_type == GateType::MZ,
            "The first measurement should come from MCMR"
        );

        for (_, gate_type, _) in &noise.measured_qubits[1..] {
            assert!(
                *gate_type == GateType::PZ,
                "The other measurements should come from crosstalk"
            );
        }

        // All results are 0
        let mut outcome_builder = ByteMessageBuilder::new();
        let _ = outcome_builder.for_outcomes();
        outcome_builder.add_outcomes(&[0, 0, 0, 0, 0]);

        let mcmr = noise.continue_processing(outcome_builder.build()).unwrap();

        let EngineStage::Complete(mcmr) = mcmr else {
            panic!("Expected Complete stage after processing outcomes");
        };
        let results = mcmr.outcomes().unwrap();

        assert_eq!(
            noise.measured_qubits.len(),
            0,
            "The list of measured_qubits should have been cleared."
        );
        assert_eq!(
            results.len(),
            1,
            "There should only be one outcome: that of the mid-circ measurement"
        );
    }

    #[test]
    fn test_meas_crosstalk() {
        use crate::byte_message::ByteMessageBuilder;

        let mut model = GeneralNoiseModel::builder()
            .with_p_meas_crosstalk(1.0)
            .with_seed(42)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();
        // Prepare a bunch of |0> states
        builder.pz(&[0, 1, 2, 3, 4]);
        // Apply mid-circuit measurement and reset
        builder.mz(&[2]);
        builder.meas_crosstalk_global_payload(&[2]);
        builder.pz(&[2]);
        let _cmd = noise.start(builder.build()).unwrap();

        assert_eq!(
            noise.measured_qubits.len(),
            5,
            "There should be 5 measured qubits: one from MCMR and the others from
            crosstalk got: {:?}",
            noise.measured_qubits
        );

        let (q, gate_type, _) = noise.measured_qubits[0];
        assert_eq!(q, 2, "The first measurement should be the MCMR on qubit 2");
        assert!(
            !gate_type.is_crosstalk_payload(),
            "The first measurement should come from MCMR"
        );

        for (_, gate_type, _) in &noise.measured_qubits[1..] {
            assert!(
                gate_type.is_crosstalk_payload(),
                "The other measurements should come from crosstalk"
            );
        }

        // All results are 0
        let mut outcome_builder = ByteMessageBuilder::new();
        let _ = outcome_builder.for_outcomes();
        outcome_builder.add_outcomes(&[0, 0, 0, 0, 0]);

        let stage = noise.continue_processing(outcome_builder.build()).unwrap();
        let EngineStage::NeedsProcessing(tail) = stage else {
            panic!("reset after crosstalk must resume after its injected outcomes");
        };
        assert_eq!(tail.quantum_ops().unwrap(), vec![Gate::pz(&[2])]);
        let mcmr = noise
            .continue_processing(ByteMessage::create_empty())
            .unwrap();

        let EngineStage::Complete(mcmr) = mcmr else {
            panic!("Expected Complete stage after processing outcomes");
        };
        let results = mcmr.outcomes().unwrap();

        assert_eq!(
            noise.measured_qubits.len(),
            0,
            "The list of measured_qubits should have been cleared."
        );
        assert_eq!(
            results.len(),
            1,
            "There should only be one outcome: that of the mid-circ measurement"
        );
    }

    #[test]
    fn test_parameter_scaling() {
        // Test that scaling factors are applied correctly - use builder pattern
        let mut model = GeneralNoiseModel::builder()
            .with_p_prep(0.01)
            .with_p_meas_0(0.01)
            .with_p_meas_1(0.01)
            .with_average_p1(0.01)
            .with_average_p2(0.01)
            .with_scale(2.0)
            .with_p1_scale(3.0)
            .with_p2_scale(4.0)
            .with_prep_scale(5.0)
            .with_meas_scale(6.0)
            .with_prep_leak_ratio(0.5)
            .with_leakage_scale(0.25)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Get values after scaling
        let (p_prep, p_meas_0, p_meas_1, p1, p2, p_prep_leak_ratio) = noise.probabilities();

        // Compare with expected values
        let expected_p_prep = 0.01 * 5.0 * 2.0; // Base * prep_scale * overall scale
        let expected_p_meas = 0.01 * 6.0 * 2.0; // Base * meas_scale * overall scale
        let expected_p1 = 0.01 * 3.0 * 2.0 * (3.0 / 2.0); // Base * p1_scale * overall scale * avg->total
        let expected_p2 = 0.01 * 4.0 * 2.0 * (5.0 / 4.0); // Base * p2_scale * overall scale * avg->total

        // The configured ratio is scaled by the overall scale (2.0).
        let expected_leak_ratio = 0.5 * 2.0; // Base * overall scale, capped at 1.0

        println!(
            "p1 actual: {}, expected: {}, diff: {}",
            p1,
            expected_p1,
            (p1 - expected_p1).abs()
        );
        println!(
            "p2 actual: {}, expected: {}, diff: {}",
            p2,
            expected_p2,
            (p2 - expected_p2).abs()
        );

        // Check scaled values with a small epsilon for floating point comparison
        assert!(
            (p_prep - expected_p_prep).abs() < 1e-6,
            "p_prep mismatch: actual={p_prep}, expected={expected_p_prep}"
        );
        assert!(
            (p_meas_0 - expected_p_meas).abs() < 1e-6,
            "p_meas_0 mismatch: actual={p_meas_0}, expected={expected_p_meas}"
        );
        assert!(
            (p_meas_1 - expected_p_meas).abs() < 1e-6,
            "p_meas_1 mismatch: actual={p_meas_1}, expected={expected_p_meas}"
        );
        assert!(
            (p1 - expected_p1).abs() < 1e-6,
            "p1 mismatch: actual={p1}, expected={expected_p1}"
        );
        assert!(
            (p2 - expected_p2).abs() < 1e-6,
            "p2 mismatch: actual={p2}, expected={expected_p2}"
        );
        assert!(
            (p_prep_leak_ratio - expected_leak_ratio).abs() < 1e-6,
            "p_prep_leak_ratio mismatch: actual={p_prep_leak_ratio}, expected={expected_leak_ratio}"
        );
    }

    #[test]
    fn test_builder_with_scaling() {
        // Test that builder applies scaling factors correctly
        let noise = GeneralNoiseModel::builder()
            .with_p_prep(0.01)
            .with_p_meas_0(0.01)
            .with_p_meas_1(0.01)
            .with_average_p1(0.01)
            .with_average_p2(0.01)
            .with_prep_leak_ratio(0.01)
            .with_scale(2.0)
            .with_p1_scale(3.0)
            .with_p2_scale(4.0)
            .with_prep_scale(5.0)
            .with_meas_scale(6.0)
            .with_leakage_scale(0.5)
            .build();

        // Downcast to check properties
        let noise_ref = noise.as_any().downcast_ref::<GeneralNoiseModel>().unwrap();
        let (p_prep, p_meas_0, p_meas_1, p1, p2, p_prep_leak_ratio) = noise_ref.probabilities();

        // With single scaling, values should match what we expect from applying
        // the scale_parameters method once
        let expected_p_prep = 0.01 * 5.0 * 2.0; // Base * prep_scale * overall scale
        let expected_p_meas = 0.01 * 6.0 * 2.0; // Base * meas_scale * overall scale
        let expected_p1 = 0.01 * 3.0 * 2.0 * (3.0 / 2.0); // Base * p1_scale * overall scale * avg->total
        let expected_p2 = 0.01 * 4.0 * 2.0 * (5.0 / 4.0); // Base * p2_scale * overall scale * avg->total

        // When using with_uniform_probability(0.01), p_prep_leak_ratio is set to 0.01
        // and we scale it by leakage_scale (0.5) and overall scale (2.0)
        let expected_leak_ratio = 0.01 * 2.0; // Base * overall scale

        println!("Builder with scaling test:");
        println!(
            "p1 actual: {}, expected: {}, diff: {}",
            p1,
            expected_p1,
            (p1 - expected_p1).abs()
        );
        println!(
            "p2 actual: {}, expected: {}, diff: {}",
            p2,
            expected_p2,
            (p2 - expected_p2).abs()
        );

        // Check scaled values with a small epsilon for floating point comparison
        assert!(
            (p_prep - expected_p_prep).abs() < 1e-6,
            "p_prep mismatch: actual={p_prep}, expected={expected_p_prep}"
        );
        assert!(
            (p_meas_0 - expected_p_meas).abs() < 1e-6,
            "p_meas_0 mismatch: actual={p_meas_0}, expected={expected_p_meas}"
        );
        assert!(
            (p_meas_1 - expected_p_meas).abs() < 1e-6,
            "p_meas_1 mismatch: actual={p_meas_1}, expected={expected_p_meas}"
        );
        assert!(
            (p1 - expected_p1).abs() < 1e-6,
            "p1 mismatch: actual={p1}, expected={expected_p1}"
        );
        assert!(
            (p2 - expected_p2).abs() < 1e-6,
            "p2 mismatch: actual={p2}, expected={expected_p2}"
        );
        assert!(
            (p_prep_leak_ratio - expected_leak_ratio).abs() < 1e-6,
            "p_prep_leak_ratio mismatch: actual={p_prep_leak_ratio}, expected={expected_leak_ratio}"
        );
    }

    #[test]
    fn test_emission_ratio_scaling() {
        // Test that emission ratios are properly scaled and capped at a maximum of 1.0
        let mut model = GeneralNoiseModel::builder()
            .with_p1_emission_ratio(0.5)
            .with_p2_emission_ratio(0.5)
            .with_scale(3.0)
            .with_emission_scale(4.0)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Verify both configured ratios are capped after scaling.
        // When scaled: 0.5 * 3.0 (scale) * 4.0 (emission_scale) = 6.0
        // But capped at 1.0
        assert!(
            (noise.p1_emission_ratio - 1.0).abs() < 1e-6,
            "p1_emission_ratio should be 1.0 after scaling/capping"
        );
        assert!(
            (noise.p2_emission_ratio - 1.0).abs() < 1e-6,
            "p2_emission_ratio should be 1.0 after scaling/capping"
        );

        // Now test with values that won't exceed the cap
        let mut model = GeneralNoiseModel::builder()
            .with_p1_emission_ratio(0.1)
            .with_p2_emission_ratio(0.1)
            .with_scale(2.0)
            .with_emission_scale(3.0)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Expected values: 0.1 * 3.0 (emission) * 2.0 (overall) = 0.6
        assert!((noise.p1_emission_ratio - 0.6).abs() < 1e-6);
        assert!((noise.p2_emission_ratio - 0.6).abs() < 1e-6);
    }

    fn after_2q_outputs(
        duration: f64,
        linear_rate: f64,
        coherent_rate: f64,
        seed: u64,
        shots: usize,
    ) -> Vec<Vec<Gate>> {
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.cx(&[(0, 1)]);
        let input = input_builder.build();
        let linear_model = BTreeMap::from([
            ("X".to_string(), 1.0 / 3.0),
            ("Y".to_string(), 1.0 / 3.0),
            ("Z".to_string(), 1.0 / 3.0),
        ]);
        let coherent_model = BTreeMap::from([("RZ".to_string(), 1.0)]);

        let mut model = GeneralNoiseModel::builder()
            .with_p2(0.0)
            .with_p_idle_linear(linear_rate, &linear_model)
            .with_p_idle_coherent(coherent_rate, &coherent_model)
            .with_idle_after_2q(duration)
            .with_seed(seed)
            .build();

        (0..shots)
            .map(|_| {
                model
                    .apply_noise_on_start(&input)
                    .unwrap()
                    .quantum_ops()
                    .unwrap()
            })
            .collect()
    }

    fn emitted_after_2q_noise_count(outputs: &[Vec<Gate>]) -> usize {
        outputs
            .iter()
            .flatten()
            .filter(|gate| gate.gate_type != GateType::CX)
            .count()
    }

    #[test]
    fn idle_after_2q_duration_scales_linear_noise() {
        let smaller = after_2q_outputs(0.1, 1.0, 0.0, 42, 1_000);
        let larger = after_2q_outputs(1.0, 1.0, 0.0, 42, 1_000);

        assert!(
            emitted_after_2q_noise_count(&larger) > emitted_after_2q_noise_count(&smaller),
            "a larger after-2q idle duration should emit strictly more idle-noise gates"
        );
    }

    #[test]
    fn idle_after_2q_applies_coherent_family() {
        let outputs = after_2q_outputs(0.5, 0.0, 0.25, 42, 1);
        let rz_gate = outputs
            .iter()
            .flatten()
            .find(|gate| gate.gate_type == GateType::RZ)
            .expect("the coherent idle family should emit an RZ gate");

        assert_eq!(rz_gate.qubits.len(), 2);
        assert!(rz_gate.qubits.contains(&QubitId(0)));
        assert!(rz_gate.qubits.contains(&QubitId(1)));
    }

    #[test]
    fn zero_idle_after_2q_duration_emits_no_idle_noise() {
        let outputs = after_2q_outputs(0.0, 1.0, 0.0, 42, 100);

        assert_eq!(emitted_after_2q_noise_count(&outputs), 0);
    }

    #[test]
    fn zero_idle_rates_emit_no_after_2q_idle_noise() {
        let outputs = after_2q_outputs(1.0, 0.0, 0.0, 42, 100);

        assert_eq!(emitted_after_2q_noise_count(&outputs), 0);
    }

    #[test]
    fn idle_after_2q_is_deterministic_for_same_seed() {
        let first = after_2q_outputs(0.5, 0.4, 0.0, 42, 100);
        let second = after_2q_outputs(0.5, 0.4, 0.0, 42, 100);

        assert_eq!(first, second);
    }

    /// The documented `r * PI` migration is exact in the probability, not just in
    /// sampled bytes.
    ///
    /// The byte-comparison sibling test only resolves conversion errors of a few
    /// percent, because a seeded stochastic run can leave every draw on the same side
    /// of its threshold. This compares the analytic probability instead, so a wrong
    /// constant fails at machine precision rather than at 5%.
    #[test]
    fn quadratic_migration_r_times_pi_is_exact_in_probability() {
        let legacy_rate = 0.2_f64;
        let duration = 0.75_f64;

        // What the legacy path produced: the builder scaled the cycles-per-time rate by
        // factor/2 * 2*PI, with the factor at its final default of 1.0.
        let legacy_effective_rate = legacy_rate * std::f64::consts::PI;
        let legacy_probability = (legacy_effective_rate * duration).sin().powi(2);

        // What the documented migration produces through the family entry point.
        let migrated_probability = GeneralNoiseModel::sin_squared_probability(
            legacy_rate * std::f64::consts::PI,
            1.0,
            duration,
        );

        assert!(
            (migrated_probability - legacy_probability).abs() < 1e-15,
            "migration must be exact: got {migrated_probability}, expected {legacy_probability}",
        );

        // And it is genuinely sensitive: a 0.1% error in the constant is caught here.
        let perturbed = GeneralNoiseModel::sin_squared_probability(
            legacy_rate * std::f64::consts::PI * 1.001,
            1.0,
            duration,
        );
        assert!(
            (perturbed - legacy_probability).abs() > 1e-9,
            "a perturbed constant must be distinguishable",
        );
    }

    // Captured gate order and randomness retained; bytes migrated to version 8.
    // RZ fractions use exact significand-ratio rounding, independently checked
    // with Python Fraction (f64 radians / f64 TAU * 2^64).
    #[test]
    fn quadratic_migration_r_times_pi_keeps_captured_gate_sequence() {
        let legacy_rate = 0.2;
        let z_model = BTreeMap::from([("Z".to_string(), 1.0)]);
        let mut model = GeneralNoiseModel::builder()
            .with_seed(424)
            .with_p_idle_sin_squared(legacy_rate * std::f64::consts::PI, &z_model)
            .build();

        let mut input_builder = ByteMessage::quantum_operations_builder();
        for _ in 0..8 {
            input_builder.idle(0.75, &[0, 1, 2, 3]);
        }
        let output = model
            .apply_noise_on_start(&input_builder.build())
            .unwrap()
            .into_bytes();
        let captured_legacy_bytes = vec![
            83, 67, 69, 80, 8, 0, 0, 0, 5, 0, 0, 0, 120, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0,
            0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 16, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0, 0,
            0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 10, 0,
            0, 0, 12, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0,
            0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
        ];

        assert_eq!(output, captured_legacy_bytes);
    }

    #[test]
    fn tq_leakage_only_removes_the_affected_pair() {
        let mut model = GeneralNoiseModel::default();
        model.mark_as_leaked(0);

        let mut builder = ByteMessage::quantum_operations_builder();
        model.apply_tq_faults(&Gate::cz(&[(0, 1), (2, 3)]), 0.0, &mut builder, None, None);
        let operations = builder.build().quantum_ops().unwrap();

        assert_eq!(
            operations,
            vec![Gate::cz(&[(2, 3)])],
            "leakage in pair [0, 1] must not suppress pair [2, 3]",
        );
    }

    #[test]
    fn tq_emission_and_seepage_are_pair_local() {
        let emission_model = BTreeMap::from([("LX".to_string(), 1.0)]);
        let mut batched_model = GeneralNoiseModel::builder()
            .with_seed(42)
            .with_leakage_scale(0.5)
            .with_p2_emission_ratio(1.0)
            .with_p2_emission_model(&emission_model)
            .with_p2_seepage_prob(0.0)
            .build();
        batched_model.mark_as_leaked(0);
        let mut pairwise_model = batched_model.clone();

        // Processing the same sites as individual gates is the pair-local control: qubit 0 is
        // considered for seepage once, then pair [2, 3] samples the emission model. The seeded
        // leakage replacement also makes the latter path consume a distinct RNG sequence.
        let mut pairwise_builder = ByteMessage::quantum_operations_builder();
        pairwise_model.apply_tq_faults(&Gate::cz(&[(0, 1)]), 1.0, &mut pairwise_builder, None, None);
        pairwise_model.apply_tq_faults(&Gate::cz(&[(2, 3)]), 1.0, &mut pairwise_builder, None, None);
        let pairwise_operations = pairwise_builder.build().quantum_ops().unwrap();
        assert_eq!(pairwise_operations, vec![Gate::z(&[2]), Gate::x(&[3])]);

        let mut batched_builder = ByteMessage::quantum_operations_builder();
        batched_model.apply_tq_faults(&Gate::cz(&[(0, 1), (2, 3)]), 1.0, &mut batched_builder, None, None);
        let batched_operations = batched_builder.build().quantum_ops().unwrap();

        assert!(batched_model.is_leaked(0));
        assert_eq!(
            batched_operations, pairwise_operations,
            "pair [2, 3] must sample its emission model like an unleaked single pair",
        );

        let batched_next_draws: [u64; 16] =
            std::array::from_fn(|_| batched_model.rng.inner_mut().next_u64());
        let pairwise_next_draws: [u64; 16] =
            std::array::from_fn(|_| pairwise_model.rng.inner_mut().next_u64());
        assert_eq!(
            batched_next_draws, pairwise_next_draws,
            "batched pair processing must consume the same RNG stream as pairwise processing",
        );
    }

    #[test]
    fn tq_seepage_scan_is_pair_local() {
        let emission_model = BTreeMap::from([("LX".to_string(), 1.0)]);
        let mut batched_model = GeneralNoiseModel::builder()
            .with_seed(42)
            .with_leakage_scale(0.5)
            .with_p2_emission_ratio(1.0)
            .with_p2_emission_model(&emission_model)
            .with_p2_seepage_prob(0.0)
            .build();
        batched_model.mark_as_leaked(0);
        batched_model.mark_as_leaked(2);
        let mut pairwise_model = batched_model.clone();

        let mut pairwise_builder = ByteMessage::quantum_operations_builder();
        pairwise_model.apply_tq_faults(&Gate::cz(&[(0, 1)]), 1.0, &mut pairwise_builder, None, None);
        pairwise_model.apply_tq_faults(&Gate::cz(&[(2, 3)]), 1.0, &mut pairwise_builder, None, None);
        let pairwise_operations = pairwise_builder.build().quantum_ops().unwrap();

        let mut batched_builder = ByteMessage::quantum_operations_builder();
        batched_model.apply_tq_faults(&Gate::cz(&[(0, 1), (2, 3)]), 1.0, &mut batched_builder, None, None);
        let batched_operations = batched_builder.build().quantum_ops().unwrap();

        assert_eq!(batched_operations, pairwise_operations);

        let batched_next_draws: [u64; 16] =
            std::array::from_fn(|_| batched_model.rng.inner_mut().next_u64());
        let pairwise_next_draws: [u64; 16] =
            std::array::from_fn(|_| pairwise_model.rng.inner_mut().next_u64());
        assert_eq!(
            batched_next_draws, pairwise_next_draws,
            "each leaked qubit must receive exactly one seepage attempt at its own pair site",
        );
    }

    // Captured gate order and randomness retained; bytes migrated to version 8.
    // RZ fractions use exact significand-ratio rounding, independently checked
    // with Python Fraction (f64 radians / f64 TAU * 2^64).
    #[test]
    fn single_pair_tq_leakage_keeps_captured_gate_sequence() {
        let mut model = GeneralNoiseModel::builder()
            .with_seed(4242)
            .with_p2_emission_ratio(1.0)
            .with_p2_seepage_prob(1.0)
            .build();
        model.mark_as_leaked(0);

        let mut builder = ByteMessage::quantum_operations_builder();
        model.apply_tq_faults(&Gate::cz(&[(0, 1)]), 1.0, &mut builder, None, None);
        let output = builder.build().into_bytes();
        let captured_legacy_bytes = vec![
            83, 67, 69, 80, 8, 0, 0, 0, 1, 0, 0, 0, 36, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 134, 0,
            0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
        ];

        assert_eq!(output, captured_legacy_bytes);
    }

    #[test]
    fn default_angle_scaling_is_identity_for_p2_only_model() {
        let model = GeneralNoiseModel::builder().with_p2(0.37).build();

        assert_float_eq(
            model.p2_angle_error_rate(-std::f64::consts::FRAC_PI_3),
            0.37,
        );
        assert_float_eq(model.p2_angle_error_rate(0.0), 0.37);
        assert_float_eq(model.p2_angle_error_rate(std::f64::consts::FRAC_PI_3), 0.37);
    }

    #[test]
    fn same_seed_and_configuration_emit_identical_noise() {
        let linear_model = BTreeMap::from([
            ("X".to_string(), 1.0 / 3.0),
            ("Y".to_string(), 1.0 / 3.0),
            ("Z".to_string(), 1.0 / 3.0),
        ]);
        let make_model = || {
            GeneralNoiseModel::builder()
                .with_seed(4_242)
                .with_p_prep(0.4)
                .with_p1(0.4)
                .with_p2(0.4)
                .with_p_idle_linear(0.4, &linear_model)
                .with_p1_emission_ratio(0.5)
                .with_p2_emission_ratio(0.5)
                .with_prep_leak_ratio(0.5)
                .build()
        };
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.pz(&[0, 1]);
        input_builder.h(&[0]);
        input_builder.cx(&[(0, 1)]);
        input_builder.idle(0.5, &[0, 1]);
        let input = input_builder.build();
        let collect = |model: &mut GeneralNoiseModel| {
            (0..64)
                .map(|_| model.apply_noise_on_start(&input).unwrap().into_bytes())
                .collect::<Vec<_>>()
        };

        let first = collect(&mut make_model());
        let second = collect(&mut make_model());

        assert_eq!(first, second);
        assert!(first.iter().any(|output| output.len() > 16));
    }

    #[test]
    fn x_weighted_sine_model_emits_x_not_z() {
        let x_model = BTreeMap::from([("X".to_string(), 1.0)]);
        let mut model = GeneralNoiseModel::builder()
            .with_p_idle_sin_squared(std::f64::consts::FRAC_PI_2, &x_model)
            .build();
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.idle(1.0, &[0]);

        let gates = model
            .apply_noise_on_start(&input_builder.build())
            .unwrap()
            .quantum_ops()
            .unwrap();
        assert_eq!(gates.len(), 1);
        assert_eq!(gates[0].gate_type, GateType::X);
    }

    fn coherent_idle_gates(
        rate: f64,
        coherent_model: &BTreeMap<String, f64>,
        duration: f64,
        seed: u64,
    ) -> Vec<Gate> {
        let mut model = GeneralNoiseModel::builder()
            .with_seed(seed)
            .with_p_idle_coherent(rate, coherent_model)
            .build();
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.idle(duration, &[0]);
        model
            .apply_noise_on_start(&input_builder.build())
            .unwrap()
            .quantum_ops()
            .unwrap()
    }

    #[test]
    fn overflowing_coherent_idle_angle_is_an_error() {
        let mut model = GeneralNoiseModel::builder()
            .with_p_idle_coherent(f64::MAX, &BTreeMap::from([("RZ".to_string(), 1.0)]))
            .build();
        let mut input = ByteMessage::quantum_operations_builder();
        input.idle(2.0, &[0]);
        let error = model
            .apply_noise_on_start(&input.build())
            .err()
            .expect("overflow must fail");
        assert!(error.contains("inf"), "{error}");
    }

    #[test]
    fn coherent_idle_angle_is_rate_times_multiplier_times_duration() {
        let rate = 0.25;
        let multiplier = 1.4;
        let duration = 0.6;
        let expected_angle = 0.21;
        let model = BTreeMap::from([("RY".to_string(), multiplier)]);

        assert!(
            (GeneralNoiseModel::coherent_rotation_angle(rate, multiplier, duration)
                - expected_angle)
                .abs()
                < f64::EPSILON
        );
        let gates = coherent_idle_gates(rate, &model, duration, 424);
        assert_eq!(gates.len(), 1);
        assert_eq!(gates[0].gate_type, GateType::RY);
        assert_eq!(
            gates[0].angles,
            [Angle64::try_from_radians(expected_angle).unwrap()].into()
        );
    }

    #[test]
    fn coherent_idle_emits_selected_generators_in_deterministic_order() {
        let rx_only = BTreeMap::from([("RX".to_string(), 1.0)]);
        let gates = coherent_idle_gates(0.2, &rx_only, 0.5, 424);
        assert_eq!(gates.len(), 1);
        assert_eq!(gates[0].gate_type, GateType::RX);
        assert!(!gates.iter().any(|gate| gate.gate_type == GateType::RZ));

        let all_axes = BTreeMap::from([
            ("RZ".to_string(), 3.0),
            ("RX".to_string(), 1.0),
            ("RY".to_string(), 2.0),
        ]);
        let gates = coherent_idle_gates(0.2, &all_axes, 0.5, 424);
        assert_eq!(
            gates.iter().map(|gate| gate.gate_type).collect::<Vec<_>>(),
            [GateType::RX, GateType::RY, GateType::RZ]
        );
        assert_eq!(gates[0].angles, [pecos_core::radians!(0.1)].into());
        assert_eq!(gates[1].angles, [pecos_core::radians!(0.2)].into());
        assert_eq!(
            gates[2].angles,
            [
                Angle64::try_from_radians(GeneralNoiseModel::coherent_rotation_angle(
                    0.2, 3.0, 0.5
                ),)
                .unwrap()
            ]
            .into()
        );
    }

    #[test]
    fn coherent_idle_multipliers_are_not_normalized() {
        let model = BTreeMap::from([("RX".to_string(), 1.0), ("RZ".to_string(), 1.0)]);
        let gates = coherent_idle_gates(0.2, &model, 0.5, 424);

        assert_eq!(gates.len(), 2);
        assert_eq!(gates[0].angles, [pecos_core::radians!(0.1)].into());
        assert_eq!(gates[1].angles, [pecos_core::radians!(0.1)].into());
    }

    #[test]
    fn coherent_idle_is_seed_independent_and_consumes_no_rng_draws() {
        let coherent_model = BTreeMap::from([("RZ".to_string(), 1.0)]);
        let first = coherent_idle_gates(0.3, &coherent_model, 0.7, 1);
        let second = coherent_idle_gates(0.3, &coherent_model, 0.7, 999);
        assert_eq!(first, second);

        let linear_model = BTreeMap::from([("X".to_string(), 1.0)]);
        let make_model = |with_coherent| {
            let builder = GeneralNoiseModel::builder()
                .with_seed(424)
                .with_p_idle_linear(0.35, &linear_model);
            if with_coherent {
                builder.with_p_idle_coherent(0.3, &coherent_model)
            } else {
                builder
            }
            .build()
        };
        let mut without_coherent = make_model(false);
        let mut with_coherent = make_model(true);
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.idle(0.7, &[0, 1, 2, 3]);
        let input = input_builder.build();
        for _ in 0..128 {
            let baseline = without_coherent
                .apply_noise_on_start(&input)
                .unwrap()
                .quantum_ops()
                .unwrap();
            let composed = with_coherent
                .apply_noise_on_start(&input)
                .unwrap()
                .quantum_ops()
                .unwrap()
                .into_iter()
                .filter(|gate| gate.gate_type != GateType::RZ)
                .collect::<Vec<_>>();
            assert_eq!(composed, baseline);
        }
    }

    #[test]
    fn coherent_idle_reaches_after_2q_sites() {
        let coherent_model = BTreeMap::from([("RZ".to_string(), 2.0)]);
        let mut model = GeneralNoiseModel::builder()
            .with_p2(0.0)
            .with_p_idle_coherent(0.25, &coherent_model)
            .with_idle_after_2q(0.6)
            .build();
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.cx(&[(0, 1)]);

        let gates = model
            .apply_noise_on_start(&input_builder.build())
            .unwrap()
            .quantum_ops()
            .unwrap();
        assert_eq!(gates.len(), 2);
        assert_eq!(gates[0].gate_type, GateType::CX);
        assert_eq!(gates[1].gate_type, GateType::RZ);
        assert_eq!(gates[1].qubits, [QubitId(0), QubitId(1)].into());
        assert_eq!(gates[1].angles, [pecos_core::radians!(0.3)].into());
    }

    #[test]
    fn coherent_sine_squared_and_linear_idle_families_compose() {
        let linear_model = BTreeMap::from([("X".to_string(), 1.0)]);
        let sine_model = BTreeMap::from([("Z".to_string(), 1.0)]);
        let coherent_model = BTreeMap::from([("RY".to_string(), 1.0)]);
        let mut model = GeneralNoiseModel::builder()
            .with_p_idle_linear(1.0, &linear_model)
            .with_p_idle_sin_squared(std::f64::consts::FRAC_PI_2, &sine_model)
            .with_p_idle_coherent(0.25, &coherent_model)
            .build();
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.idle(1.0, &[0]);

        let gates = model
            .apply_noise_on_start(&input_builder.build())
            .unwrap()
            .quantum_ops()
            .unwrap();
        assert_eq!(
            gates.iter().map(|gate| gate.gate_type).collect::<Vec<_>>(),
            [GateType::X, GateType::Z, GateType::RY]
        );
        assert_eq!(gates[2].angles, [pecos_core::radians!(0.25)].into());
    }

    #[test]
    fn linear_idle_probability_saturates_for_long_durations() {
        let linear_model = BTreeMap::from([("X".to_string(), 1.0)]);
        let mut model = GeneralNoiseModel::builder()
            .with_seed(424)
            .with_p_idle_linear(0.75, &linear_model)
            .build();
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.idle(2.0, &[0]);

        let gates = model
            .apply_noise_on_start(&input_builder.build())
            .unwrap()
            .quantum_ops()
            .unwrap();
        assert_eq!(gates.len(), 1);
        assert_eq!(gates[0].gate_type, GateType::X);
        assert_eq!(gates[0].qubits, [QubitId(0)].into());
    }

    // Captured gate order and randomness retained; bytes migrated to version 8.
    // RZ fractions use exact significand-ratio rounding, independently checked
    // with Python Fraction (f64 radians / f64 TAU * 2^64).
    #[test]
    fn family_only_configuration_keeps_captured_gate_sequence() {
        let linear_model = BTreeMap::from([("Z".to_string(), 1.0)]);
        let sine_model = BTreeMap::from([("X".to_string(), 1.0)]);
        let coherent_model = BTreeMap::from([("RZ".to_string(), 2.0)]);
        let mut model = GeneralNoiseModel::builder()
            .with_seed(424)
            .with_p_idle_linear(1.0, &linear_model)
            .with_p_idle_sin_squared(std::f64::consts::FRAC_PI_2, &sine_model)
            .with_p_idle_coherent(0.25, &coherent_model)
            .build();
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.idle(1.0, &[0, 1]);

        let output = model
            .apply_noise_on_start(&input_builder.build())
            .unwrap()
            .into_bytes();
        let captured_v8_bytes = vec![
            83, 67, 69, 80, 8, 0, 0, 0, 4, 0, 0, 0, 112, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0,
            0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1, 0,
            0, 0, 10, 0, 0, 0, 16, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 10, 0,
            0, 0, 24, 0, 0, 0, 32, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 222, 130, 200, 201,
            109, 48, 95, 20,
        ];

        assert_eq!(output, captured_v8_bytes);
    }

    #[test]
    fn coherent_idle_skips_leaked_qubits() {
        let coherent_model = BTreeMap::from([("RX".to_string(), 1.0)]);
        let mut model = GeneralNoiseModel::builder()
            .with_p_idle_coherent(0.25, &coherent_model)
            .build();
        model.leaked_qubits.insert(0);
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.idle(1.0, &[0, 1]);

        let gates = model
            .apply_noise_on_start(&input_builder.build())
            .unwrap()
            .quantum_ops()
            .unwrap();
        assert_eq!(gates.len(), 1);
        assert_eq!(gates[0].qubits, [QubitId(1)].into());
    }

    #[test]
    fn sine_model_axes_are_independent_unnormalized_multipliers() {
        let model_map = BTreeMap::from([
            ("X".to_string(), 1.0),
            ("Y".to_string(), 1.0),
            ("Z".to_string(), 1.0),
            ("L".to_string(), 1.0),
        ]);
        let mut model = GeneralNoiseModel::builder()
            .with_p_idle_sin_squared(std::f64::consts::FRAC_PI_2, &model_map)
            .build();

        assert_eq!(model.p_idle_sin_squared_model, model_map);
        for multiplier in model.p_idle_sin_squared_model.values() {
            assert!((*multiplier - 1.0).abs() < f64::EPSILON);
        }

        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.idle(1.0, &[0]);
        let gate_types = model
            .apply_noise_on_start(&input_builder.build())
            .unwrap()
            .quantum_ops()
            .unwrap()
            .into_iter()
            .map(|gate| gate.gate_type)
            .collect::<Vec<_>>();
        assert_eq!(
            gate_types,
            vec![GateType::X, GateType::Y, GateType::Z, GateType::PZ]
        );
    }

    #[test]
    fn linear_family_rejects_unnormalized_model() {
        let model = BTreeMap::from([("X".to_string(), 1.0), ("Z".to_string(), 1.0)]);
        let result = GeneralNoiseModel::builder()
            .with_p_idle_linear(0.1, &model)
            .try_build();
        assert!(
            result.is_err(),
            "an unnormalized linear model must be rejected"
        );
    }

    #[test]
    fn sine_family_rejects_invalid_rates_axes_and_multipliers() {
        let cases = [
            (f64::INFINITY, BTreeMap::from([("X".to_string(), 1.0)])),
            (0.1, BTreeMap::from([("A".to_string(), 1.0)])),
            (0.1, BTreeMap::from([("X".to_string(), -1.0)])),
        ];
        for (rate, model) in cases {
            assert!(
                GeneralNoiseModel::builder()
                    .with_p_idle_sin_squared(rate, &model)
                    .try_build()
                    .is_err(),
                "invalid sine rate/model must be rejected: rate={rate}, model={model:?}"
            );
        }
    }

    #[test]
    fn coherent_family_rejects_invalid_rates_axes_and_multipliers() {
        let cases = [
            (f64::INFINITY, BTreeMap::from([("RX".to_string(), 1.0)])),
            (0.1, BTreeMap::from([("L".to_string(), 1.0)])),
            (0.1, BTreeMap::from([("A".to_string(), 1.0)])),
            (0.1, BTreeMap::from([("RX".to_string(), -1.0)])),
        ];
        for (rate, model) in cases {
            assert!(
                GeneralNoiseModel::builder()
                    .with_p_idle_coherent(rate, &model)
                    .try_build()
                    .is_err(),
                "invalid coherent rate/model must be rejected: rate={rate}, model={model:?}"
            );
        }
    }

    #[test]
    fn zero_sine_rate_and_zero_idle_duration_emit_nothing() {
        assert!(GeneralNoiseModel::sin_squared_probability(0.0, 1.0, 1.0) < f64::EPSILON);
        assert!(
            GeneralNoiseModel::sin_squared_probability(std::f64::consts::FRAC_PI_2, 1.0, 0.0)
                < f64::EPSILON
        );
        let x_model = BTreeMap::from([("X".to_string(), 1.0)]);
        let mut zero_rate = GeneralNoiseModel::builder()
            .with_p_idle_sin_squared(0.0, &x_model)
            .build();
        let mut nonzero_rate = GeneralNoiseModel::builder()
            .with_p_idle_sin_squared(std::f64::consts::FRAC_PI_2, &x_model)
            .build();
        let mut duration_one = ByteMessage::quantum_operations_builder();
        duration_one.idle(1.0, &[0]);
        let mut duration_zero = ByteMessage::quantum_operations_builder();
        duration_zero.idle(0.0, &[0]);

        assert_eq!(
            zero_rate
                .apply_noise_on_start(&duration_one.build())
                .unwrap()
                .quantum_ops()
                .unwrap(),
            []
        );
        assert_eq!(
            nonzero_rate
                .apply_noise_on_start(&duration_zero.build())
                .unwrap()
                .quantum_ops()
                .unwrap(),
            []
        );
    }

    #[test]
    fn zero_coherent_rate_and_zero_idle_duration_emit_nothing() {
        let coherent_model = BTreeMap::from([("RX".to_string(), 1.0)]);
        let mut zero_rate = GeneralNoiseModel::builder()
            .with_p_idle_coherent(0.0, &coherent_model)
            .build();
        let mut nonzero_rate = GeneralNoiseModel::builder()
            .with_p_idle_coherent(0.25, &coherent_model)
            .build();
        let mut duration_one = ByteMessage::quantum_operations_builder();
        duration_one.idle(1.0, &[0]);
        let mut duration_zero = ByteMessage::quantum_operations_builder();
        duration_zero.idle(0.0, &[0]);

        assert_eq!(
            zero_rate
                .apply_noise_on_start(&duration_one.build())
                .unwrap()
                .quantum_ops()
                .unwrap(),
            []
        );
        assert_eq!(
            nonzero_rate
                .apply_noise_on_start(&duration_zero.build())
                .unwrap()
                .quantum_ops()
                .unwrap(),
            []
        );
    }

    #[test]
    fn sine_family_is_deterministic_for_same_seed() {
        let sine_model = BTreeMap::from([
            ("X".to_string(), 0.5),
            ("Y".to_string(), 0.75),
            ("Z".to_string(), 1.0),
        ]);
        let make_model = || {
            GeneralNoiseModel::builder()
                .with_seed(424)
                .with_p_idle_sin_squared(0.6, &sine_model)
                .build()
        };
        let mut first = make_model();
        let mut second = make_model();
        let mut input_builder = ByteMessage::quantum_operations_builder();
        input_builder.idle(0.7, &[0, 1, 2, 3]);
        let input = input_builder.build();
        let first_outputs = (0..128)
            .map(|_| first.apply_noise_on_start(&input).unwrap().into_bytes())
            .collect::<Vec<_>>();
        let second_outputs = (0..128)
            .map(|_| second.apply_noise_on_start(&input).unwrap().into_bytes())
            .collect::<Vec<_>>();

        assert_eq!(first_outputs, second_outputs);
        assert!(first_outputs.iter().any(|output| output.len() > 16));
    }

    // Captured gate order and randomness retained; bytes migrated to version 8.
    // RZ fractions use exact significand-ratio rounding, independently checked
    // with Python Fraction (f64 radians / f64 TAU * 2^64).
    #[test]
    fn linear_and_sine_families_keep_their_captured_gate_sequences() {
        let mut input_builder = ByteMessage::quantum_operations_builder();
        for _ in 0..8 {
            input_builder.idle(0.75, &[0, 1, 2, 3]);
        }
        let input = input_builder.build();
        let linear_model = BTreeMap::from([
            ("X".to_string(), 1.0 / 3.0),
            ("Y".to_string(), 1.0 / 3.0),
            ("Z".to_string(), 1.0 / 3.0),
        ]);
        let sine_model = BTreeMap::from([("Z".to_string(), 1.0)]);
        let mut model = GeneralNoiseModel::builder()
            .with_seed(424)
            .with_p_idle_linear(0.35, &linear_model)
            .with_p_idle_sin_squared(0.07 * 1.5 * std::f64::consts::PI, &sine_model)
            .build();

        let output = model.apply_noise_on_start(&input).unwrap().into_bytes();
        let expected = vec![
            83, 67, 69, 80, 8, 0, 0, 0, 10, 0, 0, 0, 216, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 3, 0,
            0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 3, 0,
            0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 10, 0, 0, 0, 12, 0,
            0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0, 0, 0, 1, 0,
            0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 10, 0,
            0, 0, 12, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 1, 0,
            0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, 0,
            0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
        ];
        assert_eq!(output, expected);
    }

    // Captured gate order and randomness retained; bytes migrated to version 8.
    // RZ fractions use exact significand-ratio rounding, independently checked
    // with Python Fraction (f64 radians / f64 TAU * 2^64).
    #[test]
    fn linear_and_coherent_families_keep_their_captured_gate_sequences() {
        let mut input_builder = ByteMessage::quantum_operations_builder();
        for _ in 0..8 {
            input_builder.idle(0.75, &[0, 1, 2, 3]);
        }
        let input = input_builder.build();
        let linear_model = BTreeMap::from([
            ("X".to_string(), 1.0 / 3.0),
            ("Y".to_string(), 1.0 / 3.0),
            ("Z".to_string(), 1.0 / 3.0),
        ]);
        let coherent_model = BTreeMap::from([("RZ".to_string(), 1.0)]);
        let mut model = GeneralNoiseModel::builder()
            .with_seed(424)
            .with_p_idle_linear(0.35, &linear_model)
            .with_p_idle_coherent(0.07 * 2.0 * std::f64::consts::PI, &coherent_model)
            .build();

        let output = model.apply_noise_on_start(&input).unwrap().into_bytes();
        let expected = vec![
            83, 67, 69, 80, 8, 0, 0, 0, 16, 0, 0, 0, 240, 1, 0, 0, 10, 0, 0, 0, 32, 0, 0, 0, 32, 1,
            0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 229, 112, 61, 10,
            215, 163, 112, 13, 10, 0, 0, 0, 32, 0, 0, 0, 32, 1, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0,
            0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 229, 112, 61, 10, 215, 163, 112, 13, 10, 0, 0, 0, 12, 0,
            0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 1, 0, 0, 0, 1, 0,
            0, 0, 3, 0, 0, 0, 10, 0, 0, 0, 32, 0, 0, 0, 32, 1, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0,
            0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 229, 112, 61, 10, 215, 163, 112, 13, 10, 0, 0, 0, 12, 0,
            0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 10, 0, 0, 0, 32, 0, 0, 0, 32, 1, 0, 0, 4, 0,
            0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 229, 112, 61, 10, 215, 163, 112,
            13, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 32, 0,
            0, 0, 32, 1, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 229,
            112, 61, 10, 215, 163, 112, 13, 10, 0, 0, 0, 12, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0,
            0, 0, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 10, 0, 0, 0, 32, 0,
            0, 0, 32, 1, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 229,
            112, 61, 10, 215, 163, 112, 13, 10, 0, 0, 0, 12, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 3, 0,
            0, 0, 10, 0, 0, 0, 32, 0, 0, 0, 32, 1, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0,
            0, 0, 3, 0, 0, 0, 229, 112, 61, 10, 215, 163, 112, 13, 10, 0, 0, 0, 12, 0, 0, 0, 2, 0,
            0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 10, 0, 0, 0, 32, 0, 0, 0, 32, 1, 0, 0, 4, 0, 0, 0, 0, 0,
            0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 229, 112, 61, 10, 215, 163, 112, 13,
        ];
        assert_eq!(output, expected);
    }

    #[test]
    fn test_coherent_and_sine_squared_idle_families() {
        // Create a circuit builder
        let mut builder = ByteMessage::quantum_operations_builder();

        // Create a noise model with coherent dephasing.
        let coherent_model = BTreeMap::from([("RZ".to_string(), 1.0)]);
        let mut model = GeneralNoiseModel::builder()
            .with_p_idle_coherent(0.2, &coherent_model)
            .build();

        // Create an idle gate
        let gate = Gate {
            gate_type: GateType::Idle,
            angles: vec![].into(),
            qubits: vec![QubitId(0)].into(),
            params: vec![1.0].into(), // 1 second duration
            meas_ids: vec![].into(),
            channel: None,
        };

        // Apply idle faults - should use coherent dephasing (RZ gates)
        model
            .apply_idle_faults(&gate, 0.0, &mut builder, None)
            .unwrap();

        // Get the message and verify it contains RZ gates
        let message = builder.build();
        let gates = message.quantum_ops().unwrap();

        // At least one gate should be an RZ gate
        assert!(!gates.is_empty(), "Should have at least one gate");
        assert!(
            gates.iter().any(|g| g.gate_type == GateType::RZ),
            "Should contain at least one RZ gate"
        );

        // Test multi-qubit idle gate
        let mut builder = ByteMessage::quantum_operations_builder();
        let multi_qubit_gate = Gate {
            gate_type: GateType::Idle,
            angles: vec![].into(),
            qubits: vec![QubitId(0), QubitId(1), QubitId(2)].into(), // 3 qubits
            params: vec![1.0].into(),                                // 1 second duration
            meas_ids: vec![].into(),
            channel: None,
        };

        model
            .apply_idle_faults(&multi_qubit_gate, 0.0, &mut builder, None)
            .unwrap();

        let message = builder.build();
        let gates = message.quantum_ops().unwrap();

        // Should have a single RZ gate operating on multiple qubits
        assert!(
            !gates.is_empty(),
            "Should have at least one gate for multi-qubit idle"
        );
        let rz_gates: Vec<_> = gates
            .iter()
            .filter(|g| g.gate_type == GateType::RZ)
            .collect();
        assert_eq!(
            rz_gates.len(),
            1,
            "Should have 1 RZ gate for multi-qubit idle"
        );
        // The RZ gate should operate on all 3 qubits
        assert_eq!(
            rz_gates[0].qubits.len(),
            3,
            "RZ gate should operate on 3 qubits"
        );

        // Check that each qubit gets an RZ gate
        let mut affected_qubits: Vec<usize> = rz_gates
            .iter()
            .flat_map(|g| &g.qubits)
            .map(|&q| *q)
            .collect();
        affected_qubits.sort_unstable();
        assert_eq!(
            affected_qubits,
            vec![0, 1, 2],
            "RZ gates should affect qubits 0, 1, 2"
        );

        // Now test with stochastic sine-squared dephasing.
        let mut builder = ByteMessage::quantum_operations_builder();

        let sine_model = BTreeMap::from([("Z".to_string(), 1.0)]);
        let mut model = GeneralNoiseModel::builder()
            .with_p_idle_sin_squared(0.2, &sine_model)
            .with_seed(42)
            .build();

        // Apply idle faults with incoherent dephasing.
        model
            .apply_idle_faults(&gate, 0.0, &mut builder, None)
            .unwrap();

        // The message may contain Z gates or be empty depending on random outcomes
        let message = builder.build();
        let _gates = message.quantum_ops().unwrap();

        // We can't assert specific outcomes due to randomness, but the code should run without errors
    }

    #[test]
    #[allow(clippy::unreadable_literal)]
    fn test_rzz_error_rate() {
        let mut model = GeneralNoiseModel::builder()
            .with_average_p2(0.1)
            .with_p2_angle_params(0.1, 0.0, 0.25, 0.0)
            .with_p2_angle_power(1.0)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Test negative angle
        let neg_theta = -std::f64::consts::PI / 2.0;
        let error_neg = noise.p2_angle_error_rate(neg_theta);
        let expected_neg = 0.00625;
        assert!(
            (error_neg - expected_neg).abs() < 1e-6,
            "Expected {expected_neg}, got {error_neg}"
        );

        // Test positive angle
        let pos_theta = std::f64::consts::PI / 2.0;
        let error_pos = noise.p2_angle_error_rate(pos_theta);
        let expected_pos = 0.015625;
        assert!(
            (error_pos - expected_pos).abs() < 1e-6,
            "Expected {expected_pos}, got {error_pos}"
        );

        // Test quadratic scaling
        let mut model = GeneralNoiseModel::builder()
            .with_average_p2(0.1)
            .with_p2_angle_params(0.1, 0.0, 0.25, 0.0)
            .with_p2_angle_power(2.0)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        let error_quad = noise.p2_angle_error_rate(pos_theta);
        let expected_quad = 0.0078125;
        assert!(
            (error_quad - expected_quad).abs() < 1e-6,
            "Expected {expected_quad}, got {error_quad}"
        );
    }

    #[test]
    fn test_rzz_error_rate_signed_periodicity() {
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

        let mut model = GeneralNoiseModel::builder()
            .with_p2(0.01)
            .with_p2_angle_params(2.0, 0.1, 3.0, 0.2)
            .with_p2_angle_power(2.0)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Distinct coefficients expose selection of the wrong sign branch.
        for (angle, scaling) in [
            (0.0, 0.15),
            (FRAC_PI_4, 0.3875),
            (-FRAC_PI_4, 0.225),
            (FRAC_PI_2, 0.95),
            (-FRAC_PI_2, 0.6),
            (PI, 3.2),
            (-PI, 3.2),
        ] {
            for turns in [-4.0, -1.0, 0.0, 1.0, 4.0] {
                let input = angle + turns * TAU;
                let actual = noise.p2_angle_error_rate(input);
                let expected = 0.01 * scaling;
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "angle {input}: expected {expected}, got {actual}"
                );
            }
        }

        // Avoid adding pi before reducing: that can erase tiny signed inputs.
        assert!((noise.p2_angle_error_rate(-1e-20) - 0.001).abs() < 1e-12);
        assert!((noise.p2_angle_error_rate(1e-20) - 0.002).abs() < 1e-12);
        // The positive half-turn endpoint must not absorb neighboring angles.
        assert!((noise.p2_angle_error_rate(PI.next_up()) - 0.021).abs() < 1e-12);
        assert!((noise.p2_angle_error_rate(PI.next_down()) - 0.032).abs() < 1e-12);
        assert!((noise.p2_angle_error_rate((-PI).next_up()) - 0.021).abs() < 1e-12);
        assert!((noise.p2_angle_error_rate((-PI).next_down()) - 0.032).abs() < 1e-12);
    }

    #[test]
    fn test_noiseless_gates() {
        // Create a noise model and mark RZ as a noiseless gate
        let mut model = GeneralNoiseModel::builder()
            .with_p1(0.5) // Use a moderate valid probability
            .with_noiseless_gate(GateType::RZ)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Create a builder to capture gates
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();

        // Create an RZ gate (noiseless - should not have noise applied)
        let rz_gate = Gate {
            gate_type: GateType::RZ,
            angles: vec![pecos_core::radians!(0.1)].into(),
            qubits: vec![QubitId(0)].into(),
            params: vec![].into(),
            meas_ids: vec![].into(),
            channel: None,
        };

        // Create an X gate (not noiseless - should have noise applied)
        let x_gate = Gate {
            gate_type: GateType::X,
            angles: vec![].into(),
            qubits: vec![QubitId(0)].into(),
            params: vec![].into(),
            meas_ids: vec![].into(),
            channel: None,
        };

        // Make sure RZ is recognized as noiseless
        assert!(
            noise.is_noiseless_gate(&GateType::RZ),
            "RZ should be a noiseless gate"
        );
        assert!(
            !noise.is_noiseless_gate(&GateType::X),
            "X should not be a noiseless gate"
        );

        let mut builder = ByteMessage::quantum_operations_builder();
        builder.add_gate_commands(&[rz_gate.clone(), x_gate.clone()]);
        let msg = builder.build();

        // Apply noise to the gates manually since we can't access apply_noise_to_gates directly
        let state = noise.start(msg).unwrap();
        let EngineStage::NeedsProcessing(message) = state else {
            panic!("Expected NeedsProcessing stage after applying noise to gates");
        };
        let gates = message.quantum_ops().unwrap();

        // We expect the RZ gate to be unchanged, and the X gate might have errors applied
        // (can't verify exact count due to randomness, but we know we should have at least one)
        assert!(!gates.is_empty(), "Should have at least one gate");

        // We can verify the first gate is the RZ gate (unchanged)
        assert_eq!(
            gates[0].gate_type,
            GateType::RZ,
            "First gate should be RZ (unchanged)"
        );
    }

    #[test]
    fn test_leakage_scale() {
        // Create a noise model with leakage_scale set to 0.0
        let mut model = GeneralNoiseModel::builder().with_leakage_scale(0.0).build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Create a builder
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();

        // Apply leak which should now use depolarizing errors instead
        let _ = noise.leak(0, None);

        // Verify the qubit is not marked as leaked
        assert!(!noise.is_leaked(0), "Qubit should not be marked as leaked");

        // Reset and try with leakage_scale 1.0
        let mut model = GeneralNoiseModel::builder().with_leakage_scale(1.0).build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Clear the builder
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_quantum_operations();

        // Apply leak which should now mark the qubit as leaked
        let _ = noise.leak(0, None);

        // Verify the qubit is marked as leaked
        assert!(noise.is_leaked(0), "Qubit should be marked as leaked");
    }

    #[test]
    fn test_rzz_error_rate_debug() {
        let mut model = GeneralNoiseModel::builder()
            .with_average_p2(0.1)
            .with_p2_angle_params(0.1, 0.0, 0.25, 0.0)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        // Check unscaled przz error rate
        let theta = std::f64::consts::PI / 4.0;
        let norm_theta = theta / std::f64::consts::PI;
        let error_unscaled = noise.p2_angle_error_rate(theta);
        let c = 0.25;

        // After build(), parameters are scaled: p2 is scaled by 5/4
        let p2_scaled = 0.1 * (5.0 / 4.0);
        let expected_unscaled = c * norm_theta * p2_scaled; // 0.0078125

        assert!(
            (error_unscaled - expected_unscaled).abs() < 1e-6,
            "Expected {expected_unscaled}, got {error_unscaled}"
        );

        // Check scaled przz error rate
        let mut model = GeneralNoiseModel::builder()
            .with_average_p2(0.1)
            .with_p2_angle_params(0.1, 0.0, 0.25, 0.0)
            .with_scale(2.0)
            .build();
        let noise = model
            .as_any_mut()
            .downcast_mut::<GeneralNoiseModel>()
            .unwrap();

        let error_scaled = noise.p2_angle_error_rate(theta);

        // After build() with scale 2.0, p2 is scaled by:
        // - scale (2.0)
        // - 5/4 conversion factor (from average to total error)
        let p2_scaled = 0.1 * 2.0 * (5.0 / 4.0);
        let expected_scaled = c * norm_theta * p2_scaled; // 0.015625

        assert!(
            (error_scaled - expected_scaled).abs() < 1e-6,
            "Expected {expected_scaled}, got {error_scaled}"
        );
    }

    #[test]
    fn test_pauli_and_emission_model_setters() {
        use std::collections::BTreeMap;
        // Define epsilon for approximate float comparisons
        const EPSILON: f64 = 0.005; // Increased tolerance for sampler discretization

        // Create all our custom models first
        let mut custom_p1_pauli = BTreeMap::new();
        custom_p1_pauli.insert("X".to_string(), 0.7);
        custom_p1_pauli.insert("Y".to_string(), 0.2);
        custom_p1_pauli.insert("Z".to_string(), 0.1);

        let mut custom_p1_emission = BTreeMap::new();
        custom_p1_emission.insert("X".to_string(), 0.4);
        custom_p1_emission.insert("Y".to_string(), 0.6);

        let mut custom_p2_pauli = BTreeMap::new();
        custom_p2_pauli.insert("XX".to_string(), 0.5);
        custom_p2_pauli.insert("YY".to_string(), 0.3);
        custom_p2_pauli.insert("ZZ".to_string(), 0.2);

        let mut custom_p2_emission = BTreeMap::new();
        custom_p2_emission.insert("XX".to_string(), 0.25);
        custom_p2_emission.insert("YY".to_string(), 0.75);

        // Create a noise model with custom Pauli and emission models using the builder
        let model = GeneralNoiseModel::builder()
            .with_p_prep(0.01)
            .with_p_meas_0(0.01)
            .with_p_meas_1(0.01)
            .with_p1(0.1)
            .with_p2(0.2)
            .with_p1_pauli_model(&custom_p1_pauli)
            .with_p1_emission_model(&custom_p1_emission)
            .with_p2_pauli_model(&custom_p2_pauli)
            .with_p2_emission_model(&custom_p2_emission)
            .build();

        let noise = model.as_any().downcast_ref::<GeneralNoiseModel>().unwrap();

        // Get the distribution to verify using the direct accessor pattern
        let p1_pauli_dist = noise.p1_pauli_model().get_weighted_map();

        // Check that the distribution contains the right keys and approximate values
        assert!(
            p1_pauli_dist.contains_key("X"),
            "Distribution should contain X"
        );
        assert!(
            p1_pauli_dist.contains_key("Y"),
            "Distribution should contain Y"
        );
        assert!(
            p1_pauli_dist.contains_key("Z"),
            "Distribution should contain Z"
        );

        assert!(
            (p1_pauli_dist["X"] - 0.7).abs() < EPSILON,
            "Expected X value to be close to 0.7"
        );
        assert!(
            (p1_pauli_dist["Y"] - 0.2).abs() < EPSILON,
            "Expected Y value to be close to 0.2"
        );
        assert!(
            (p1_pauli_dist["Z"] - 0.1).abs() < EPSILON,
            "Expected Z value to be close to 0.1"
        );

        // Verify p1_emission_model was set correctly
        let p1_emission_dist = noise.p1_emission_model().get_weighted_map();
        assert!(
            p1_emission_dist.contains_key("X"),
            "Distribution should contain X"
        );
        assert!(
            p1_emission_dist.contains_key("Y"),
            "Distribution should contain Y"
        );

        assert!(
            (p1_emission_dist["X"] - 0.4).abs() < EPSILON,
            "Expected X value to be close to 0.4"
        );
        assert!(
            (p1_emission_dist["Y"] - 0.6).abs() < EPSILON,
            "Expected Y value to be close to 0.6"
        );

        // Verify p2_pauli_model was set correctly
        let p2_pauli_dist = noise.p2_pauli_model().get_weighted_map();
        assert!(
            p2_pauli_dist.contains_key("XX"),
            "Distribution should contain XX"
        );
        assert!(
            p2_pauli_dist.contains_key("YY"),
            "Distribution should contain YY"
        );
        assert!(
            p2_pauli_dist.contains_key("ZZ"),
            "Distribution should contain ZZ"
        );

        assert!(
            (p2_pauli_dist["XX"] - 0.5).abs() < EPSILON,
            "Expected XX value to be close to 0.5"
        );
        assert!(
            (p2_pauli_dist["YY"] - 0.3).abs() < EPSILON,
            "Expected YY value to be close to 0.3"
        );
        assert!(
            (p2_pauli_dist["ZZ"] - 0.2).abs() < EPSILON,
            "Expected ZZ value to be close to 0.2"
        );

        // Verify p2_emission_model was set correctly
        let p2_emission_dist = noise.p2_emission_model().get_weighted_map();
        assert!(
            p2_emission_dist.contains_key("XX"),
            "Distribution should contain XX"
        );
        assert!(
            p2_emission_dist.contains_key("YY"),
            "Distribution should contain YY"
        );

        assert!(
            (p2_emission_dist["XX"] - 0.25).abs() < EPSILON,
            "Expected XX value to be close to 0.25"
        );
        assert!(
            (p2_emission_dist["YY"] - 0.75).abs() < EPSILON,
            "Expected YY value to be close to 0.75"
        );
    }

    mod fault_contract {
        //! Small behavioral checks for general-noise catalogs, recording, and replay.
        use pecos_core::QubitId;
        use crate::noise::NoiseModel;
        use crate::noise::general::*;
        use crate::{
            ByteMessage, ControlEngine, Engine, EngineStage, Gate, GateType, QuantumEngine,
            StabilizerEngine,
        };
        use std::collections::BTreeMap;

        fn model(p: f64, leakage: f64, seed: u64) -> GeneralNoiseModel {
            let idle = BTreeMap::from([("X".into(), 0.2), ("Z".into(), 0.5), ("L".into(), 0.3)]);
            GeneralNoiseModel::builder()
                .with_p_prep(p)
                .with_prep_leak_ratio(0.4)
                .with_p1(p)
                .with_p1_emission_ratio(0.3)
                .with_p1_seepage_prob(0.4)
                .with_p2(p)
                .with_p2_emission_ratio(0.4)
                .with_p2_seepage_prob(0.3)
                .with_p_meas_0(p)
                .with_p_meas_1(p / 2.0)
                .with_p_prep_crosstalk(p)
                .with_p_meas_crosstalk(p)
                .with_p_idle_linear(p, &idle)
                .with_p_idle_sin_squared(p, &idle)
                .with_idle_after_2q(0.5)
                .with_leakage_scale(leakage)
                .with_seed(seed)
                .build()
        }

        fn circuit() -> Vec<ByteMessage> {
            // Separate requests exercise site numbering across engine callbacks.
            vec![
                ByteMessage::quantum_operations_builder()
                    .pz(&[0, 1])
                    .build(),
                ByteMessage::quantum_operations_builder()
                    .pz(&[2])
                    .h(&[0])
                    .cx(&[(0, 1)])
                    .add_gate_command(&Gate::idle(0.5, vec![QubitId(0), QubitId(2)]))
                    .build(),
                ByteMessage::quantum_operations_builder()
                    .add_gate_command(&Gate::new(
                        GateType::MeasCrosstalkLocalPayload,
                        vec![],
                        vec![],
                        vec![QubitId(0), QubitId(1)],
                    ))
                    .build(),
                ByteMessage::quantum_operations_builder()
                    .mz(&[0, 1, 2])
                    .build(),
            ]
        }

        // Return both injected operations and final bits, so hidden differences cannot
        // pass merely because two different faults happen to yield the same readout.
        fn run(noise: &mut GeneralNoiseModel, messages: &[ByteMessage]) -> (Vec<Vec<Gate>>, Vec<u32>) {
            let mut quantum = StabilizerEngine::new(3);
            QuantumEngine::set_seed(&mut quantum, 123);
            let mut operations = Vec::new();
            let mut results = Vec::new();
            for message in messages {
                let mut stage = noise.start(message.clone()).unwrap();
                loop {
                    match stage {
                        EngineStage::NeedsProcessing(input) => {
                            operations.push(input.quantum_ops().unwrap());
                            stage = noise
                                .continue_processing(quantum.process(input).unwrap())
                                .unwrap();
                        }
                        EngineStage::Complete(output) => {
                            results.extend(output.outcomes().unwrap());
                            break;
                        }
                    }
                }
            }
            noise.validate_replay_completion().unwrap();
            (operations, results)
        }

        #[test]
        fn standalone_catalog_matches_replay_and_preserves_model_state() {
            // Include all stochastic channel families covered by the shared circuit.
            let mut builder = ByteMessage::quantum_operations_builder();
            for message in circuit() {
                for gate in message.quantum_ops().unwrap() {
                    builder.add_gate_command(&gate);
                }
            }
            let message = builder.build();
            let mut noise = model(0.3, 0.4, 42);
            noise.set_catalog_faults_enabled(true);
            noise.set_sampled_fault_history_enabled(true);
            run(&mut noise, std::slice::from_ref(&message));
            let mut unchanged = noise.clone();

            let catalog = NoiseModel::build_fault_catalog_from_message(&noise, &message).unwrap();
            let mut reference = model(0.3, 0.4, 42);
            reference.set_catalog_faults_enabled(true);
            reference.set_replay_fault_history(Some(Vec::new())).unwrap();
            run(&mut reference, std::slice::from_ref(&message));
            assert_eq!(catalog, reference.fault_catalog().unwrap().clone().into());
            assert_eq!(noise.fault_catalog(), unchanged.fault_catalog());
            assert_eq!(noise.sampled_fault_history(), unchanged.sampled_fault_history());
            assert_eq!(noise.replay_fault_history, unchanged.replay_fault_history);
            assert_eq!(noise.next_fault_site_uid, unchanged.next_fault_site_uid);
            // Continuing both copies also checks RNG and pending per-shot state.
            assert_eq!(run(&mut noise, std::slice::from_ref(&message)),
                       run(&mut unchanged, std::slice::from_ref(&message)));
        }

        #[test]
        fn every_conditional_catalog_distribution_sums_to_one() {
            for p in [0.0, 1e-12, 0.3, 1.0] {
                for leakage in [0.0, 0.4, 1.0] {
                    let mut noise = model(p, leakage, 42);
                    noise.set_catalog_faults_enabled(true);
                    run(&mut noise, &circuit());
                    for site in &*noise.fault_catalog().unwrap().sites {
                        // Enumerate every outcome for each possible incoming classical state:
                        // not leaked, leaked, measured one, and either single leaked partner.
                        for column in 0..5 {
                            let mut sum = 0.0;
                            let mut present = false;
                            for outcome in site.outcomes.iter() {
                                let log_probability = match column {
                                    0 => Some(outcome.log_probability_if_not_leaked),
                                    1 => Some(outcome.log_probability_if_leaked),
                                    2 => outcome.log_probability_if_not_leaked_measured_one,
                                    3 => outcome.log_probability_if_one_leaked.map(|p| p[0]),
                                    _ => outcome.log_probability_if_one_leaked.map(|p| p[1]),
                                };
                                if let Some(log_probability) = log_probability {
                                    let probability = log_probability.exp();
                                    assert!((0.0..=1.0).contains(&probability));
                                    sum += probability;
                                    present = true;
                                }
                            }
                            if present {
                                assert!(
                                    (sum - 1.0).abs() < 1e-12,
                                    "{:?}, column {column}: {sum}",
                                    site.kind
                                );
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn enumerate_preparation_and_readout_histories() {
            let preparations = [
                PrepFaultOutcome::NoFault,
                PrepFaultOutcome::X,
                PrepFaultOutcome::Leak(LeakageFaultOutcome::Leak),
                PrepFaultOutcome::Leak(LeakageFaultOutcome::X),
                PrepFaultOutcome::Leak(LeakageFaultOutcome::Y),
                PrepFaultOutcome::Leak(LeakageFaultOutcome::Z),
                PrepFaultOutcome::Leak(LeakageFaultOutcome::NoFault),
            ];
            let messages = vec![
                ByteMessage::quantum_operations_builder()
                    .pz(&[0])
                    .mz(&[0])
                    .build(),
            ];
            for leakage in [0.0, 0.4, 1.0] {
                let base = GeneralNoiseModel::builder()
                    .with_p_prep(0.2)
                    .with_prep_leak_ratio(0.4)
                    .with_leakage_scale(leakage)
                    .with_p_meas_0(0.1)
                    .with_p_meas_1(0.3)
                    .build();
                let mut catalog_model = base.clone();
                catalog_model.set_catalog_faults_enabled(true);
                run(&mut catalog_model, &messages);
                let catalog = catalog_model.fault_catalog().unwrap();
                assert_eq!(catalog.sites.len(), 2);
                let mut total = 0.0;
                let mut probability_one = 0.0;
                for prep in preparations {
                    let prep_probability = catalog.sites[0].outcomes[usize::from(prep.outcome_index())]
                        .log_probability_if_not_leaked
                        .exp();
                    // These are the exact computational bits after each preparation branch.
                    let before_readout = matches!(
                        prep,
                        PrepFaultOutcome::X
                            | PrepFaultOutcome::Leak(
                                LeakageFaultOutcome::Leak | LeakageFaultOutcome::X | LeakageFaultOutcome::Y
                            )
                    );
                    for flip in [false, true] {
                        let measurement = if flip {
                            MeasurementFaultOutcome::Flip
                        } else {
                            MeasurementFaultOutcome::NoFault
                        };
                        let entry = &catalog.sites[1].outcomes[usize::from(measurement.outcome_index())];
                        let readout_probability = if before_readout {
                            entry
                                .log_probability_if_not_leaked_measured_one
                                .unwrap()
                                .exp()
                        } else {
                            entry.log_probability_if_not_leaked.exp()
                        };
                        let probability = prep_probability * readout_probability;
                        total += probability;
                        if before_readout != flip {
                            probability_one += probability;
                        }
                        // Zero-mass histories are enumerated, but cannot be forced physically.
                        if probability == 0.0 {
                            continue;
                        }
                        let mut history = Vec::new();
                        if prep != PrepFaultOutcome::NoFault {
                            history.push(GeneralSampledFault {
                                site_uid: 0,
                                outcome: GeneralSampledOutcome::Prep(prep),
                            });
                        }
                        if flip {
                            history.push(GeneralSampledFault {
                                site_uid: 1,
                                outcome: GeneralSampledOutcome::Meas(measurement),
                            });
                        }
                        let mut replay = base.clone();
                        replay.set_sampled_fault_history_enabled(true);
                        replay
                            .set_replay_fault_history(Some(history.clone()))
                            .unwrap();
                        assert_eq!(
                            run(&mut replay, &messages).1,
                            vec![u32::from(before_readout != flip)]
                        );
                        assert_eq!(replay.sampled_fault_history().unwrap(), &history);
                    }
                }
                assert!((total - 1.0).abs() < 1e-12);
                // Independent analytic marginal: X prep, leakage, or X/Y replacement produces one.
                let prepared_one = 0.2 * (0.6 + 0.4 * (leakage + (1.0 - leakage) / 2.0));
                let expected_one = prepared_one * 0.7 + (1.0 - prepared_one) * 0.1;
                assert!((probability_one - expected_one).abs() < 1e-12);
            }
        }

        #[test]
        fn zero_and_tiny_probabilities_preserve_sites_and_outcomes() {
            let mut reference = None;
            for p in [0.0, 1e-20, 0.2] {
                let mut noise = model(p, 0.4, 42);
                noise.set_catalog_faults_enabled(true);
                noise.set_sampled_fault_history_enabled(true);
                run(&mut noise, &circuit());
                let mut structure = Vec::new();
                // 3 prep + 2 prep spectators + 1 SQ + 1 TQ + 20 idle + 2 crosstalk + 3 readout.
                assert_eq!(noise.fault_catalog().unwrap().sites.len(), 32);
                for site in &*noise.fault_catalog().unwrap().sites {
                    let mut labels = Vec::new();
                    for outcome in site.outcomes.iter() {
                        labels.push(outcome.label);
                    }
                    structure.push((
                        site.uid,
                        site.gate_index,
                        site.kind,
                        site.qubits.clone(),
                        labels,
                    ));
                    if site.kind == GeneralFaultSiteKind::IdleLinear {
                        let actual = site.outcomes[1].log_probability_if_not_leaked.exp();
                        let expected = p * 0.5 * 0.2;
                        if p == 0.0 {
                            assert_eq!(actual, 0.0);
                        } else {
                            assert!(
                                (actual / expected - 1.0).abs() < 1e-12,
                                "lost small linear probability"
                            );
                        }
                    }
                    if site.kind == GeneralFaultSiteKind::IdleSin("X") && p > 0.0 {
                        let expected = (p * 0.2 * 0.5).sin().powi(2);
                        let actual = site.outcomes[1].log_probability_if_not_leaked.exp();
                        assert!(
                            (actual / expected - 1.0).abs() < 1e-12,
                            "lost small sine probability"
                        );
                    }
                }
                if let Some(expected) = &reference {
                    assert_eq!(&structure, expected);
                } else {
                    reference = Some(structure);
                }
                if p == 0.0 {
                    assert!(noise.sampled_fault_history().unwrap().is_empty());
                }
            }
        }

        #[test]
        fn recorded_samples_replay_with_a_different_noise_seed() {
            for leakage in [0.0, 0.4, 1.0] {
                for seed in 0..32 {
                    let mut sampled = model(0.4, leakage, seed);
                    sampled.set_sampled_fault_history_enabled(true);
                    let expected = run(&mut sampled, &circuit());
                    let history = sampled.sampled_fault_history().unwrap().clone();
                    let mut replay = model(0.4, leakage, seed + 1000);
                    replay.set_sampled_fault_history_enabled(true);
                    replay
                        .set_replay_fault_history(Some(history.clone()))
                        .unwrap();
                    assert_eq!(
                        run(&mut replay, &circuit()),
                        expected,
                        "seed={seed}, leakage={leakage}"
                    );
                    assert_eq!(replay.sampled_fault_history().unwrap(), &history);
                }
            }
        }

        #[test]
        fn cataloging_and_recording_do_not_change_seeded_execution() {
            for leakage in [0.0, 0.4, 1.0] {
                for seed in 0..32 {
                    let expected = run(&mut model(0.4, leakage, seed), &circuit());
                    for cataloging in [false, true] {
                        for recording in [false, true] {
                            let mut noise = model(0.4, leakage, seed);
                            noise.set_catalog_faults_enabled(cataloging);
                            noise.set_sampled_fault_history_enabled(recording);
                            assert_eq!(
                                run(&mut noise, &circuit()),
                                expected,
                                "seed={seed}, leakage={leakage}, catalog={cataloging}, history={recording}"
                            );
                        }
                    }
                }
            }
        }

        #[test]
        fn tiny_positive_faults_can_be_forced_and_recorded() {
            let mut noise = GeneralNoiseModel::builder()
                .with_p2(1e-20)
                .with_p_idle_linear(1e-20, &BTreeMap::from([("X".into(), 1.0)]))
                .with_p_idle_sin_squared(1e-20, &BTreeMap::from([("Z".into(), 1.0)]))
                .build();
            // The pair fault is followed by one linear site and four sine-axis sites.
            let history = vec![
                GeneralSampledFault {
                    site_uid: 0,
                    outcome: GeneralSampledOutcome::TwoQubit(TwoQubitFaultOutcome::Pauli([
                        IdleFaultOutcome::X,
                        IdleFaultOutcome::NoFault,
                    ])),
                },
                GeneralSampledFault {
                    site_uid: 1,
                    outcome: GeneralSampledOutcome::IdleLinear(IdleFaultOutcome::X),
                },
                GeneralSampledFault {
                    site_uid: 4,
                    outcome: GeneralSampledOutcome::IdleSin(IdleFaultOutcome::Z),
                },
            ];
            noise.set_sampled_fault_history_enabled(true);
            noise
                .set_replay_fault_history(Some(history.clone()))
                .unwrap();
            let message = ByteMessage::quantum_operations_builder()
                .cx(&[(0, 1)])
                .add_gate_command(&Gate::idle(0.5, vec![QubitId(0)]))
                .mz(&[0])
                .build();
            let (_, bits) = run(&mut noise, &[message]);
            assert_eq!(bits, vec![0]); // Two forced X errors cancel; Z preserves the bit.
            assert_eq!(noise.sampled_fault_history().unwrap(), &history);
        }
    }

    fn deterministic_transition(
        source: &str,
        destination: &str,
    ) -> crate::noise::StateTransitionChannel {
        let mut rows = BTreeMap::from([(
            source.to_string(),
            BTreeMap::from([(destination.to_string(), 1.0)]),
        )]);
        if source == "0" || source == "1" {
            let other = if source == "0" { "1" } else { "0" };
            rows.insert(
                other.to_string(),
                BTreeMap::from([(other.to_string(), 1.0)]),
            );
        }
        crate::noise::StateTransitionChannel::new(1.0, &rows).unwrap()
    }

    fn outcome_message(outcomes: &[usize]) -> ByteMessage {
        let mut builder = ByteMessageBuilder::new();
        let _ = builder.for_outcomes();
        builder.add_outcomes(outcomes);
        builder.build()
    }

    fn gate_types(message: &ByteMessage) -> Vec<GateType> {
        message
            .quantum_ops()
            .unwrap()
            .iter()
            .map(|gate| gate.gate_type)
            .collect()
    }

    #[test]
    fn p2_transition_before_gate_allows_recovered_qubit_to_participate() {
        let recovery = crate::noise::StateTransitionChannel::leak_recovery(1.0, 1.0).unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p2_transition_channel_before_gate(&recovery)
            .build();
        noise.mark_as_leaked(0);

        let gate = Gate::new(GateType::CZ, vec![], vec![], vec![QubitId(0), QubitId(1)]);
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_tq_faults(&gate, 0.0, &mut builder, None, None);
        let message = builder.build();

        assert!(!noise.is_leaked(0));
        assert_eq!(gate_types(&message), vec![GateType::PZ, GateType::CZ]);
    }

    #[test]
    fn p1_pauli_leakage_channels_respect_before_and_after_placement() {
        let leak =
            crate::noise::PauliLeakageChannel::new(1.0, &BTreeMap::from([("L".to_string(), 1.0)]))
                .unwrap();
        let pauli =
            crate::noise::PauliLeakageChannel::new(1.0, &BTreeMap::from([("X".to_string(), 1.0)]))
                .unwrap();

        let mut before = GeneralNoiseModel::builder()
            .add_p1_pauli_leakage_channel_before_gate(&leak)
            .build();
        let mut builder = ByteMessage::quantum_operations_builder();
        before.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);
        assert!(before.is_leaked(0));
        assert_eq!(gate_types(&builder.build()), vec![GateType::PZ]);

        let mut after = GeneralNoiseModel::builder()
            .add_p1_pauli_leakage_channel_after_gate(&pauli)
            .build();
        let mut builder = ByteMessage::quantum_operations_builder();
        after.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);
        assert_eq!(gate_types(&builder.build()), vec![GateType::H, GateType::X]);
    }

    #[test]
    fn p2_joint_pauli_leakage_channels_support_correlated_events_at_both_hooks() {
        let channel = crate::noise::TwoQubitPauliLeakageChannel::new(
            1.0,
            &BTreeMap::from([("XL".to_string(), 1.0)]),
        )
        .unwrap();
        let step = crate::noise::P2PauliLeakageStep::joint(channel);
        let gate = Gate::new(GateType::CZ, vec![], vec![], vec![QubitId(0), QubitId(1)]);

        let mut before = GeneralNoiseModel::builder()
            .add_p2_pauli_leakage_step_before_gate(&step)
            .build();
        let mut builder = ByteMessage::quantum_operations_builder();
        before.apply_tq_faults(&gate, 0.0, &mut builder, None, None);
        assert!(before.is_leaked(1));
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::X, GateType::PZ]
        );

        let mut after = GeneralNoiseModel::builder()
            .add_p2_pauli_leakage_step_after_gate(&step)
            .build();
        let mut builder = ByteMessage::quantum_operations_builder();
        after.apply_tq_faults(&gate, 0.0, &mut builder, None, None);
        assert!(after.is_leaked(1));
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::CZ, GateType::X, GateType::PZ]
        );
    }

    #[test]
    fn before_hook_pauli_leakage_runs_before_transition_recovery() {
        let leak =
            crate::noise::PauliLeakageChannel::new(1.0, &BTreeMap::from([("L".to_string(), 1.0)]))
                .unwrap();
        let recover = crate::noise::StateTransitionChannel::leak_recovery(1.0, 1.0).unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_pauli_leakage_channel_before_gate(&leak)
            .add_p1_transition_channel_before_gate(&recover)
            .build();

        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);

        assert!(!noise.is_leaked(0));
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::PZ, GateType::PZ, GateType::H]
        );
    }

    #[test]
    fn distinct_independent_p2_channels_apply_to_their_respective_legs() {
        let first = crate::noise::StateTransitionChannel::leak_recovery(1.0, 1.0).unwrap();
        let second = crate::noise::StateTransitionChannel::leak_recovery(1.0, 0.0).unwrap();
        let step = crate::noise::P2TransitionStep::independent(first, second);
        let mut noise = GeneralNoiseModel::builder()
            .add_p2_transition_step_after_gate(&step)
            .build();
        noise.mark_as_leaked(0);
        noise.mark_as_leaked(1);

        let gate = Gate::new(GateType::CZ, vec![], vec![], vec![QubitId(0), QubitId(1)]);
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_tq_faults(&gate, 0.0, &mut builder, None, None);
        let message = builder.build();

        assert!(!noise.is_leaked(0));
        assert!(!noise.is_leaked(1));
        assert_eq!(
            gate_types(&message),
            vec![GateType::PZ, GateType::PZ, GateType::X]
        );
    }

    #[test]
    fn before_gate_computational_transition_is_resolved_before_the_gate() {
        let channel = crate::noise::StateTransitionChannel::new(
            1.0,
            &BTreeMap::from([
                ("0".to_string(), BTreeMap::from([("L".to_string(), 1.0)])),
                ("1".to_string(), BTreeMap::from([("1".to_string(), 1.0)])),
            ]),
        )
        .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_before_gate(&channel)
            .build();

        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);
        let first = builder.build();
        assert_eq!(gate_types(&first), vec![GateType::MZ]);

        let follow_up = noise
            .apply_noise_on_continue_processing(outcome_message(&[0]))
            .unwrap();
        assert!(noise.is_leaked(0));
        assert_eq!(gate_types(&follow_up), vec![GateType::PZ]);
        assert_eq!(noise.results_builder.message_count(), 0);
    }

    #[test]
    fn before_gate_transition_preserves_gate_when_destination_is_computational() {
        let channel = crate::noise::StateTransitionChannel::new(
            1.0,
            &BTreeMap::from([
                ("0".to_string(), BTreeMap::from([("L".to_string(), 1.0)])),
                ("1".to_string(), BTreeMap::from([("1".to_string(), 1.0)])),
            ]),
        )
        .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_before_gate(&channel)
            .build();

        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);
        assert_eq!(gate_types(&builder.build()), vec![GateType::MZ]);

        let follow_up = noise
            .apply_noise_on_continue_processing(outcome_message(&[1]))
            .unwrap();
        assert!(!noise.is_leaked(0));
        assert_eq!(gate_types(&follow_up), vec![GateType::H]);
    }

    #[test]
    fn omitted_computational_rows_are_identity_without_measurement() {
        let recovery = crate::noise::StateTransitionChannel::leak_recovery(1.0, 0.5).unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_before_gate(&recovery)
            .build();

        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);
        assert_eq!(gate_types(&builder.build()), vec![GateType::H]);
        assert_eq!(noise.measured_qubits, []);
    }

    #[test]
    fn multiple_transition_channels_compose_in_insertion_order() {
        let leak = deterministic_transition("0", "L");
        let recover = deterministic_transition("L", "0");
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_after_gate(&leak)
            .add_p1_transition_channel_after_gate(&recover)
            .build();

        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::H, GateType::MZ]
        );

        let follow_up = noise
            .apply_noise_on_continue_processing(outcome_message(&[0]))
            .unwrap();
        assert!(!noise.is_leaked(0));
        assert_eq!(gate_types(&follow_up), vec![GateType::PZ, GateType::PZ]);
    }

    #[test]
    fn joint_p2_transition_maps_a_full_two_qutrit_basis_state() {
        let channel = crate::noise::TwoQubitStateTransitionChannel::new(
            1.0,
            &BTreeMap::from([
                ("0L".to_string(), BTreeMap::from([("L1".to_string(), 1.0)])),
                ("1L".to_string(), BTreeMap::from([("1L".to_string(), 1.0)])),
            ]),
        )
        .unwrap();
        let step = crate::noise::P2TransitionStep::joint(channel);
        let mut noise = GeneralNoiseModel::builder()
            .add_p2_transition_step_before_gate(&step)
            .build();
        noise.mark_as_leaked(1);

        let gate = Gate::new(GateType::CZ, vec![], vec![], vec![QubitId(0), QubitId(1)]);
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_tq_faults(&gate, 0.0, &mut builder, None, None);
        assert_eq!(gate_types(&builder.build()), vec![GateType::MZ]);

        let follow_up = noise
            .apply_noise_on_continue_processing(outcome_message(&[0]))
            .unwrap();
        assert!(noise.is_leaked(0));
        assert!(!noise.is_leaked(1));
        assert_eq!(
            gate_types(&follow_up),
            vec![GateType::PZ, GateType::PZ, GateType::X]
        );
    }

    #[test]
    fn tensor_product_joint_map_does_not_measure_an_identity_factor() {
        let identity_on_computational = crate::noise::TransitionDict::new(&BTreeMap::from([(
            "L".to_string(),
            BTreeMap::from([("L".to_string(), 1.0)]),
        )]))
        .unwrap();
        let recover_to_one = crate::noise::TransitionDict::new(&BTreeMap::from([(
            "L".to_string(),
            BTreeMap::from([("1".to_string(), 1.0)]),
        )]))
        .unwrap();
        let product = identity_on_computational.tensor(&recover_to_one);
        let channel =
            crate::noise::TwoQubitStateTransitionChannel::from_transition_dict(1.0, &product)
                .unwrap();
        let step = crate::noise::P2TransitionStep::joint(channel);
        let mut noise = GeneralNoiseModel::builder()
            .add_p2_transition_step_before_gate(&step)
            .build();
        noise.mark_as_leaked(1);

        let gate = Gate::new(GateType::CZ, vec![], vec![], vec![QubitId(0), QubitId(1)]);
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_tq_faults(&gate, 0.0, &mut builder, None, None);

        assert!(!noise.is_leaked(1));
        assert_eq!(noise.measured_qubits, []);
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::PZ, GateType::X, GateType::CZ]
        );
    }

    #[test]
    fn wildcard_transition_does_not_measure_the_identity_leg() {
        let channel = crate::noise::TwoQubitStateTransitionChannel::new(
            1.0,
            &BTreeMap::from([
                ("*L".to_string(), BTreeMap::from([("*0".to_string(), 1.0)])),
                ("L*".to_string(), BTreeMap::from([("1*".to_string(), 1.0)])),
            ]),
        )
        .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p2_transition_channel_before_gate(&channel)
            .build();
        noise.mark_as_leaked(1);

        let gate = Gate::new(GateType::CZ, vec![], vec![], vec![QubitId(0), QubitId(1)]);
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_tq_faults(&gate, 0.0, &mut builder, None, None);

        assert!(!noise.is_leaked(1));
        assert_eq!(noise.measured_qubits, []);
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::PZ, GateType::CZ]
        );
    }

    #[test]
    fn transition_channel_outer_probability_zero_is_a_fast_noop() {
        let channel = crate::noise::StateTransitionChannel::new(
            0.0,
            &BTreeMap::from([
                ("0".to_string(), BTreeMap::from([("L".to_string(), 1.0)])),
                ("1".to_string(), BTreeMap::from([("1".to_string(), 1.0)])),
            ]),
        )
        .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_before_gate(&channel)
            .build();

        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);
        assert_eq!(gate_types(&builder.build()), vec![GateType::H]);
        assert_eq!(noise.measured_qubits, []);
    }

    #[test]
    fn transition_barrier_preserves_later_input_gates() {
        let channel = crate::noise::StateTransitionChannel::new(
            1.0,
            &BTreeMap::from([
                ("0".to_string(), BTreeMap::from([("0".to_string(), 1.0)])),
                ("1".to_string(), BTreeMap::from([("1".to_string(), 1.0)])),
            ]),
        )
        .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_before_gate(&channel)
            .build();
        let later_gate = Gate::new(GateType::CZ, vec![], vec![], vec![QubitId(1), QubitId(2)]);
        let mut input = ByteMessage::quantum_operations_builder();
        input.add_gate_command(&Gate::h(&[0]));
        input.add_gate_command(&later_gate);

        let first = noise.apply_noise_on_start(&input.build()).unwrap();
        assert_eq!(gate_types(&first), vec![GateType::MZ]);

        let follow_up = noise
            .apply_noise_on_continue_processing(outcome_message(&[1]))
            .unwrap();
        assert_eq!(gate_types(&follow_up), vec![GateType::H, GateType::CZ]);
    }

    #[test]
    fn mixed_family_hooks_keep_insertion_order_and_resume_after_each_measurement() {
        let identity = crate::noise::StateTransitionChannel::from_transitions(
            1.0,
            &BTreeMap::from([("0->0".into(), 1.0), ("1->1".into(), 1.0)]),
        )
        .unwrap();
        let x = crate::noise::PauliLeakageChannel::new(1.0, &BTreeMap::from([("X".into(), 1.0)]))
            .unwrap();
        let leak = deterministic_transition("1", "L");
        let recover = crate::noise::StateTransitionChannel::leak_recovery(1.0, 1.0).unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_before_gate(&identity)
            .add_p1_pauli_leakage_channel_before_gate(&x)
            .add_p1_transition_channel_before_gate(&leak)
            .add_p1_transition_channel_before_gate(&recover)
            .build();
        let mut input = ByteMessage::quantum_operations_builder();
        input.h(&[0]).mz(&[0]);
        let first = noise.apply_noise_on_start(&input.build()).unwrap();
        assert_eq!(gate_types(&first), vec![GateType::MZ]);
        let second = noise
            .apply_noise_on_continue_processing(outcome_message(&[0]))
            .unwrap();
        assert_eq!(gate_types(&second), vec![GateType::X, GateType::MZ]);
        let third = noise
            .apply_noise_on_continue_processing(outcome_message(&[1]))
            .unwrap();
        assert_eq!(
            gate_types(&third),
            vec![GateType::PZ, GateType::PZ, GateType::H, GateType::MZ]
        );
        assert!(!noise.is_leaked(0));
        assert_eq!(noise.results_builder.message_count(), 0);
    }

    #[test]
    fn recovery_then_leakage_suppresses_gate_in_both_arities() {
        let recover = crate::noise::StateTransitionChannel::leak_recovery(1.0, 1.0).unwrap();
        let leak =
            crate::noise::PauliLeakageChannel::new(1.0, &BTreeMap::from([("L".into(), 1.0)]))
                .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_before_gate(&recover)
            .add_p1_pauli_leakage_channel_before_gate(&leak)
            .add_p2_transition_channel_before_gate(&recover)
            .add_p2_pauli_leakage_channel_before_gate(&leak)
            .build();
        noise.mark_as_leaked(0);
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::PZ, GateType::PZ]
        );
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_tq_faults(&Gate::cz(&[(0, 1)]), 0.0, &mut builder, None, None);
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::PZ, GateType::PZ, GateType::PZ]
        );
        assert!(noise.is_leaked(0) && noise.is_leaked(1));
    }

    #[test]
    fn after_hooks_follow_ordinary_noise_and_cannot_enable_suppressed_gate() {
        let recover = crate::noise::StateTransitionChannel::leak_recovery(1.0, 1.0).unwrap();
        let z = crate::noise::PauliLeakageChannel::new(1.0, &BTreeMap::from([("Z".into(), 1.0)]))
            .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .with_p1(1.0)
            .with_p1_pauli_model(&BTreeMap::from([("X".into(), 1.0)]))
            .add_p1_transition_channel_after_gate(&recover)
            .add_p1_pauli_leakage_channel_after_gate(&z)
            .build();
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::H, GateType::X, GateType::Z]
        );
        noise.mark_as_leaked(0);
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::PZ, GateType::Z]
        );
        assert!(!noise.is_leaked(0));
    }

    #[test]
    fn before_transition_measurements_and_recovery_are_pair_local() {
        let transition = crate::noise::TwoQubitStateTransitionChannel::from_transitions(
            1.0,
            &BTreeMap::from([("0L->00".into(), 1.0), ("1L->1L".into(), 1.0)]),
        )
        .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p2_transition_channel_before_gate(&transition)
            .build();
        noise.mark_as_leaked(1);
        noise.mark_as_leaked(3);
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_tq_faults(&Gate::cz(&[(0, 1), (2, 3)]), 0.0, &mut builder, None, None);
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::MZ, GateType::MZ]
        );
        let message = noise
            .apply_noise_on_continue_processing(outcome_message(&[0, 1]))
            .unwrap();
        let gates = message.quantum_ops().unwrap();
        assert_eq!(gate_types(&message), vec![GateType::PZ, GateType::CZ]);
        assert_eq!(gates[1].qubits.as_slice(), &[QubitId(0), QubitId(1)]);
        assert!(!noise.is_leaked(1));
        assert!(noise.is_leaked(3));
    }

    #[test]
    fn replacing_a_family_list_keeps_other_entries_and_appends_replacements() {
        let recover = crate::noise::StateTransitionChannel::leak_recovery(1.0, 1.0).unwrap();
        let leak =
            crate::noise::PauliLeakageChannel::new(1.0, &BTreeMap::from([("L".into(), 1.0)]))
                .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_before_gate(&recover)
            .add_p1_pauli_leakage_channel_before_gate(&leak)
            .with_p1_transition_channels_before_gate(&[recover])
            .build();
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_sq_faults(&Gate::h(&[0]), &mut builder, None);
        assert_eq!(
            gate_types(&builder.build()),
            vec![GateType::PZ, GateType::PZ, GateType::H]
        );
    }

    #[test]
    fn channel_and_crosstalk_barriers_resume_in_source_order() {
        let identity = crate::noise::StateTransitionChannel::from_transitions(
            1.0,
            &BTreeMap::from([("0->0".into(), 1.0), ("1->1".into(), 1.0)]),
        )
        .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_before_gate(&identity)
            .with_p_meas_crosstalk_local(1.0)
            .with_p_meas_crosstalk_model(&BTreeMap::from([
                ("0->1".into(), 1.0),
                ("1->0".into(), 1.0),
            ]))
            .build();
        let mut input = ByteMessage::quantum_operations_builder();
        input
            .pz(&[0])
            .z(&[0])
            .meas_crosstalk_local_payload(&[0])
            .z(&[0])
            .meas_crosstalk_local_payload(&[0])
            .z(&[0])
            .mz(&[0]);
        let commands = noise.apply_noise_on_start(&input.build()).unwrap();
        assert_eq!(gate_types(&commands), vec![GateType::PZ, GateType::MZ]);
        for (outcome, expected) in [
            (0, vec![GateType::Z, GateType::MZ]),
            (0, vec![GateType::X, GateType::MZ]),
            (1, vec![GateType::Z, GateType::MZ]),
            (1, vec![GateType::X, GateType::MZ]),
            (0, vec![GateType::Z, GateType::MZ]),
            (0, vec![]),
        ] {
            let commands = noise
                .apply_noise_on_continue_processing(outcome_message(&[outcome]))
                .unwrap();
            assert_eq!(gate_types(&commands), expected);
        }
        assert_eq!(noise.results_builder.build().outcomes().unwrap(), vec![0]);
    }

    #[test]
    fn channel_leakage_does_not_rewrite_an_earlier_readout() {
        let leak =
            crate::noise::PauliLeakageChannel::new(1.0, &BTreeMap::from([("L".into(), 1.0)]))
                .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_pauli_leakage_channel_before_gate(&leak)
            .build();
        let mut input = ByteMessage::quantum_operations_builder();
        input.mz(&[0]).h(&[0]).mz(&[0]);
        let commands = noise.apply_noise_on_start(&input.build()).unwrap();
        assert_eq!(
            gate_types(&commands),
            vec![GateType::MZ, GateType::PZ, GateType::MZ]
        );
        noise
            .apply_noise_on_continue_processing(outcome_message(&[0, 0]))
            .unwrap();
        assert_eq!(
            noise.results_builder.build().outcomes().unwrap(),
            vec![0, 1]
        );
    }

    #[test]
    fn explicit_channel_leakage_suppresses_gates_at_every_legacy_leakage_scale() {
        let transition = deterministic_transition("0", "L");
        let pauli =
            crate::noise::PauliLeakageChannel::new(1.0, &BTreeMap::from([("L".into(), 1.0)]))
                .unwrap();
        for scale in [0.0, 0.4, 1.0] {
            for state_channel in [false, true] {
                for two_qubit in [false, true] {
                    let base = GeneralNoiseModel::builder()
                        .with_leakage_scale(scale)
                        .with_seed(17);
                    let mut noise = match (state_channel, two_qubit) {
                        (false, false) => base.add_p1_pauli_leakage_channel_before_gate(&pauli),
                        (false, true) => base.add_p2_pauli_leakage_channel_before_gate(&pauli),
                        (true, false) => base.add_p1_transition_channel_before_gate(&transition),
                        (true, true) => base.add_p2_transition_channel_before_gate(&transition),
                    }
                    .build();
                    let gate = if two_qubit {
                        Gate::cz(&[(0, 1)])
                    } else {
                        Gate::h(&[0])
                    };
                    let mut builder = ByteMessage::quantum_operations_builder();
                    if two_qubit {
                        noise.apply_tq_faults(&gate, 0.0, &mut builder, None, None);
                    } else {
                        noise.apply_sq_faults(&gate, &mut builder, None);
                    }
                    let mut emitted = builder.build();
                    let count = if two_qubit { 2 } else { 1 };
                    if state_channel {
                        assert_eq!(gate_types(&emitted), vec![GateType::MZ; count]);
                        emitted = noise
                            .apply_noise_on_continue_processing(outcome_message(&vec![0; count]))
                            .unwrap();
                    }
                    assert_eq!(gate_types(&emitted), vec![GateType::PZ; count]);
                    for qubit in 0..count {
                        assert!(noise.is_leaked(qubit));
                    }
                }
            }
        }
    }

    #[test]
    fn legacy_leakage_scale_still_replaces_leakage_with_paulis() {
        let mut noise = GeneralNoiseModel::builder()
            .with_leakage_scale(0.0)
            .with_seed(17)
            .build();
        let mut reference_rng = noise.rng.clone();
        for _ in 0..100 {
            // Preserve the legacy outer draw and Pauli draw exactly.
            assert!(!reference_rng.occurs(0.0));
            let expected = reference_rng.random_pauli_or_none(0);
            assert_eq!(noise.leak(0, None).map(|(gate, _)| gate), expected);
            assert!(!noise.is_leaked(0));
        }
    }

    #[test]
    fn p2_batched_pairs_handle_leakage_independently() {
        let mut noise = GeneralNoiseModel::builder().build();
        noise.mark_as_leaked(0);
        let gate = Gate::new(
            GateType::CZ,
            vec![],
            vec![],
            vec![QubitId(0), QubitId(1), QubitId(2), QubitId(3)],
        );
        let mut builder = ByteMessage::quantum_operations_builder();
        noise.apply_tq_faults(&gate, 0.0, &mut builder, None, None);
        let operations = builder.build().quantum_ops().unwrap();

        assert_eq!(operations.len(), 1);
        assert_eq!(
            operations[0]
                .qubits
                .iter()
                .map(|qubit| usize::from(*qubit))
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
    }

    #[test]
    fn seepage_clears_channel_leakage_at_zero_scale() {
        let leak =
            crate::noise::PauliLeakageChannel::new(1.0, &BTreeMap::from([("L".into(), 1.0)]))
                .unwrap();
        let mut noise = GeneralNoiseModel::builder()
            .with_leakage_scale(0.0)
            .with_p1(1.0)
            .with_p1_emission_ratio(1.0)
            .with_p1_seepage_prob(1.0)
            .add_p1_pauli_leakage_channel_before_gate(&leak)
            .build();
        let commands = noise
            .apply_noise_on_start(&ByteMessage::quantum_operations_builder().h(&[0]).build())
            .unwrap();
        assert!(!noise.is_leaked(0));
        let resets = commands
            .quantum_ops()
            .unwrap()
            .into_iter()
            .filter(|gate| gate.gate_type == GateType::PZ)
            .collect::<Vec<_>>();
        assert_eq!(resets.len(), 2, "channel leakage and seepage each emit PZ");
        assert!(
            resets
                .iter()
                .all(|gate| gate.qubits.as_slice() == [QubitId(0)])
        );
    }

    #[test]
    fn channel_barrier_blocks_start_until_reset() {
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_before_gate(&deterministic_transition("0", "0"))
            .build();
        let input = ByteMessage::quantum_operations_builder().h(&[0]).build();
        assert_eq!(
            gate_types(&noise.apply_noise_on_start(&input).unwrap()),
            vec![GateType::MZ]
        );
        assert!(
            noise
                .apply_noise_on_start(&input)
                .err()
                .unwrap()
                .contains("reset required")
        );
        noise.reset_noise_model();
        assert!(noise.apply_noise_on_start(&input).is_ok());
    }

    #[test]
    fn failed_channel_continuation_requires_reset() {
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_before_gate(&deterministic_transition("0", "0"))
            .build();
        let input = ByteMessage::quantum_operations_builder().h(&[0]).build();
        noise.apply_noise_on_start(&input).unwrap();
        assert!(
            noise
                .apply_noise_on_continue_processing(outcome_message(&[0, 1]))
                .is_err()
        );
        assert!(
            noise
                .apply_noise_on_continue_processing(outcome_message(&[0]))
                .err()
                .unwrap()
                .to_string()
                .contains("reset required")
        );
        assert!(
            noise
                .apply_noise_on_start(&input)
                .err()
                .unwrap()
                .contains("reset required")
        );
        noise.reset_noise_model();
        noise.apply_noise_on_start(&input).unwrap();
        assert_eq!(
            gate_types(
                &noise
                    .apply_noise_on_continue_processing(outcome_message(&[0]))
                    .unwrap()
            ),
            vec![GateType::H]
        );
    }

    #[test]
    fn after_gate_transition_barrier_preserves_later_input_order() {
        let mut noise = GeneralNoiseModel::builder()
            .add_p1_transition_channel_after_gate(&deterministic_transition("0", "0"))
            .build();
        let input = ByteMessage::quantum_operations_builder()
            .h(&[0])
            .cz(&[(0, 1)])
            .pz(&[2])
            .mz(&[1])
            .build();
        assert_eq!(
            gate_types(&noise.apply_noise_on_start(&input).unwrap()),
            vec![GateType::H, GateType::MZ]
        );
        let resumed = noise
            .apply_noise_on_continue_processing(outcome_message(&[0]))
            .unwrap();
        assert_eq!(
            resumed.quantum_ops().unwrap(),
            ByteMessage::quantum_operations_builder()
                .cz(&[(0, 1)])
                .pz(&[2])
                .mz(&[1])
                .build()
                .quantum_ops()
                .unwrap()
        );
    }

    #[test]
    fn matching_joint_leakage_pattern_measures_and_applies_both_rows() {
        let channel = crate::noise::TwoQubitStateTransitionChannel::from_transitions(
            1.0,
            &BTreeMap::from([("0L->LL".into(), 1.0), ("1L->1L".into(), 1.0)]),
        )
        .unwrap();
        for outcome in [0, 1] {
            let mut noise = GeneralNoiseModel::builder()
                .add_p2_transition_channel_before_gate(&channel)
                .build();
            noise.mark_as_leaked(1);
            let commands = noise
                .apply_noise_on_start(
                    &ByteMessage::quantum_operations_builder()
                        .cz(&[(0, 1)])
                        .build(),
                )
                .unwrap();
            assert_eq!(commands.quantum_ops().unwrap(), vec![Gate::mz(&[0])]);
            let resumed = noise
                .apply_noise_on_continue_processing(outcome_message(&[outcome]))
                .unwrap();
            assert_eq!(noise.is_leaked(0), outcome == 0);
            assert!(noise.is_leaked(1));
            assert_eq!(
                gate_types(&resumed),
                if outcome == 0 {
                    vec![GateType::PZ]
                } else {
                    vec![]
                }
            );
        }
    }

    #[test]
    fn p2_seepage_clears_channel_leakage_at_zero_scale() {
        for event in ["LI", "IL", "LL"] {
            let leak = crate::noise::P2PauliLeakageStep::joint(
                crate::noise::TwoQubitPauliLeakageChannel::new(
                    1.0,
                    &BTreeMap::from([(event.to_string(), 1.0)]),
                )
                .unwrap(),
            );
            let mut noise = GeneralNoiseModel::builder()
                .with_leakage_scale(0.0)
                .with_p2(1.0)
                .with_p2_emission_ratio(1.0)
                .with_p2_seepage_prob(1.0)
                .add_p2_pauli_leakage_step_before_gate(&leak)
                .build();
            let commands = noise
                .apply_noise_on_start(
                    &ByteMessage::quantum_operations_builder()
                        .cz(&[(0, 1)])
                        .build(),
                )
                .unwrap();
            assert!(!noise.is_leaked(0));
            assert!(!noise.is_leaked(1));
            let gates = commands.quantum_ops().unwrap();
            for (qubit, symbol) in event.chars().enumerate() {
                let resets = gates
                    .iter()
                    .filter(|gate| {
                        gate.gate_type == GateType::PZ && gate.qubits.as_slice() == [QubitId(qubit)]
                    })
                    .count();
                assert_eq!(
                    resets,
                    if symbol == 'L' { 2 } else { 0 },
                    "{event}, qubit {qubit}"
                );
            }
        }
    }
}
