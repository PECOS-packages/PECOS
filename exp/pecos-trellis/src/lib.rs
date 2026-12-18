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

//! Trellis dynamic-programming engine for coset-mass decoding.
//!
//! The decoder performs ordered dynamic programming over independent binary
//! fault mechanisms or mutually exclusive multi-outcome factors. Prefixes with
//! identical active detector boundary and logical labels are merged by the
//! configured metric: log-sum-exp preserves degeneracy mass by default, while
//! integer max-log retains the best route. The configured frontier width and
//! log-mass window provide deterministic pruning. Transcendentals come from
//! `libm`, so decode outputs are bit-identical across platforms.
//! This engine is PECOS-native code. `pecos-frontier` checks it against an
//! external reference implementation of the same algorithm class: logical
//! labels and success or no-path agree exactly, while log evidence, per-label
//! masses and the max-log runner-up gap agree within `1e-9`. Separately,
//! committed bitwise snapshots of PECOS's own outputs guard against unintended
//! numeric changes; they are regression pins, not an external contract.
//!
//! The [`bp_trellis`] module provides PECOS's BP-guided configuration and decoder.

pub mod batch;
pub mod bp_trellis;
pub mod factor;
pub mod streaming;

#[cfg(test)]
mod expansion_tests;
#[cfg(test)]
mod incremental_score_tests;
#[cfg(test)]
mod prune_wide_delta_tests;

pub use bp_trellis::{BpTrellisConfig, BpTrellisDecoder};
#[cfg(feature = "experimental-conditional-retirement")]
pub use streaming::{
    ConditionalLinearClassPreview, ConditionalLinearRetirement, ConditionalLogicalClassPreview,
    ConditionalLogicalRetirement, ConditionalLogicalRetirementDecision,
};
pub use streaming::{StreamingMode, StreamingProgress, TrellisStreamingDecoder};

use factor::{FactorModel, NormalizedFactor, Outcome};
use pecos_bp::{BpGraph, BpScratch, min_sum_bp_into};
pub use pecos_decoder_core::dem::SparseDem;
pub use pecos_decoder_core::errors::DecoderError;
pub use pecos_decoder_core::obs_mask::ObsMask;
use pecos_decoder_core::{ObservableDecoder, check_syndrome_length};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::Arc;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::time::Instant;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
type TimerStart = Instant;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
struct TimerStart;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn timer_start() -> TimerStart {
    Instant::now()
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn timer_start() -> TimerStart {
    TimerStart
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn timer_seconds(start: TimerStart) -> f64 {
    start.elapsed().as_secs_f64()
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn timer_seconds(_: TimerStart) -> f64 {
    0.0
}

const WORD_BITS: usize = u64::BITS as usize;
const BP_MIN_SUM_SCALE: f64 = 0.625;
const BP_SCORE_PROBABILITY_MIN: f64 = 1e-6;
const INT_METRIC_NEG_INF: i64 = i64::MIN / 4;
const INT_METRIC_MAX: i64 = i64::MAX / 4;

/// Arithmetic used to merge routes and rank trellis states.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MetricMode {
    /// Sum route masses with floating-point log-sum-exp. Exact unpruned
    /// results are logical-coset masses.
    #[default]
    LogSumExpFloat,
    /// Keep the best route with quantized integer max-log arithmetic.
    /// Unpruned results are Viterbi route masses, not logical-coset masses.
    MaxLogInt,
}

/// Processing order used by the trellis decoders.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum TrellisOrdering {
    /// Compute the deadline-optimized order with [`deadline_column_order`].
    #[default]
    Deadline,
    /// Compute the backward deadline-optimized order with
    /// [`backward_deadline_column_order`].
    BackwardDeadline,
    /// Preserve the detector error model's mechanism order.
    TimeOrder,
    /// Use an explicit permutation mapping target positions to source
    /// mechanism indices.
    Explicit(Vec<usize>),
}

impl TrellisOrdering {
    /// Resolve the processing order for a sparse detector error model.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if ordering generation fails.
    pub fn resolve(&self, dem: &SparseDem) -> Result<Option<Vec<usize>>, DecoderError> {
        match self {
            Self::Deadline => deadline_column_order(dem).map(Some),
            Self::BackwardDeadline => backward_deadline_column_order(dem).map(Some),
            Self::TimeOrder => Ok(None),
            Self::Explicit(order) => Ok(Some(order.clone())),
        }
    }
}

/// Pruning and column-order configuration for the trellis engine.
///
/// The [`Default`] pruning values are provisional pending benchmarking.
/// Pruning ranks accumulated prefix log mass plus a `score_alpha`-weighted
/// suffix-compatibility estimate. Unpruned results are exact and
/// upstream-verified.
#[derive(Clone, Debug, PartialEq)]
pub struct TrellisConfig {
    /// Maximum number of boundary states retained after each column.
    pub k: usize,
    /// Log-mass window below the best boundary state retained after each column.
    pub delta: f64,
    /// Weight applied to the suffix-compatibility score during pruning.
    /// Defaults to `0.8`, the value the external-reference fixtures in
    /// `pecos-frontier` are checked with.
    pub score_alpha: f64,
    /// Optional permutation of the DEM mechanism or factor indices.
    pub column_order: Option<Vec<usize>>,
    /// Merge probabilistic mechanisms with identical detector and observable
    /// sets using their XOR-combined probability.
    ///
    /// This merge is mathematically exact under the default float metric and is
    /// rejected under `maxlog_int`. It takes a different floating-point path from
    /// the unmerged model, so it is disabled by default to keep outputs
    /// bit-identical to the unmerged decode.
    /// Zero-probability mechanisms are already discarded, while probability-one
    /// mechanisms remain separate in the forced layer and are not merged with
    /// otherwise identical probabilistic mechanisms.
    pub merge_indistinguishable: bool,
    /// Number of min-sum BP iterations used only to score pruning candidates.
    /// Zero disables BP-informed scoring.
    pub bp_score_iterations: usize,
    /// Arithmetic used for route merging and pruning scores.
    pub metric_mode: MetricMode,
    /// Quantization units per natural-log unit for [`MetricMode::MaxLogInt`].
    /// This must be positive in every mode and is ignored by the float metric.
    pub int_metric_scale: i32,
    /// Report the discarded-prefix-mass diagnostic. Float metrics accumulate it
    /// at extra pruning cost; the integer metric always keeps its cheap running maximum.
    /// Defaults to false; never changes predictions or any other result field.
    pub dropped_mass: bool,
    /// Carry the suffix score per state and update it per column instead of
    /// re-summing it; faster on wide boundaries. Defaults to false.
    /// Scores agree up to floating-point rounding, so pruned results can differ
    /// at near-ties and are not covered by bitwise snapshots or reference fixtures.
    /// Unpruned results are unaffected. Requires the binary float kernel.
    /// With incremental scoring enabled, construction fails for non-finite static suffix values
    /// when BP scoring is off;
    /// fixed-lag streaming rejects this option, and it can be slower on narrow models
    /// with few active detectors.
    /// With BP, a NaN posterior makes the carried sum NaN for that state and
    /// its descendants; existing pruning drops these scores (an empty frontier
    /// surfaces as `UnusableScores`).
    pub incremental_score: bool,
}

/// Pruning parameters for one attempt, validated against its decoder's model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PruneParams {
    /// Maximum retained boundary states; must be at least one.
    pub k: usize,
    /// Non-negative log-score window; must be finite for max-log arithmetic.
    pub delta: f64,
}

impl PruneParams {
    fn validate(self, metric_mode: MetricMode) -> Result<(), DecoderError> {
        if self.k == 0 {
            return Err(DecoderError::InvalidConfiguration(
                "TrellisConfig.k must be at least 1".into(),
            ));
        }
        if self.delta.is_nan() || self.delta < 0.0 {
            return Err(DecoderError::InvalidConfiguration(format!(
                "TrellisConfig.delta must be non-negative and not NaN, got {}",
                self.delta
            )));
        }
        if metric_mode == MetricMode::MaxLogInt && !self.delta.is_finite() {
            return Err(DecoderError::InvalidConfiguration(
                "delta must be finite under maxlog_int; infinite delta would quantize to zero and prune to score-ties"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Preparation of a shot, before any frontier work.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TrellisPrepared {
    /// Precheck and optional BP scoring completed.
    Ready {
        /// Whether BP ran for this shot.
        bp_ran: bool,
        /// Wall-clock seconds spent on BP scoring.
        bp_seconds: f64,
    },
    /// Lowest detector with a residual no probabilistic mechanism can change.
    Residual { detector: usize },
}

impl TrellisConfig {
    /// Validate configuration rules that do not depend on a detector error model.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError::InvalidConfiguration`] for invalid pruning or metric options.
    pub fn validate(&self) -> Result<(), DecoderError> {
        if self.incremental_score && self.metric_mode == MetricMode::MaxLogInt {
            return Err(DecoderError::InvalidConfiguration(
                "incremental_score requires LogSumExpFloat; disable incremental_score or use the float metric".into(),
            ));
        }
        PruneParams {
            k: self.k,
            delta: self.delta,
        }
        .validate(self.metric_mode)?;
        if self.metric_mode == MetricMode::MaxLogInt && self.merge_indistinguishable {
            return Err(DecoderError::InvalidConfiguration(
                "indistinguishable-mechanism merging sums coset mass and is incompatible with the max-log route metric"
                    .into(),
            ));
        }
        if self.int_metric_scale <= 0 {
            return Err(DecoderError::InvalidConfiguration(
                "TrellisConfig.int_metric_scale must be positive".into(),
            ));
        }
        if self.metric_mode == MetricMode::MaxLogInt
            && self.score_alpha > 0.0
            && quantize_metric(self.score_alpha, self.int_metric_scale) == 0
        {
            return Err(DecoderError::InvalidConfiguration(format!(
                "score_alpha {} quantizes to zero at int_metric_scale {} and would silently disable suffix scoring; pass score_alpha 0.0 to disable it explicitly or use a larger scale",
                self.score_alpha, self.int_metric_scale
            )));
        }
        if !self.score_alpha.is_finite() || self.score_alpha < 0.0 {
            return Err(DecoderError::InvalidConfiguration(format!(
                "TrellisConfig.score_alpha must be finite and non-negative, got {}",
                self.score_alpha
            )));
        }
        Ok(())
    }
}

impl Default for TrellisConfig {
    fn default() -> Self {
        // Provisional defaults pending benchmarking.
        Self {
            k: 64,
            delta: 50.0,
            score_alpha: 0.8,
            column_order: None,
            merge_indistinguishable: false,
            bp_score_iterations: 0,
            metric_mode: MetricMode::LogSumExpFloat,
            int_metric_scale: 1024,
            dropped_mass: false,
            incremental_score: false,
        }
    }
}

/// Generate the deadline-optimized processing order for a sparse DEM.
///
/// The input mechanism order is treated as time order. Mechanisms that can
/// close detectors earlier are placed first; detector-free mechanisms sort
/// last. The returned permutation maps target positions to source mechanism
/// indices and can be assigned directly to [`TrellisConfig::column_order`].
///
/// # Errors
///
/// Returns [`DecoderError::InvalidConfiguration`] if a mechanism contains an
/// out-of-range or duplicate detector index.
pub fn deadline_column_order(dem: &SparseDem) -> Result<Vec<usize>, DecoderError> {
    let supports: Vec<Vec<u32>> = dem
        .mechanisms
        .iter()
        .map(|(_, detectors, _)| detectors.clone())
        .collect();
    let time_order: Vec<usize> = (0..dem.mechanisms.len()).collect();
    deadline_order_for_sequence(&supports, dem.num_detectors, "mechanism", &time_order)
}

/// Generate the backward deadline-optimized processing order for a sparse DEM.
///
/// This first computes the forward deadline order, reverses that ordered
/// sequence, reruns deadline optimization in the reversed time coordinates,
/// and composes the result back to original mechanism indices.
///
/// # Errors
///
/// Returns [`DecoderError::InvalidConfiguration`] if a mechanism contains an
/// out-of-range or duplicate detector index.
pub fn backward_deadline_column_order(dem: &SparseDem) -> Result<Vec<usize>, DecoderError> {
    let supports: Vec<Vec<u32>> = dem
        .mechanisms
        .iter()
        .map(|(_, detectors, _)| detectors.clone())
        .collect();
    let mut reversed_forward = deadline_column_order(dem)?;
    reversed_forward.reverse();
    deadline_order_for_sequence(&supports, dem.num_detectors, "mechanism", &reversed_forward)
}

/// Generate the deadline-optimized processing order for a factor model.
///
/// A factor's support is the sorted union of the detectors in all of its raw
/// outcomes, including zero-probability outcomes.
///
/// # Errors
///
/// Returns [`DecoderError::InvalidConfiguration`] if a support contains an
/// out-of-range detector index.
pub fn deadline_column_order_for_factors(model: &FactorModel) -> Result<Vec<usize>, DecoderError> {
    let supports = factor_supports(model);
    let time_order: Vec<usize> = (0..model.factors().len()).collect();
    deadline_order_for_sequence(&supports, model.num_detectors(), "factor", &time_order)
}

/// Generate the backward deadline-optimized processing order for a factor model.
///
/// # Errors
///
/// Returns [`DecoderError::InvalidConfiguration`] if a support contains an
/// out-of-range detector index.
pub fn backward_deadline_column_order_for_factors(
    model: &FactorModel,
) -> Result<Vec<usize>, DecoderError> {
    let supports = factor_supports(model);
    let mut reversed_forward = deadline_column_order_for_factors(model)?;
    reversed_forward.reverse();
    deadline_order_for_sequence(
        &supports,
        model.num_detectors(),
        "factor",
        &reversed_forward,
    )
}

/// Retained unnormalized joint log mass for one logical label.
#[derive(Clone, Debug, PartialEq)]
pub struct TrellisLogicalMass {
    /// Logical-observable flip label.
    pub logical: ObsMask,
    /// Under the float metric, unnormalized joint mass
    /// `ln P(logical class, observed syndrome)`. Under `maxlog_int`, the
    /// quantized best-route mass for this logical label divided by the metric
    /// scale.
    ///
    /// In float mode, subtract [`TrellisResult::log_evidence`] to obtain this
    /// label's log posterior probability within the retained terminal mass.
    pub log_mass: f64,
}

/// Completeness status of one successful trellis decode.
///
/// `NoPath` remains a [`DecoderError`]. This envelope will gain a budget arm
/// only when the decoder has an actual budget mechanism.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrellisStatus {
    /// No state was discarded by pruning or conditional retirement, so the result is exact.
    Exact,
    /// Pruning discarded at least one state and no conditional retirement removed a state.
    Pruned {
        /// Whether the configured frontier-width cap discarded any state.
        k_capped: bool,
        /// Whether the configured log-mass window discarded any state.
        delta_pruned: bool,
    },
    /// At least one opt-in conditional retirement removed a retained state this
    /// shot. Masses, evidence, and prediction are conditional on the retired
    /// classes; the flags indicate whether ordinary pruning also discarded states.
    Conditioned {
        /// Whether the configured frontier-width cap discarded any state.
        k_capped: bool,
        /// Whether the configured log-mass window discarded any state.
        delta_pruned: bool,
    },
}

/// Result of one trellis decode.
#[derive(Clone, Debug, PartialEq)]
pub struct TrellisResult {
    /// Predicted logical-observable flip mask.
    pub predicted: ObsMask,
    /// Under the float metric, the logarithm of the total retained joint mass
    /// over all terminal logical labels, approximating
    /// `ln P(observed syndrome)` when pruning is enabled. Under `maxlog_int`,
    /// the winning label's quantized best-route mass divided by the scale.
    ///
    /// The winning label's own log mass is [`Self::logical_masses`]'s first
    /// entry.
    pub log_evidence: f64,
    /// Difference between the winning and runner-up terminal masses, if a
    /// runner-up exists. Under `maxlog_int`, this is a best-route margin.
    ///
    /// This is retained-mass telemetry, not a certified confidence measure.
    /// In the M6 BB144 experiment, none of 300 shots retained a runner-up at
    /// `k = 2`, so the gap is not used to trigger escalation.
    pub runner_up_gap: Option<f64>,
    /// Largest retained frontier size, including the initial boundary state.
    pub peak_retained_states: usize,
    /// Number of probabilistic binary mechanisms or non-forced factors processed.
    pub processed_columns: usize,
    /// Number of candidate branch evaluations before closing-detector checks:
    /// two per retained state for a binary column, or one per outcome and
    /// retained state for an N-ary column.
    /// For an escalated `BpTrellis` result, this is the total across
    /// the base attempt and every attempted rung.
    pub transitions: u64,
    /// Number of merged boundary states discarded across all pruning calls in
    /// the successful rung.
    pub dropped_states: u64,
    /// When enabled, `Some` of the log-sum-exp of log masses discarded by float
    /// pruning, or `Some(f64::NEG_INFINITY)` when no state was discarded.
    /// Under `maxlog_int`, the value is the largest dropped quantized route
    /// mass divided by the scale.
    ///
    /// This accounts for retained prefix mass discarded at pruning time. It is
    /// not a bound on true lost posterior mass: a state dropped early would
    /// otherwise have branched through later columns.
    /// For an escalated `BpTrellis` result, this covers only the
    /// successful rung.
    /// Present only when `TrellisConfig::dropped_mass` is true; otherwise `None`.
    pub dropped_log_mass: Option<f64>,
    /// Wall-clock seconds spent producing BP-informed suffix scores for this
    /// shot. This is zero when BP scoring is disabled or pruning cannot run.
    /// Escalation reuses these scores, so this time is attached once.
    pub bp_seconds: f64,
    /// Number of BP refreshes run for this shot.
    pub bp_runs: u32,
    /// Number of escalation rungs attempted before success.
    ///
    /// Zero means the base decode succeeded. [`TrellisDecoder`] results and
    /// successful ladder-free `BpTrellis` decodes also report zero.
    pub escalation_rungs_used: u32,
    /// Whether the successful decode was exact, pruned without conditioning, or
    /// conditioned by retirement, including which pruning mechanisms discarded
    /// states. For an escalated `BpTrellis` result, this is the successful rung's
    /// status.
    pub status: TrellisStatus,
    /// Retained terminal masses, ordered by mass descending and numeric label
    /// ascending. Under `maxlog_int`, each entry is the label's best-route
    /// mass rather than a sum over routes.
    pub logical_masses: Vec<TrellisLogicalMass>,
}

#[derive(Clone, Debug)]
struct Column {
    detector_toggle: Vec<u64>,
    logical_toggle: Vec<u64>,
    close_mask: Vec<u64>,
    has_closing_detectors: bool,
    active_mask: Vec<u64>,
    suffix_compatibility: Vec<SuffixRow>,
    log_odds: f64,
    log_one_minus_probability: f64,
    log_odds_int: i64,
    log_one_minus_probability_int: i64,
    compact: CompactColumn,
}

/// Parent-word index for a detector word outside the parent span, which reads as zero.
const IMPLICIT_ZERO_WORD: usize = usize::MAX;

/// Losslessly omit zero detector words outside each column's live span.
/// Word order within the span is unchanged, preserving numeric tie-breaks.
#[derive(Clone, Debug)]
struct CompactColumn {
    first_word: usize,
    parent_words: usize,
    // Parent word index (or IMPLICIT_ZERO_WORD), toggle, active mask.
    output: Vec<(usize, u64, u64)>,
    // Parent word index, original observed word index, closing mask, toggle.
    closing: Vec<(usize, usize, u64, u64)>,
}

impl CompactColumn {
    fn new(previous_span: (usize, usize), active: &[u64], close: &[u64], toggle: &[u64]) -> Self {
        let first_word = active.iter().position(|&word| word != 0).unwrap_or(0);
        let end = active
            .iter()
            .rposition(|&word| word != 0)
            .map_or(0, |i| i + 1);
        let source = |word: usize| {
            word.checked_sub(previous_span.0)
                .filter(|&index| index < previous_span.1)
                .unwrap_or(IMPLICIT_ZERO_WORD)
        };
        Self {
            first_word,
            parent_words: previous_span.1,
            output: (first_word..end)
                .map(|word| (source(word), toggle[word], active[word]))
                .collect(),
            closing: close
                .iter()
                .enumerate()
                .filter(|&(_, &mask)| mask != 0)
                .map(|(word, &mask)| (source(word), word, mask, toggle[word]))
                .collect(),
        }
    }
}

impl Column {
    // Check both branches together, appending untoggled then toggled.
    // The caller computes both masses.
    // Specialize with the walk so each mode retains one inlinable emission site.
    #[inline]
    fn emit_compact_pair<const CARRY: bool>(
        &self,
        destination: &mut StateBuffer<f64>,
        parent: &[u64],
        observed: &[u64],
        untoggled_mass: f64,
        toggled_mass: f64,
        transitions: &mut u64,
    ) {
        debug_assert_eq!(
            destination.suffix_sums.len(),
            if CARRY { destination.masses.len() } else { 0 },
            "each previously emitted child has a sum iff carrying"
        );
        *transitions += 2;
        let plan = &self.compact;
        debug_assert_eq!(parent.len(), plan.parent_words + self.logical_toggle.len());
        let read = |index: usize| {
            if index == IMPLICIT_ZERO_WORD {
                0
            } else {
                parent[index]
            }
        };
        let (mut keep_zero, mut keep_one) = (true, true);
        for &(source, word, mask, toggle) in &plan.closing {
            let difference = read(source) ^ observed[word];
            keep_zero &= difference & mask == 0;
            keep_one &= (difference ^ toggle) & mask == 0;
            if !keep_zero && !keep_one {
                return;
            }
        }
        // Constant-size complete keys need only one append per child.
        // A key shorter than the plan falls through to the general path and panics there.
        if let (Some([logical]), [logical_toggle]) = (
            parent.get(plan.parent_words..),
            self.logical_toggle.as_slice(),
        ) {
            let zero = |&(source, _, active): &(usize, u64, u64)| read(source) & active;
            let one =
                |&(source, toggle, active): &(usize, u64, u64)| (read(source) ^ toggle) & active;
            match plan.output.as_slice() {
                [a] => {
                    if keep_zero {
                        destination.words.extend_from_slice(&[zero(a), *logical]);
                        destination.masses.push(untoggled_mass);
                    }
                    if keep_one {
                        destination
                            .words
                            .extend_from_slice(&[one(a), logical ^ logical_toggle]);
                        destination.masses.push(toggled_mass);
                    }
                    return;
                }
                [a, b] => {
                    if keep_zero {
                        destination
                            .words
                            .extend_from_slice(&[zero(a), zero(b), *logical]);
                        destination.masses.push(untoggled_mass);
                    }
                    if keep_one {
                        destination.words.extend_from_slice(&[
                            one(a),
                            one(b),
                            logical ^ logical_toggle,
                        ]);
                        destination.masses.push(toggled_mass);
                    }
                    return;
                }
                [a, b, c] => {
                    if keep_zero {
                        destination
                            .words
                            .extend_from_slice(&[zero(a), zero(b), zero(c), *logical]);
                        destination.masses.push(untoggled_mass);
                    }
                    if keep_one {
                        destination.words.extend_from_slice(&[
                            one(a),
                            one(b),
                            one(c),
                            logical ^ logical_toggle,
                        ]);
                        destination.masses.push(toggled_mass);
                    }
                    return;
                }
                _ => {}
            }
        }
        if keep_zero {
            destination.words.extend(
                plan.output
                    .iter()
                    .map(|&(source, _, active)| read(source) & active),
            );
            destination
                .words
                .extend_from_slice(&parent[plan.parent_words..]);
            destination.masses.push(untoggled_mass);
        }
        if keep_one {
            destination.words.extend(
                plan.output
                    .iter()
                    .map(|&(source, toggle, active)| (read(source) ^ toggle) & active),
            );
            destination.words.extend(
                parent[plan.parent_words..]
                    .iter()
                    .zip(&self.logical_toggle)
                    .map(|(&word, &toggle)| word ^ toggle),
            );
            destination.masses.push(toggled_mass);
        }
    }

    #[cfg(any(test, feature = "runtime-checks"))]
    fn emit_compact(
        &self,
        destination: &mut StateBuffer<f64>,
        parent: &[u64],
        observed: &[u64],
        toggled: bool,
        mass: f64,
        transitions: &mut u64,
    ) {
        *transitions += 1;
        let plan = &self.compact;
        debug_assert_eq!(parent.len(), plan.parent_words + self.logical_toggle.len());
        let read = |index: usize| {
            if index == IMPLICIT_ZERO_WORD {
                0
            } else {
                parent[index]
            }
        };
        for &(source, word, mask, toggle) in &plan.closing {
            let value = read(source) ^ if toggled { toggle } else { 0 };
            if (value ^ observed[word]) & mask != 0 {
                return;
            }
        }
        for &(source, toggle, active) in &plan.output {
            destination
                .words
                .push((read(source) ^ if toggled { toggle } else { 0 }) & active);
        }
        destination.words.extend(
            parent[plan.parent_words..]
                .iter()
                .zip(&self.logical_toggle)
                .map(|(&word, &toggle)| word ^ if toggled { toggle } else { 0 }),
        );
        destination.masses.push(mass);
    }
}

#[derive(Clone, Debug)]
enum Kernel {
    Binary(Vec<Column>),
    Nary(Vec<FactorColumn>),
}

#[derive(Clone, Debug)]
struct FactorColumn {
    outcomes: Vec<ColumnOutcome>,
    close_mask: Vec<u64>,
    has_closing_detectors: bool,
    active_mask: Vec<u64>,
    suffix_compatibility: Vec<SuffixRow>,
}

#[derive(Clone, Debug)]
struct ColumnOutcome {
    detector_toggle: Vec<u64>,
    logical_toggle: Vec<u64>,
    probability: f64,
    log_prior: f64,
    log_prior_int: i64,
}

/// A 12-byte word/bit record keeps epoch indices at 32 bits.
/// Columns retain these references in ascending detector order for scoring.
#[derive(Clone, Debug)]
struct SuffixRow {
    word: u32,
    epoch: u32,
    bit: u8,
}

/// Column-local carried-score operands, with the observed bit folded into the pair.
#[derive(Clone, Copy, Debug)]
struct CarriedScoreRow {
    word: usize,
    mask: u64,
    zero: f64,
    one: f64,
}

impl CarriedScoreRow {
    fn resolve(
        buffer: &mut Vec<Self>,
        rows: &[SuffixRow],
        offset: usize,
        observed: &[u64],
        values: &SuffixValues,
    ) {
        buffer.clear();
        buffer.extend(rows.iter().map(|row| {
            let word = row.word as usize;
            let mask = 1_u64 << row.bit;
            let pair = &values.probabilities[row.epoch as usize];
            let (zero, one) = if observed[word] & mask == 0 {
                (pair.zero, pair.one)
            } else {
                (pair.one, pair.zero)
            };
            Self {
                word: word - offset,
                mask,
                zero,
                one,
            }
        }));
    }

    #[inline]
    fn value(&self, key: &[u64]) -> f64 {
        if key[self.word] & self.mask == 0 {
            self.zero
        } else {
            self.one
        }
    }
}

/// Initial epochs precede updates in reverse-column, ascending-detector order.
/// A column's rows reference epochs BEFORE that column's toggle is applied.
#[derive(Clone, Debug)]
struct SuffixEpoch {
    detector: usize,
    column_index: Option<usize>,
}

#[derive(Clone, Debug)]
struct SuffixLogProbabilities {
    zero: f64,
    one: f64,
    zero_int: i64,
    one_int: i64,
}

impl SuffixLogProbabilities {
    fn new(eta: f64, int_metric_scale: Option<i32>) -> Self {
        let log_probability_zero = libm::log(1.0_f64.midpoint(eta));
        let log_probability_one = libm::log(1.0_f64.midpoint(-eta));
        Self {
            zero: log_probability_zero,
            one: log_probability_one,
            // Float tables never read these sentinels; the buffer's scale tag
            // is asserted before integer suffix scoring.
            zero_int: int_metric_scale.map_or(INT_METRIC_NEG_INF, |scale| {
                quantize_metric(log_probability_zero, scale)
            }),
            one_int: int_metric_scale.map_or(INT_METRIC_NEG_INF, |scale| {
                quantize_metric(log_probability_one, scale)
            }),
        }
    }
}

#[derive(Clone, Debug)]
struct SuffixValues {
    probabilities: Vec<SuffixLogProbabilities>,
    int_metric_scale: Option<i32>,
}

impl SuffixValues {
    fn new(epoch_count: usize, int_metric_scale: Option<i32>) -> Self {
        Self {
            probabilities: vec![SuffixLogProbabilities::new(1.0, int_metric_scale); epoch_count],
            int_metric_scale,
        }
    }

    fn fill(
        &mut self,
        epochs: &[SuffixEpoch],
        row_moments: &mut [f64],
        moment: impl Fn(usize, usize) -> f64,
    ) {
        assert_eq!(self.probabilities.len(), epochs.len());
        row_moments.fill(1.0);
        // Epoch order encodes the original reverse scan, including the order
        // of detector updates within each column. Never regroup products.
        for (epoch, probability) in epochs.iter().zip(&mut self.probabilities) {
            if let Some(column_index) = epoch.column_index {
                row_moments[epoch.detector] *= moment(column_index, epoch.detector);
            }
            *probability =
                SuffixLogProbabilities::new(row_moments[epoch.detector], self.int_metric_scale);
        }
    }
}

#[derive(Clone, Copy)]
struct SuffixCompatibility<'a> {
    rows: &'a [SuffixRow],
    values: &'a SuffixValues,
    incremental: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct StateKey {
    active_syndrome: Vec<u64>,
    logical: Vec<u64>,
}

impl Ord for StateKey {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_words_as_unsigned(&self.active_syndrome, &other.active_syndrome)
            .then_with(|| compare_words_as_unsigned(&self.logical, &other.logical))
    }
}

impl PartialOrd for StateKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug)]
struct Candidate {
    key: StateKey,
    log_mass: f64,
}

struct PruneResult<M> {
    dropped_states: u64,
    dropped_log_mass: M,
    k_capped: bool,
    delta_pruned: bool,
}

/// Fixed-stride keys: detector words followed by logical words. Mass count is
/// the state count, including when both word counts (and the stride) are zero.
#[derive(Clone, Debug, Default)]
struct StateBuffer<M> {
    words: Vec<u64>,
    masses: Vec<M>,
    suffix_sums: Vec<f64>,
}

impl<M: Copy> StateBuffer<M> {
    fn clear(&mut self, stride: usize) {
        debug_assert_eq!(self.words.len(), self.masses.len() * stride);
        self.words.clear();
        self.masses.clear();
        self.suffix_sums.clear();
    }

    fn key(&self, index: usize, stride: usize) -> &[u64] {
        debug_assert_eq!(self.words.len(), self.masses.len() * stride);
        &self.words[index * stride..(index + 1) * stride]
    }

    #[cfg(any(test, feature = "runtime-checks"))]
    fn copy_state(&mut self, source: &Self, index: usize, stride: usize) {
        if source.suffix_sums.is_empty() {
            self.copy_state_with_score::<false>(source, index, stride);
        } else {
            self.copy_state_with_score::<true>(source, index, stride);
        }
    }

    fn copy_state_with_score<const CARRY: bool>(
        &mut self,
        source: &Self,
        index: usize,
        stride: usize,
    ) {
        debug_assert_eq!(self.words.len(), self.masses.len() * stride);
        self.words.extend_from_slice(source.key(index, stride));
        self.masses.push(source.masses[index]);
        if CARRY {
            self.suffix_sums.push(source.suffix_sums[index]);
        }
        debug_assert_eq!(self.words.len(), self.masses.len() * stride);
    }
}

// Fixed-size slices let the compiler inline the short state copies. The
// original full slice remains the fallback for arbitrary detector/logical widths.
#[inline]
fn append_merged_key(destination: &mut Vec<u64>, key: &[u64]) {
    match key {
        [a] => destination.push(*a),
        [a, b] => destination.extend_from_slice(&[*a, *b]),
        [a, b, c] => destination.extend_from_slice(&[*a, *b, *c]),
        [a, b, c, d] => destination.extend_from_slice(&[*a, *b, *c, *d]),
        _ => destination.extend_from_slice(key),
    }
}

/// Consume complete sorted keys directly, keeping each equal-key run's
/// original left-to-right fold. All omitted words are zero in every branch.
/// Wide keys using only a comparison prefix must use the full-key fallback.
#[inline]
fn merge_sorted_records<K: Eq, M: Copy>(
    parent: &mut StateBuffer<M>,
    branches: &StateBuffer<M>,
    records: impl IntoIterator<Item = (K, usize)>,
    stride: usize,
    fold: impl Fn(M, M) -> M,
) {
    let mut records = records.into_iter();
    let Some((mut key, mut first)) = records.next() else {
        return;
    };
    let mut mass = branches.masses[first];
    for (next_key, index) in records {
        if next_key == key {
            mass = fold(mass, branches.masses[index]);
        } else {
            append_merged_key(&mut parent.words, branches.key(first, stride));
            parent.masses.push(mass);
            key = next_key;
            first = index;
            mass = branches.masses[index];
        }
    }
    append_merged_key(&mut parent.words, branches.key(first, stride));
    parent.masses.push(mass);
}

// Expansion interleaves records whose parity subsequences can have different
// amounts of existing order. Sort each independently, then merge full records.
// The embedded arrival bits remain part of every comparison.
fn sort_parities<T: Ord + Copy>(records: &mut [T], scratch: &mut Vec<T>) {
    scratch.clear();
    scratch.reserve(records.len());
    scratch.extend(records.iter().step_by(2).copied());
    let middle = scratch.len();
    scratch.extend(records.iter().skip(1).step_by(2).copied());
    let (left, right) = scratch.split_at_mut(middle);
    left.sort_unstable();
    right.sort_unstable();
    let (mut i, mut j, mut out) = (0, 0, 0);
    while i < left.len() && j < right.len() {
        if left[i] <= right[j] {
            records[out] = left[i];
            i += 1;
        } else {
            records[out] = right[j];
            j += 1;
        }
        out += 1;
    }
    records[out..out + left.len() - i].copy_from_slice(&left[i..]);
    out += left.len() - i;
    records[out..].copy_from_slice(&right[j..]);
}

#[test]
fn compact_parity_sort_matches_full_integer_order() {
    let mut scratch = Vec::new();
    let mut state = 0x0072_6f75_6e64_3439_u128;
    for count in (0_usize..=512).chain([513, 514, 767, 1023, 1024, 1025]) {
        let arrival_bits = if count <= 512 { 9 } else { 10 };
        for pattern in 0..6 {
            let mut values: Vec<u128> = (0..count)
                .map(|i| {
                    state = state
                        .wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645)
                        .wrapping_add(1);
                    match pattern {
                        0 => state,
                        1 => (i as u128) << arrival_bits | i as u128,
                        2 => ((count - i) as u128) << arrival_bits | i as u128,
                        3 => (state % 4) << arrival_bits | i as u128,
                        4 => u128::MAX,
                        _ => {
                            if i % 2 == 0 {
                                i as u128
                            } else {
                                state
                            }
                        }
                    }
                })
                .collect();
            let mut expected = values.clone();
            expected.sort_unstable();
            sort_parities(&mut values, &mut scratch);
            assert_eq!(values, expected, "length={count}, pattern={pattern}");
        }
    }
}

#[test]
fn narrow_parity_sort_matches_full_integer_order() {
    let mut scratch = Vec::new();
    let mut state = 0x0072_6f75_6e64_3536_u64;
    for count in (0_usize..=512).chain([513, 514, 767, 1023, 1024, 1025]) {
        let arrival_bits = if count <= 512 { 9 } else { 10 };
        for pattern in 0..6 {
            let mut values: Vec<u64> = (0..count)
                .map(|i| {
                    state = state.wrapping_mul(0x4385_df64_9fcc_f645).wrapping_add(1);
                    match pattern {
                        0 => state,
                        1 => (i as u64) << arrival_bits | i as u64,
                        2 => ((count - i) as u64) << arrival_bits | i as u64,
                        3 => (state % 4) << arrival_bits | i as u64,
                        4 => u64::MAX,
                        _ => {
                            if i % 2 == 0 {
                                i as u64
                            } else {
                                state
                            }
                        }
                    }
                })
                .collect();
            let mut expected = values.clone();
            expected.sort_unstable();
            sort_parities(&mut values, &mut scratch);
            assert_eq!(values, expected, "length={count}, pattern={pattern}");
        }
    }
}

#[test]
fn lazy_eligible_indices_match_original_pruning() {
    let values = SuffixValues::new(0, None);
    let compatibility = SuffixCompatibility {
        incremental: false,
        rows: &[],
        values: &values,
    };
    for stride in [0usize, 1, 2, 3, 4, 7] {
        for count in [1usize, 2, 3, 63, 64, 255, 256, 257, 511, 512] {
            for pattern in 0..5 {
                let mut original = FrontierScratch::<f64> {
                    stride,
                    detector_words: stride.saturating_sub(1),
                    ..Default::default()
                };
                for i in 0..count {
                    for word in 0..stride {
                        // Deliberately unsorted keys exercise the full-key tie comparator.
                        original
                            .parent
                            .words
                            .push(((count - i) as u64).rotate_left(u32::try_from(word).unwrap()));
                    }
                    original.parent.masses.push(match pattern {
                        0 => -0.0,
                        1 => -f64::from(u32::try_from(i).unwrap()),
                        2 => -(f64::from(u32::try_from((i * 17) % 23).unwrap())),
                        3 => {
                            if i % 2 == 0 {
                                0.0
                            } else {
                                -0.0
                            }
                        }
                        _ => [
                            f64::NEG_INFINITY,
                            f64::INFINITY,
                            f64::from_bits(0x7ff8_0000_0000_0123),
                            -1.0,
                        ][i % 4],
                    });
                }
                original.indices.extend((0..count).rev());
                original.retained.resize(count, true);
                for k in [0usize, 1, 64, 256, count - 1, count, count + 1, usize::MAX] {
                    for delta in [0.0, 1.0, 14.0, f64::INFINITY] {
                        for mode in [DecodeMode::Full, DecodeMode::PredictionOnly] {
                            let mut actual = original.clone();
                            let mut expected = original.clone();
                            let a =
                                prune_impl(&mut actual, k, delta, 0.0, compatibility, &[], mode);
                            let b = prune_reference(
                                &mut expected,
                                k,
                                delta,
                                0.0,
                                compatibility,
                                &[],
                                mode,
                            );
                            assert_eq!(
                                actual.parent.words, expected.parent.words,
                                "stride={stride}, count={count}, pattern={pattern}, k={k}, delta={delta}"
                            );
                            assert_eq!(
                                actual
                                    .parent
                                    .masses
                                    .iter()
                                    .map(|x| x.to_bits())
                                    .collect::<Vec<_>>(),
                                expected
                                    .parent
                                    .masses
                                    .iter()
                                    .map(|x| x.to_bits())
                                    .collect::<Vec<_>>()
                            );
                            assert_eq!(
                                actual
                                    .scores
                                    .iter()
                                    .map(|x| x.to_bits())
                                    .collect::<Vec<_>>(),
                                expected
                                    .scores
                                    .iter()
                                    .map(|x| x.to_bits())
                                    .collect::<Vec<_>>()
                            );
                            assert_eq!(
                                (
                                    a.dropped_states,
                                    a.dropped_log_mass.to_bits(),
                                    a.k_capped,
                                    a.delta_pruned
                                ),
                                (
                                    b.dropped_states,
                                    b.dropped_log_mass.to_bits(),
                                    b.k_capped,
                                    b.delta_pruned
                                )
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn final_score_group_matches_reference() {
    for offset in [0usize, 2] {
        for row_count in 0..=17 {
            let rows: Vec<_> = (0..row_count)
                .map(|i| SuffixRow {
                    word: u32::try_from(offset + (60 + i) / 64).unwrap(),
                    bit: u8::try_from((60 + i) % 64).unwrap(),
                    epoch: u32::try_from(i).unwrap(),
                })
                .collect();
            for pattern in 0..4 {
                let mut values = SuffixValues::new(row_count, None);
                for (i, p) in values.probabilities.iter_mut().enumerate() {
                    let pair = match pattern {
                        0 => (
                            -0.125 * f64::from(u32::try_from(i + 1).unwrap()),
                            -0.375 * f64::from(u32::try_from(i + 1).unwrap()),
                        ),
                        1 => (-0.0, 0.0),
                        // Inexact sums: any change in addition order changes bits.
                        2 => {
                            let scale = 1.0 + f64::from(u32::try_from(i).unwrap()).sqrt();
                            (-0.1 * scale, -1e-9 * scale - 3.0)
                        }
                        _ => (f64::NEG_INFINITY, -1.0),
                    };
                    p.zero = pair.0;
                    p.one = pair.1;
                }
                let compatibility = SuffixCompatibility {
                    incremental: false,
                    rows: &rows,
                    values: &values,
                };
                for count in [0usize, 1, 3, 64, 257, 512] {
                    let mut source = FrontierScratch::<f64> {
                        stride: 3,
                        detector_words: 2,
                        detector_word_offset: offset,
                        ..Default::default()
                    };
                    for i in 0..count {
                        source.parent.words.extend_from_slice(&[
                            (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                            (i as u64).rotate_left(13),
                            i as u64,
                        ]);
                        source.parent.masses.push(if i == 0 {
                            -0.0
                        } else {
                            -f64::from(u32::try_from(i).unwrap())
                        });
                    }
                    for observed_word in [0u64, u64::MAX, 0xa55a_a55a_a55a_a55a] {
                        let observed = vec![observed_word; offset + 2];
                        for alpha in [0.0, 0.8, 1.0] {
                            let mut actual = source.clone();
                            let mut expected = source.clone();
                            score_candidates(&mut actual, alpha, compatibility, &observed);
                            score_candidates_reference(
                                &mut expected,
                                alpha,
                                compatibility,
                                &observed,
                            );
                            assert_eq!(
                                actual
                                    .scores
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                expected
                                    .scores
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                "offset={offset}, rows={row_count}, count={count}, pattern={pattern}"
                            );
                            assert_eq!(actual.parent.words, expected.parent.words);
                            assert_eq!(
                                actual
                                    .parent
                                    .masses
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                expected
                                    .parent
                                    .masses
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>()
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Both arenas and all sorting/scoring workspaces survive columns and shots.
/// Their buffers keep their high-water capacity for the decoder's lifetime by design.
/// The float binary frontier keeps first-installation order, determined only by
/// parent order and emission order, never by table capacity or earlier columns.
/// The N-ary float and integer frontiers keep ascending key order so their
/// multi-child merges preserve the left-to-right floating-point fold.
#[derive(Clone, Debug, Default)]
#[cfg_attr(
    any(test, feature = "runtime-checks"),
    expect(
        clippy::struct_excessive_bools,
        reason = "The check-only path observer extends existing private merge-selection flags without changing hot-path dispatch"
    )
)]
struct FrontierScratch<M> {
    parent: StateBuffer<M>,
    branches: StateBuffer<M>,
    indices: Vec<usize>,
    expansion_slots: Vec<u64>,
    expansion_base: u64,
    installed_parents: Vec<usize>,
    carried_before: Vec<CarriedScoreRow>,
    carried_after: Vec<CarriedScoreRow>,
    merge_keys: Vec<([u64; 4], usize)>,
    merge_keys_one: Vec<(u64, usize)>,
    merge_keys_two: Vec<([u64; 2], usize)>,
    merge_keys_three: Vec<([u64; 3], usize)>,
    packed_merge_keys: bool,
    compact_merge_records: Vec<u128>,
    compact_sort_scratch: Vec<u128>,
    narrow_merge_records: Vec<u64>,
    narrow_sort_scratch: Vec<u64>,
    use_narrow_merge_records: bool,
    use_compact_merge_records: bool,
    #[cfg(any(test, feature = "runtime-checks"))]
    use_generalized_merge_records: bool,
    merge_record_arrival_bits: u32,
    merge_word_masks: Vec<u64>,
    merge_word_indices: Vec<usize>,
    scores: Vec<M>,
    transposed: Vec<u64>,
    retained: Vec<bool>,
    detector_words: usize,
    stride: usize,
    detector_word_offset: usize,
}

impl<M: Copy> FrontierScratch<M> {
    fn reset(&mut self, syndrome: &[u64], logical: &[u64], touched: &[u64], mass: M) {
        self.parent.clear(self.stride);
        self.branches.clear(self.stride);
        self.detector_words = syndrome.len();
        self.detector_word_offset = 0;
        self.stride = syndrome.len() + logical.len();
        self.parent.words.extend_from_slice(syndrome);
        and_assign(&mut self.parent.words, touched);
        self.parent.words.extend_from_slice(logical);
        self.parent.masses.push(mass);
        debug_assert_eq!(
            self.parent.words.len(),
            self.parent.masses.len() * self.stride
        );
    }

    fn merge(&mut self, fold: impl Fn(M, M) -> M) {
        debug_assert_eq!(self.branches.suffix_sums, [] as [f64; 0]);
        self.sort_merge_indices();
        self.merge_sorted(fold);
    }

    /// Sorting preserves arrival order within each equal-key run. The
    /// first arrival is installed verbatim, then each subsequent arrival applies
    /// `fold(accumulated, next)` in arrival order.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Packed arrival indices are masked to at most ten bits and fit both 32-bit and 64-bit usize"
    )]
    fn merge_sorted(&mut self, fold: impl Fn(M, M) -> M) {
        self.parent.clear(self.stride);
        // Packed records hold a complete key above the original arrival index.
        let arrival_bits = self.merge_record_arrival_bits;
        let arrival_mask = (1_u64 << arrival_bits) - 1;
        if self.use_narrow_merge_records {
            merge_sorted_records(
                &mut self.parent,
                &self.branches,
                self.narrow_merge_records
                    .iter()
                    .map(|&record| (record >> arrival_bits, (record & arrival_mask) as usize)),
                self.stride,
                fold,
            );
            return;
        }
        if self.use_compact_merge_records {
            merge_sorted_records(
                &mut self.parent,
                &self.branches,
                self.compact_merge_records.iter().map(|&record| {
                    (
                        record >> arrival_bits,
                        (record & u128::from(arrival_mask)) as usize,
                    )
                }),
                self.stride,
                fold,
            );
            return;
        }
        // Packing changes the record representation, not the physical state.
        let record_width = if self.packed_merge_keys {
            2
        } else {
            self.merge_word_indices.len()
        };
        match record_width {
            0 | 1 => merge_sorted_records(
                &mut self.parent,
                &self.branches,
                self.merge_keys_one.iter().copied(),
                self.stride,
                fold,
            ),
            2 => merge_sorted_records(
                &mut self.parent,
                &self.branches,
                self.merge_keys_two.iter().copied(),
                self.stride,
                fold,
            ),
            3 => merge_sorted_records(
                &mut self.parent,
                &self.branches,
                self.merge_keys_three.iter().copied(),
                self.stride,
                fold,
            ),
            4 => merge_sorted_records(
                &mut self.parent,
                &self.branches,
                self.merge_keys.iter().copied(),
                self.stride,
                fold,
            ),
            _ => {
                self.parent.clear(self.stride);
                for &index in &self.indices {
                    let count = self.parent.masses.len();
                    if count != 0
                        && self.parent.key(count - 1, self.stride)
                            == self.branches.key(index, self.stride)
                    {
                        self.parent.masses[count - 1] =
                            fold(self.parent.masses[count - 1], self.branches.masses[index]);
                    } else {
                        self.parent.copy_state_with_score::<false>(
                            &self.branches,
                            index,
                            self.stride,
                        );
                    }
                }
            }
        }
    }

    #[cfg(any(test, feature = "runtime-checks"))]
    fn merge_reference(&mut self, fold: impl Fn(M, M) -> M) {
        self.sort_merge_indices_reference();
        self.parent.clear(self.stride);
        for &index in &self.indices {
            let count = self.parent.masses.len();
            if count != 0
                && self.parent.key(count - 1, self.stride) == self.branches.key(index, self.stride)
            {
                self.parent.masses[count - 1] =
                    fold(self.parent.masses[count - 1], self.branches.masses[index]);
            } else {
                self.parent.copy_state(&self.branches, index, self.stride);
            }
        }
    }

    /// Inline a four-word comparison prefix, omitting all-zero words for wide keys.
    /// Detector words precede logical words, each most-significant word first.
    /// Words zero in every branch can be omitted without changing key order.
    fn sort_merge_indices(&mut self) {
        #[cfg(any(test, feature = "runtime-checks"))]
        let mut reference = self.clone();
        self.sort_merge_indices_impl();
        #[cfg(any(test, feature = "runtime-checks"))]
        {
            reference.sort_merge_indices_reference();
            assert_eq!(
                self.indices, reference.indices,
                "exact merge and arrival order"
            );
            sort_equivalence_self_test();
        }
    }

    #[cfg_attr(
        any(test, feature = "runtime-checks"),
        expect(
            clippy::cast_possible_truncation,
            reason = "Decoded arrival indices are masked to nine or ten bits and cannot truncate on supported pointer widths"
        )
    )]
    fn sort_merge_indices_impl(&mut self) {
        self.packed_merge_keys = false;
        self.use_compact_merge_records = false;
        self.use_narrow_merge_records = false;
        #[cfg(any(test, feature = "runtime-checks"))]
        {
            self.use_generalized_merge_records = false;
        }
        self.merge_word_indices.clear();
        if self.stride > 4 {
            self.merge_word_masks.clear();
            self.merge_word_masks.resize(self.stride, 0);
            for key in self.branches.words.chunks_exact(self.stride) {
                for (mask, &word) in self.merge_word_masks.iter_mut().zip(key) {
                    *mask |= word;
                }
            }
        }
        self.merge_word_indices.extend(
            (0..self.detector_words)
                .rev()
                .chain((self.detector_words..self.stride).rev())
                .filter(|&word| self.stride <= 4 || self.merge_word_masks[word] != 0),
        );

        // Include the arrival index in the 128-bit record, rather than moving
        // a separate usize. The guarded mapping is injective and monotonic.
        let count = self.branches.masses.len();
        let width = self.merge_word_indices.len();
        // Preserve the existing nine-bit records and key budgets through 512
        // arrivals. A K=512 expansion can emit 1024 branches and needs ten bits.
        let arrival_bits = if count <= 512 { 9 } else { 10 };
        self.merge_record_arrival_bits = arrival_bits;
        #[cfg(any(test, feature = "runtime-checks"))]
        let arrival_mask = (1_u64 << arrival_bits) - 1;
        let narrow_key_bits = 64 - arrival_bits;
        'try_trimmed: {
            if (64..=1024).contains(&count) && (width == 2 || width == 3) {
                // Remove only bits proven zero in every branch. Each word's
                // significant span remains in its original lexicographic position.
                let mut masks = [0_u64; 3];
                if self.stride > 4 {
                    for (slot, mask) in masks.iter_mut().enumerate().take(width) {
                        *mask = self.merge_word_masks[self.merge_word_indices[slot]];
                    }
                } else {
                    // An OR-mask span can only widen. An excessive sampled span
                    // proves complete-key packing impossible; no keys are dropped.
                    for index in [0, (count - 1) / 3, 2 * (count - 1) / 3, count - 1] {
                        let key = self.branches.key(index, self.stride);
                        for slot in 0..width {
                            masks[slot] |= key[self.merge_word_indices[slot]];
                        }
                    }
                    let sampled_bits: u32 = masks
                        .iter()
                        .map(|&mask| {
                            if mask == 0 {
                                0
                            } else {
                                64 - mask.leading_zeros() - mask.trailing_zeros()
                            }
                        })
                        .sum();
                    if sampled_bits > narrow_key_bits {
                        break 'try_trimmed;
                    }
                    for key in self.branches.words.chunks_exact(self.stride) {
                        for slot in 0..width {
                            masks[slot] |= key[self.merge_word_indices[slot]];
                        }
                    }
                }
                let mut shifts = [0_u32; 3];
                let mut widths = [0_u32; 3];
                for slot in 0..width {
                    if masks[slot] != 0 {
                        shifts[slot] = masks[slot].trailing_zeros();
                        widths[slot] = 64 - masks[slot].leading_zeros() - shifts[slot];
                    }
                }
                // Reserve enough arrival bits without changing the key mapping
                // or equal-key fold order for the existing <=512 branch path.
                if widths.iter().sum::<u32>() <= narrow_key_bits {
                    self.narrow_merge_records.clear();
                    let first = self.merge_word_indices[0];
                    let second = self.merge_word_indices[1];
                    if width == 2 {
                        for (index, source) in self
                            .branches
                            .words
                            .chunks_exact(self.stride)
                            .take(count)
                            .enumerate()
                        {
                            let key = ((source[first] >> shifts[0]) << widths[1])
                                | (source[second] >> shifts[1]);
                            self.narrow_merge_records
                                .push((key << arrival_bits) | index as u64);
                        }
                    } else {
                        let third = self.merge_word_indices[2];
                        for (index, source) in self
                            .branches
                            .words
                            .chunks_exact(self.stride)
                            .take(count)
                            .enumerate()
                        {
                            let key = ((((source[first] >> shifts[0]) << widths[1])
                                | (source[second] >> shifts[1]))
                                << widths[2])
                                | (source[third] >> shifts[2]);
                            self.narrow_merge_records
                                .push((key << arrival_bits) | index as u64);
                        }
                    }
                    sort_parities(
                        &mut self.narrow_merge_records,
                        &mut self.narrow_sort_scratch,
                    );
                    self.use_narrow_merge_records = true;
                    self.use_compact_merge_records = true;
                    #[cfg(any(test, feature = "runtime-checks"))]
                    {
                        self.indices.clear();
                        self.indices.extend(
                            self.narrow_merge_records
                                .iter()
                                .map(|&v| (v & arrival_mask) as usize),
                        );
                    }
                    return;
                }
            }
        }
        if (64..=1024).contains(&count) && (width == 2 || width == 3) {
            self.compact_merge_records.clear();
            let mut eligible = true;
            if width == 2 {
                for (index, source) in self
                    .branches
                    .words
                    .chunks_exact(self.stride)
                    .take(count)
                    .enumerate()
                {
                    let high = source[self.merge_word_indices[0]];
                    let low = source[self.merge_word_indices[1]];
                    if low > 1 {
                        eligible = false;
                        break;
                    }
                    self.compact_merge_records.push(
                        (u128::from(high) << (arrival_bits + 1))
                            | (u128::from(low) << arrival_bits)
                            | index as u128,
                    );
                }
            } else {
                for (index, source) in self
                    .branches
                    .words
                    .chunks_exact(self.stride)
                    .take(count)
                    .enumerate()
                {
                    let high = source[self.merge_word_indices[0]];
                    let middle = source[self.merge_word_indices[1]];
                    let low = source[self.merge_word_indices[2]];
                    if high >> (63 - arrival_bits) != 0 || low > 1 {
                        eligible = false;
                        break;
                    }
                    self.compact_merge_records.push(
                        (u128::from(high) << (arrival_bits + 65))
                            | (u128::from(middle) << (arrival_bits + 1))
                            | (u128::from(low) << arrival_bits)
                            | index as u128,
                    );
                }
            }
            if eligible {
                sort_parities(
                    &mut self.compact_merge_records,
                    &mut self.compact_sort_scratch,
                );
                self.use_compact_merge_records = true;
                #[cfg(any(test, feature = "runtime-checks"))]
                {
                    self.indices.clear();
                    self.indices.extend(
                        self.compact_merge_records
                            .iter()
                            .map(|&v| (v & u128::from(arrival_mask)) as usize),
                    );
                }
                return;
            }
        }

        // Multibit joint classes do not fit the older logical<=1 layout. Pack
        // complete component spans only when their original lexicographic order
        // and every arrival index fit in u128; otherwise keep the same fallback.
        if self.try_pack_generalized_records(count, arrival_bits) {
            self.use_compact_merge_records = true;
            #[cfg(any(test, feature = "runtime-checks"))]
            {
                self.use_generalized_merge_records = true;
                self.indices.clear();
                self.indices.extend(
                    self.compact_merge_records
                        .iter()
                        .map(|&v| (v & u128::from(arrival_mask)) as usize),
                );
            }
            return;
        }

        // Preserve lexicographic key order and equal-key arrival order, while
        // moving only the key words needed by this column.
        if self.merge_word_indices.len() <= 1 {
            self.merge_keys_one.clear();
            for index in 0..self.branches.masses.len() {
                let key = self
                    .merge_word_indices
                    .first()
                    .map_or(0, |&word| self.branches.key(index, self.stride)[word]);
                self.merge_keys_one.push((key, index));
            }
            self.merge_keys_one.sort_unstable();
            #[cfg(any(test, feature = "runtime-checks"))]
            {
                self.indices.clear();
                self.indices
                    .extend(self.merge_keys_one.iter().map(|&(_, index)| index));
            }
            return;
        }
        if self.merge_word_indices.len() == 2 {
            self.merge_keys_two.clear();
            for index in 0..self.branches.masses.len() {
                let source = self.branches.key(index, self.stride);
                self.merge_keys_two.push((
                    [
                        source[self.merge_word_indices[0]],
                        source[self.merge_word_indices[1]],
                    ],
                    index,
                ));
            }
            self.merge_keys_two.sort_unstable();
            #[cfg(any(test, feature = "runtime-checks"))]
            {
                self.indices.clear();
                self.indices
                    .extend(self.merge_keys_two.iter().map(|&(_, index)| index));
            }
            return;
        }
        if self.merge_word_indices.len() == 3 {
            // Preserve lexicographic order in 128 bits when the first word
            // has a spare high bit and the last word is a single logical bit.
            // Keep arrival index as the final tie-breaker for identical keys.
            if self.branches.masses.len() >= 64 {
                self.merge_keys_two.clear();
                let mut eligible = true;
                for index in 0..self.branches.masses.len() {
                    let source = self.branches.key(index, self.stride);
                    let high = source[self.merge_word_indices[0]];
                    let low = source[self.merge_word_indices[1]];
                    let logical = source[self.merge_word_indices[2]];
                    if high >> 63 != 0 || logical > 1 {
                        eligible = false;
                        break;
                    }
                    self.merge_keys_two
                        .push(([(high << 1) | (low >> 63), (low << 1) | logical], index));
                }
                if eligible {
                    self.packed_merge_keys = true;
                    self.merge_keys_two.sort_unstable();
                    #[cfg(any(test, feature = "runtime-checks"))]
                    {
                        self.indices.clear();
                        self.indices
                            .extend(self.merge_keys_two.iter().map(|&(_, index)| index));
                    }
                    return;
                }
                // Any ineligible key requires the original full-width path.
            }
            self.merge_keys_three.clear();
            for index in 0..self.branches.masses.len() {
                let source = self.branches.key(index, self.stride);
                self.merge_keys_three.push((
                    [
                        source[self.merge_word_indices[0]],
                        source[self.merge_word_indices[1]],
                        source[self.merge_word_indices[2]],
                    ],
                    index,
                ));
            }
            self.merge_keys_three.sort_unstable();
            #[cfg(any(test, feature = "runtime-checks"))]
            {
                self.indices.clear();
                self.indices
                    .extend(self.merge_keys_three.iter().map(|&(_, index)| index));
            }
            return;
        }
        self.merge_keys.clear();
        for index in 0..self.branches.masses.len() {
            let source = self.branches.key(index, self.stride);
            let mut key = [0; 4];
            for (destination, &word) in key.iter_mut().zip(&self.merge_word_indices) {
                *destination = source[word];
            }
            self.merge_keys.push((key, index));
        }
        if self.merge_word_indices.len() <= 4 {
            // The arrival index reproduces the stable order of equal full keys.
            self.merge_keys.sort_unstable();
        } else {
            // The inline prefix decides most comparisons even for wide keys.
            // Resolve equal prefixes with the full key before the arrival index.
            self.merge_keys
                .sort_unstable_by(|(left_key, left), (right_key, right)| {
                    left_key.cmp(right_key).then_with(|| {
                        compare_state_words(
                            self.branches.key(*left, self.stride),
                            self.branches.key(*right, self.stride),
                            self.detector_words,
                        )
                        .then_with(|| left.cmp(right))
                    })
                });
        }
        if cfg!(any(test, feature = "runtime-checks")) || self.merge_word_indices.len() > 4 {
            self.indices.clear();
            self.indices
                .extend(self.merge_keys.iter().map(|&(_, index)| index));
        }
    }

    #[cfg(any(test, feature = "runtime-checks"))]
    fn sort_merge_indices_reference(&mut self) {
        self.merge_word_indices.clear();
        if self.stride > 4 {
            self.merge_word_masks.clear();
            self.merge_word_masks.resize(self.stride, 0);
            for key in self.branches.words.chunks_exact(self.stride) {
                for (mask, &word) in self.merge_word_masks.iter_mut().zip(key) {
                    *mask |= word;
                }
            }
        }
        self.merge_word_indices.extend(
            (0..self.detector_words)
                .rev()
                .chain((self.detector_words..self.stride).rev())
                .filter(|&word| self.stride <= 4 || self.merge_word_masks[word] != 0),
        );
        self.merge_keys.clear();
        for index in 0..self.branches.masses.len() {
            let source = self.branches.key(index, self.stride);
            let mut key = [0; 4];
            for (destination, &word) in key.iter_mut().zip(&self.merge_word_indices) {
                *destination = source[word];
            }
            self.merge_keys.push((key, index));
        }
        if self.merge_word_indices.len() <= 4 {
            // The arrival index reproduces the stable order of equal full keys.
            self.merge_keys.sort_unstable();
        } else {
            // The inline prefix decides most comparisons even for wide keys.
            // Resolve equal prefixes with the full key before the arrival index.
            self.merge_keys
                .sort_unstable_by(|(left_key, left), (right_key, right)| {
                    left_key.cmp(right_key).then_with(|| {
                        compare_state_words(
                            self.branches.key(*left, self.stride),
                            self.branches.key(*right, self.stride),
                            self.detector_words,
                        )
                        .then_with(|| left.cmp(right))
                    })
                });
        }
        self.indices.clear();
        self.indices
            .extend(self.merge_keys.iter().map(|&(_, index)| index));
    }

    fn try_pack_generalized_records(&mut self, count: usize, arrival_bits: u32) -> bool {
        let width = self.merge_word_indices.len();
        if !(64..=1024).contains(&count) || !(2..=4).contains(&width) {
            return false;
        }
        let budget = 128 - arrival_bits;
        let span = |mask: u64| {
            if mask == 0 {
                0
            } else {
                64 - mask.leading_zeros() - mask.trailing_zeros()
            }
        };
        let mut masks = [0_u64; 4];
        if self.stride > 4 {
            // The wide-key path already scanned every branch to find zero words.
            for (slot, mask) in masks.iter_mut().enumerate().take(width) {
                *mask = self.merge_word_masks[self.merge_word_indices[slot]];
            }
        } else {
            // Samples may prove failure, never success. Finish the full OR scan
            // before accepting a plan; an unseen bit must never be truncated.
            for index in [0, (count - 1) / 3, 2 * (count - 1) / 3, count - 1] {
                let source = self.branches.key(index, self.stride);
                for (slot, mask) in masks.iter_mut().enumerate().take(width) {
                    *mask |= source[self.merge_word_indices[slot]];
                }
            }
            if masks.iter().copied().map(span).sum::<u32>() > budget {
                return false;
            }
            for source in self.branches.words.chunks_exact(self.stride) {
                for (slot, mask) in masks.iter_mut().enumerate().take(width) {
                    *mask |= source[self.merge_word_indices[slot]];
                }
            }
        }
        let widths = masks.map(span);
        if widths.iter().sum::<u32>() > budget {
            return false;
        }
        let shifts = masks.map(|mask| if mask == 0 { 0 } else { mask.trailing_zeros() });
        self.compact_merge_records.clear();
        for (index, source) in self.branches.words.chunks_exact(self.stride).enumerate() {
            let mut key = 0_u128;
            for slot in 0..width {
                // Each component is at most 64 bits, and the checked total leaves
                // the arrival budget free. Zero and full-width spans are safe.
                key = (key << widths[slot])
                    | u128::from(source[self.merge_word_indices[slot]] >> shifts[slot]);
            }
            self.compact_merge_records
                .push((key << arrival_bits) | index as u128);
        }
        sort_parities(
            &mut self.compact_merge_records,
            &mut self.compact_sort_scratch,
        );
        true
    }

    /// Transpose the inclusive detector-word span read by the scoring rows.
    fn transpose_detectors(&mut self, first_word: usize, last_word: usize) {
        debug_assert!(first_word <= last_word);
        debug_assert!(last_word < self.detector_words);
        debug_assert_eq!(
            self.parent.words.len(),
            self.parent.masses.len() * self.stride
        );
        let count = self.parent.masses.len();
        self.transposed
            .resize((last_word - first_word + 1) * count, 0);
        if count == 0 {
            return;
        }
        for (word, candidates) in self.transposed.chunks_exact_mut(count).enumerate() {
            for (destination, key) in candidates
                .iter_mut()
                .zip(self.parent.words.chunks_exact(self.stride))
            {
                *destination = key[first_word + word];
            }
        }
    }

    // Preserve state/key order and every mass bit; only move retained slots.
    fn retain_in_place(&mut self) {
        let mut destination = 0;
        for (source, &keep) in self.retained.iter().enumerate() {
            if keep {
                if destination != source {
                    let from = source * self.stride;
                    // Keep forward compaction and safe overlapping-copy semantics.
                    // Constant lengths let the compiler specialize short states.
                    match self.stride {
                        1 => self.parent.words.copy_within(from..=from, destination),
                        2 => self
                            .parent
                            .words
                            .copy_within(from..from + 2, destination * 2),
                        3 => self
                            .parent
                            .words
                            .copy_within(from..from + 3, destination * 3),
                        4 => self
                            .parent
                            .words
                            .copy_within(from..from + 4, destination * 4),
                        _ => self
                            .parent
                            .words
                            .copy_within(from..from + self.stride, destination * self.stride),
                    }
                    self.parent.masses[destination] = self.parent.masses[source];
                }
                destination += 1;
            }
        }
        self.parent.words.truncate(destination * self.stride);
        self.parent.masses.truncate(destination);
        if !self.parent.suffix_sums.is_empty() {
            let mut retained = self.retained.iter();
            self.parent
                .suffix_sums
                .retain(|_| *retained.next().expect("one retention flag per state"));
        }
    }

    /// Copy survivors in input storage order for the next expansion.
    fn retain(&mut self) {
        self.branches.clear(self.stride);
        if self.parent.suffix_sums.is_empty() {
            self.retain_copy::<false>();
        } else {
            self.retain_copy::<true>();
        }
        std::mem::swap(&mut self.parent, &mut self.branches);
    }

    fn retain_copy<const CARRY: bool>(&mut self) {
        for (index, &keep) in self.retained.iter().enumerate() {
            if keep {
                self.branches
                    .copy_state_with_score::<CARRY>(&self.parent, index, self.stride);
            }
        }
    }
}

impl FrontierScratch<f64> {
    fn expand_binary<const CARRY: bool>(
        &mut self,
        column: &Column,
        observed: &[u64],
        suffix_values: &SuffixValues,
        updates: Option<&ScoreUpdates>,
        transitions: &mut u64,
    ) {
        #[cfg(any(test, feature = "runtime-checks"))]
        let mut reference = self.clone_frontier();
        #[cfg(any(test, feature = "runtime-checks"))]
        let mut reference_transitions = *transitions;
        let stride = column.compact.output.len() + self.stride - self.detector_words;
        match stride {
            1 => self.expand_binary_fixed::<CARRY, 1>(
                column,
                observed,
                suffix_values,
                updates,
                transitions,
            ),
            2 => self.expand_binary_fixed::<CARRY, 2>(
                column,
                observed,
                suffix_values,
                updates,
                transitions,
            ),
            3 => self.expand_binary_fixed::<CARRY, 3>(
                column,
                observed,
                suffix_values,
                updates,
                transitions,
            ),
            4 => self.expand_binary_fixed::<CARRY, 4>(
                column,
                observed,
                suffix_values,
                updates,
                transitions,
            ),
            _ => self.expand_binary_fixed::<CARRY, 0>(
                column,
                observed,
                suffix_values,
                updates,
                transitions,
            ),
        }
        #[cfg(any(test, feature = "runtime-checks"))]
        {
            reference.expand_binary_reference::<CARRY>(
                column,
                observed,
                suffix_values,
                updates,
                &mut reference_transitions,
            );
            assert_eq!(
                *transitions, reference_transitions,
                "scalar column transition count"
            );
            let mut actual = self.clone_frontier();
            actual.sort_parent_by_key();
            assert_eq!(
                actual.parent.words, reference.parent.words,
                "merged state keys"
            );
            assert!(
                actual
                    .parent
                    .masses
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(reference.parent.masses.iter().map(|x| x.to_bits())),
                "merged mass bits"
            );
            assert!(
                actual
                    .parent
                    .suffix_sums
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(reference.parent.suffix_sums.iter().map(|x| x.to_bits())),
                "canonical carried score bits"
            );
            assert!(
                (1..actual.parent.masses.len()).all(|i| compare_state_words(
                    actual.parent.key(i - 1, stride),
                    actual.parent.key(i, stride),
                    actual.detector_words
                ) == Ordering::Less),
                "distinct output keys"
            );
        }
    }

    fn expand_binary_fixed<const CARRY: bool, const N: usize>(
        &mut self,
        column: &Column,
        observed: &[u64],
        suffix_values: &SuffixValues,
        updates: Option<&ScoreUpdates>,
        transitions: &mut u64,
    ) {
        if CARRY {
            let updates = updates.expect("carried scoring has column updates");
            CarriedScoreRow::resolve(
                &mut self.carried_before,
                &updates.before,
                self.detector_word_offset,
                observed,
                suffix_values,
            );
            CarriedScoreRow::resolve(
                &mut self.carried_after,
                &updates.after,
                column.compact.first_word,
                observed,
                suffix_values,
            );
        }
        self.branches.clear(self.stride);
        // A Vec<f64> cannot exceed isize::MAX bytes, so these capacity
        // calculations fit usize even for an exact, unpruned frontier.
        let children_max = self.parent.masses.len() * 2;
        let capacity = (children_max * 2).max(2).next_power_of_two();
        if self.expansion_slots.len() < capacity {
            self.expansion_slots.resize(capacity, 0);
        }
        // A live slot holds `base + index + 1`, in an interval of slot values
        // reserved for this column. Zeroed slots and slots written by earlier
        // columns hold at most `base`, so they are stale without clearing the table.
        let span = children_max as u64;
        if self.expansion_base.checked_add(span).is_none() {
            self.expansion_slots.fill(0);
            self.expansion_base = 0;
        }
        let base = self.expansion_base;
        self.expansion_base += span;
        self.installed_parents.clear();
        let stride = if N == 0 {
            column.compact.output.len() + self.stride - self.detector_words
        } else {
            N
        };
        // Probe only this column's capacity so a small frontier stays compact
        // after a large one; stale slots are stale at any position.
        let mask = capacity - 1;
        let shift = u64::BITS - capacity.trailing_zeros();
        #[cfg(any(test, feature = "runtime-checks"))]
        let mut scalar = StateBuffer::<f64>::default();
        #[cfg(any(test, feature = "runtime-checks"))]
        let mut scalar_transitions = *transitions;
        let parent_sums = if CARRY {
            &self.parent.suffix_sums[..self.parent.masses.len()]
        } else {
            &[]
        };
        let before = self.carried_before.as_slice();
        let after = self.carried_after.as_slice();
        let mut remaining = self.parent.words.as_slice();
        debug_assert_eq!(remaining.len(), self.parent.masses.len() * self.stride);
        for (parent, &mass) in self.parent.masses.iter().enumerate() {
            // split_at also handles zero-width keys: masses still drive the loop.
            let (state, rest) = remaining.split_at(self.stride);
            remaining = rest;
            let base_mass = mass + column.log_one_minus_probability;
            let first = self.branches.masses.len();
            column.emit_compact_pair::<CARRY>(
                &mut self.branches,
                state,
                observed,
                base_mass,
                base_mass + column.log_odds,
                transitions,
            );
            #[cfg(any(test, feature = "runtime-checks"))]
            {
                scalar.clear(stride);
                column.emit_compact(
                    &mut scalar,
                    state,
                    observed,
                    false,
                    base_mass,
                    &mut scalar_transitions,
                );
                column.emit_compact(
                    &mut scalar,
                    state,
                    observed,
                    true,
                    base_mass + column.log_odds,
                    &mut scalar_transitions,
                );
                assert_eq!(
                    &self.branches.words[first * stride..],
                    scalar.words,
                    "per-parent emitted keys and arrival order"
                );
                assert!(
                    self.branches.masses[first..]
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(scalar.masses.iter().map(|x| x.to_bits())),
                    "per-parent emitted mass bits"
                );
            }
            if CARRY {
                let mut sum_before = parent_sums[parent];
                for row in before {
                    sum_before -= row.value(state);
                }
                let score = |key: &[u64]| {
                    let mut sum = sum_before;
                    for row in after {
                        sum += row.value(key);
                    }
                    sum
                };
                let words = &self.branches.words[first * stride..];
                if N != 0 {
                    let (keys, remainder) = words.as_chunks::<N>();
                    debug_assert_eq!(remainder, [] as [u64; 0]);
                    if let [left, right] = keys {
                        // Interleave independent sums, preserving each child's row order.
                        let (mut left_sum, mut right_sum) = (sum_before, sum_before);
                        for row in after {
                            left_sum += row.value(left);
                            right_sum += row.value(right);
                        }
                        self.branches
                            .suffix_sums
                            .extend_from_slice(&[left_sum, right_sum]);
                    } else {
                        self.branches
                            .suffix_sums
                            .extend(keys.iter().map(|key| score(key)));
                    }
                } else if stride != 0 {
                    self.branches
                        .suffix_sums
                        .extend(words.chunks_exact(stride).map(score));
                } else {
                    // No detector or logical words; there may still be two children.
                    self.branches
                        .suffix_sums
                        .extend((first..self.branches.masses.len()).map(|_| score(&[])));
                }
            }
            let mut child = first;
            while child < self.branches.masses.len() {
                let key = self.branches.key(child, stride);
                let fixed: [u64; N] = if N == 0 {
                    [0; N]
                } else {
                    key.try_into()
                        .expect("specialized key width matches column stride")
                };
                let mut hash = 0x9e37_79b9_7f4a_7c15_u64;
                for &word in if N == 0 { key } else { &fixed } {
                    hash ^= hash >> 32;
                    hash = (hash ^ word).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                }
                // Index with the top bits: the last multiply spreads every bit of
                // the last word into them, and each xor-shift feeds the high half of
                // an earlier product into the next multiply.
                let mut slot =
                    usize::try_from(hash >> shift).expect("hash index is below the table capacity");
                loop {
                    // Test age in u64 before converting: stale differences can
                    // exceed usize on 32-bit targets.
                    let decoded = self.expansion_slots[slot]
                        .wrapping_sub(base)
                        .wrapping_sub(1);
                    if decoded >= children_max as u64 {
                        self.expansion_slots[slot] = base + child as u64 + 1;
                        if CARRY {
                            self.installed_parents.push(parent);
                        }
                        child += 1;
                        break;
                    }
                    let index =
                        usize::try_from(decoded).expect("live slot index is below child count");
                    let installed = self.branches.key(index, stride);
                    let equal = if N == 0 {
                        installed == key
                    } else {
                        let installed: &[u64; N] = installed
                            .try_into()
                            .expect("specialized key width matches column stride");
                        *installed == fixed
                    };
                    if equal {
                        // Parent keys are unique and every bit a binary column drops
                        // from the key is a closing bit pinned to the observed
                        // syndrome, so a key receives at most one child of each branch
                        // type. This two-input fold is commutative; a third child of
                        // one key would make the mass depend on arrival order.
                        self.branches.masses[index] =
                            logaddexp(self.branches.masses[index], self.branches.masses[child]);
                        if CARRY
                            && compare_state_words(
                                state,
                                self.parent.key(self.installed_parents[index], self.stride),
                                self.detector_words,
                            ) == Ordering::Less
                        {
                            self.branches.suffix_sums[index] = self.branches.suffix_sums[child];
                            self.installed_parents[index] = parent;
                        }
                        // Equal parents keep the installed untoggled child's score.
                        // At most one unresolved sibling follows this tail child.
                        let last = self.branches.masses.len() - 1;
                        if child != last {
                            self.branches
                                .words
                                .copy_within(last * stride..(last + 1) * stride, child * stride);
                            self.branches.masses[child] = self.branches.masses[last];
                            if CARRY {
                                self.branches.suffix_sums[child] = self.branches.suffix_sums[last];
                            }
                        }
                        self.branches.words.truncate(last * stride);
                        self.branches.masses.pop();
                        if CARRY {
                            self.branches.suffix_sums.pop();
                        }
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
        #[cfg(any(test, feature = "runtime-checks"))]
        assert_eq!(
            *transitions, scalar_transitions,
            "per-parent scalar transition count"
        );
        // Clear with the old stride before handing over either buffer, including
        // an empty output. Both buffers are consistent with the new layout.
        self.parent.clear(self.stride);
        std::mem::swap(&mut self.parent, &mut self.branches);
        self.stride = stride;
        self.detector_words = column.compact.output.len();
        self.detector_word_offset = column.compact.first_word;
    }

    // The oracles need the states and their layout, not the sorting and hashing workspaces.
    #[cfg(any(test, feature = "runtime-checks"))]
    fn clone_frontier(&self) -> Self {
        Self {
            parent: self.parent.clone(),
            stride: self.stride,
            detector_words: self.detector_words,
            detector_word_offset: self.detector_word_offset,
            ..Self::default()
        }
    }

    #[cfg(any(test, feature = "runtime-checks"))]
    fn sort_parent_by_key(&mut self) {
        let mut indices: Vec<_> = (0..self.parent.masses.len()).collect();
        indices.sort_unstable_by(|&left, &right| {
            compare_state_words(
                self.parent.key(left, self.stride),
                self.parent.key(right, self.stride),
                self.detector_words,
            )
        });
        let mut sorted = StateBuffer::default();
        for index in indices {
            sorted.copy_state(&self.parent, index, self.stride);
        }
        self.parent = sorted;
    }

    #[cfg(any(test, feature = "runtime-checks"))]
    fn expand_binary_reference<const CARRY: bool>(
        &mut self,
        column: &Column,
        observed: &[u64],
        suffix_values: &SuffixValues,
        updates: Option<&ScoreUpdates>,
        transitions: &mut u64,
    ) {
        self.sort_parent_by_key();
        self.branches.clear(self.stride);
        let stride = column.compact.output.len() + self.stride - self.detector_words;
        for parent in 0..self.parent.masses.len() {
            let state = self.parent.key(parent, self.stride);
            let first = self.branches.masses.len();
            let mass = self.parent.masses[parent] + column.log_one_minus_probability;
            column.emit_compact(
                &mut self.branches,
                state,
                observed,
                false,
                mass,
                transitions,
            );
            column.emit_compact(
                &mut self.branches,
                state,
                observed,
                true,
                mass + column.log_odds,
                transitions,
            );
            if CARRY {
                let updates = updates.expect("carried reference has column updates");
                let mut base = self.parent.suffix_sums[parent];
                for row in &updates.before {
                    base -= suffix_row_value(
                        row,
                        state,
                        self.detector_word_offset,
                        observed,
                        suffix_values,
                    );
                }
                for child in first..self.branches.masses.len() {
                    let key = self.branches.key(child, stride);
                    let mut sum = base;
                    for row in &updates.after {
                        sum += suffix_row_value(
                            row,
                            key,
                            column.compact.first_word,
                            observed,
                            suffix_values,
                        );
                    }
                    self.branches.suffix_sums.push(sum);
                }
            }
        }
        self.parent.clear(self.stride);
        self.stride = stride;
        self.detector_words = column.compact.output.len();
        self.detector_word_offset = column.compact.first_word;
        self.merge_reference(logaddexp);
    }
}

fn compare_state_words(left: &[u64], right: &[u64], detector_words: usize) -> Ordering {
    compare_words_as_unsigned(&left[..detector_words], &right[..detector_words])
        .then_with(|| compare_words_as_unsigned(&left[detector_words..], &right[detector_words..]))
}

/// A column's compatibility masks and syndrome are shared by every branch.
struct BranchContext<'a> {
    detector_words: usize,
    has_closing_detectors: bool,
    close_mask: &'a [u64],
    active_mask: &'a [u64],
    observed: &'a [u64],
}

impl BranchContext<'_> {
    fn emit<M: Copy>(
        &self,
        destination: &mut StateBuffer<M>,
        parent: &[u64],
        toggles: Option<(&[u64], &[u64])>,
        mass: M,
        transitions: &mut u64,
    ) {
        debug_assert_eq!(self.close_mask.len(), self.detector_words);
        debug_assert_eq!(self.active_mask.len(), self.detector_words);
        debug_assert_eq!(self.observed.len(), self.detector_words);
        debug_assert_eq!(
            destination.words.len(),
            destination.masses.len() * parent.len()
        );
        *transitions += 1;
        // Check compatibility before copying a branch that will be discarded.
        // Most columns close no detector: skip the per-state scan entirely.
        if self.has_closing_detectors {
            let syndrome = &parent[..self.detector_words];
            let incompatible = if let Some((detector_toggle, _)) = toggles {
                syndrome
                    .iter()
                    .zip(detector_toggle)
                    .zip(self.observed)
                    .zip(self.close_mask)
                    .any(|(((&accumulated, &toggle), &expected), &closing)| {
                        (accumulated ^ toggle ^ expected) & closing != 0
                    })
            } else {
                syndrome.iter().zip(self.observed).zip(self.close_mask).any(
                    |((&accumulated, &expected), &closing)| (accumulated ^ expected) & closing != 0,
                )
            };
            if incompatible {
                return;
            }
        }
        let start = destination.words.len();
        destination.words.extend_from_slice(parent);
        let (syndrome, logical) = destination.words[start..].split_at_mut(self.detector_words);
        if let Some((detector_toggle, logical_toggle)) = toggles {
            xor_assign(syndrome, detector_toggle);
            xor_assign(logical, logical_toggle);
        }
        and_assign(syndrome, self.active_mask);
        destination.masses.push(mass);
        debug_assert_eq!(
            destination.words.len(),
            destination.masses.len() * parent.len()
        );
    }
}

#[derive(Clone, Copy)]
struct MaxLogDecodeStats {
    peak_retained_states: usize,
    processed_columns: usize,
    transitions: u64,
    dropped_states: u64,
    dropped_log_mass: i64,
    bp_seconds: f64,
    k_capped: bool,
    delta_pruned: bool,
}

#[derive(Clone, Debug)]
struct BpScoreState {
    scratch: BpScratch,
    posterior: Vec<f64>,
    residual_syndrome: Vec<u8>,
    suffix_values: SuffixValues,
    row_moments: Vec<f64>,
    column_moments: Vec<f64>,
}

impl BpScoreState {
    fn new(graph: &BpGraph, suffix_values: SuffixValues, num_detectors: usize) -> Self {
        debug_assert_eq!(graph.check_count(), num_detectors);
        let scratch = BpScratch::new(graph);
        let posterior = vec![0.0; graph.mechanism_count()];
        let residual_syndrome = vec![0; graph.check_count()];
        let row_moments = vec![1.0; num_detectors];
        let column_moments = vec![0.0; graph.mechanism_count()];
        Self {
            scratch,
            posterior,
            residual_syndrome,
            suffix_values,
            row_moments,
            column_moments,
        }
    }
}

type RawColumn = (Vec<u64>, Vec<u64>, f64);

/// Structured outcome of one trellis engine attempt.
///
/// This preserves work telemetry for a no-path outcome so higher-level decode
/// policies can retry without duplicating engine logic.
pub enum TrellisDecodeAttempt {
    /// The attempt retained at least one terminal state.
    Success(TrellisResult),
    /// The attempt retained no path for the observed syndrome.
    NoPath {
        /// Error reported when no higher-level retry succeeds.
        error: DecoderError,
        /// Candidate branch evaluations performed by this attempt.
        transitions: u64,
        /// States discarded before the empty column.
        dropped_states: u64,
        /// Wall-clock seconds the shot's single BP refresh took, repeated on
        /// every attempt of that shot; never sum it across attempts.
        bp_seconds: f64,
    },
    /// A non-retryable decoding error.
    Error(DecoderError),
}

impl TrellisDecodeAttempt {
    fn into_result(self) -> Result<TrellisResult, DecoderError> {
        match self {
            Self::Success(result) => Ok(result),
            Self::NoPath { error, .. } | Self::Error(error) => Err(error),
        }
    }
}

/// Ordered, pruned dynamic-programming decoder for sparse DEMs and factor models.
#[derive(Clone, Debug)]
pub struct TrellisDecoder {
    model: Arc<TrellisModel>,
    scratch: TrellisScratch,
}

/// Progress of an exact batch attempt split across bounded column ranges.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TrellisBoundedProgress {
    /// Columns in completely successful ranges. A failed range may have done
    /// additional work, recorded exactly in the terminal attempt's telemetry.
    pub completed_columns: usize,
    /// Total columns in this model's binary kernel.
    pub total_columns: usize,
    /// The attempt can be consumed by [`TrellisResumableDecoder::finish`].
    pub ready_to_finish: bool,
}

/// An owning, exact resumable binary-float batch decoder.
///
/// This changes only the boundaries of calls into the existing column walk.
/// The full syndrome, scoring inputs, pruning parameters and arithmetic order
/// stay fixed for the attempt. It does not retain a beam between input windows.
/// Owning the decoder prevents another API from changing its prepared scratch
/// while an attempt is pending. Existing [`TrellisDecoder`] APIs are unchanged.
///
/// A column budget bounds actual DP columns, not milliseconds. Model creation,
/// [`Self::begin`] (including any BP refresh), and [`Self::finish`] have separate
/// costs and must be timed separately when a host imposes invocation limits.
pub struct TrellisResumableDecoder {
    decoder: TrellisDecoder,
    attempt: Option<BoundedBinaryAttempt>,
}

struct BoundedBinaryAttempt {
    next_column: usize,
    total_columns: usize,
    bp_ran: bool,
    bp_seconds: f64,
    terminal: Option<TrellisDecodeAttempt>,
}

impl BoundedBinaryAttempt {
    fn progress(&self) -> TrellisBoundedProgress {
        TrellisBoundedProgress {
            completed_columns: self.next_column,
            total_columns: self.total_columns,
            ready_to_finish: self.terminal.is_some() || self.next_column == self.total_columns,
        }
    }
}

#[derive(Clone, Debug)]
struct TrellisScratch {
    observed: Vec<u64>,
    prepared: Option<(bool, f64)>,
    bp_refreshes: u64,
    bp_score: Option<BpScoreState>,
    float_progress: BinaryProgress,
    int_frontier: FrontierScratch<i64>,
}

impl TrellisScratch {
    fn new(model: &TrellisModel) -> Self {
        Self {
            observed: Vec::new(),
            prepared: None,
            bp_refreshes: 0,
            bp_score: model.bp_graph.as_ref().map(|graph| {
                BpScoreState::new(
                    graph,
                    SuffixValues::new(
                        model.suffix_epochs.len(),
                        model.suffix_values.int_metric_scale,
                    ),
                    model.num_detectors,
                )
            }),
            float_progress: BinaryProgress::default(),
            int_frontier: FrontierScratch::default(),
        }
    }
}

/// Scratch and cumulative telemetry across one or more binary column ranges.
#[derive(Clone, Debug)]
struct BinaryProgress {
    frontier: FrontierScratch<f64>,
    transitions: u64,
    dropped_states: u64,
    dropped_log_mass: f64,
    k_capped: bool,
    delta_pruned: bool,
    conditioned: bool,
    peak_retained_states: usize,
}

impl Default for BinaryProgress {
    fn default() -> Self {
        let frontier = FrontierScratch::default();
        let peak_retained_states = frontier.parent.masses.len();
        Self {
            frontier,
            transitions: 0,
            dropped_states: 0,
            dropped_log_mass: f64::NEG_INFINITY,
            k_capped: false,
            delta_pruned: false,
            conditioned: false,
            peak_retained_states,
        }
    }
}

impl BinaryProgress {
    fn reset(&mut self, model: &TrellisModel, params: PruneParams) {
        self.frontier.reset(
            &model.forced_syndrome,
            &model.forced_logical,
            &model.touched_detectors,
            0.0,
        );
        if model.carries_score(params) {
            self.frontier.parent.suffix_sums.push(0.0);
        }
        self.transitions = 0;
        self.dropped_states = 0;
        self.dropped_log_mass = f64::NEG_INFINITY;
        self.k_capped = false;
        self.delta_pruned = false;
        self.conditioned = false;
        self.peak_retained_states = self.frontier.parent.masses.len();
    }
}

#[derive(Clone, Copy, Debug)]
enum BinaryFailure {
    NoPath,
    UnusableScores,
}

impl BinaryFailure {
    fn error(self) -> DecoderError {
        match self {
            Self::NoPath => unexplainable_error(),
            Self::UnusableScores => DecoderError::InternalError(
                "pruning emptied a nonempty frontier; candidate scores were not finite".into(),
            ),
        }
    }
}

#[derive(Debug)]
struct TrellisModel {
    bp_graph: Option<BpGraph>,
    config: TrellisConfig,
    kernel: Kernel,
    score_updates: Vec<ScoreUpdates>,
    num_detectors: usize,
    detector_words: usize,
    logical_words: usize,
    touched_detectors: Vec<u64>,
    forced_syndrome: Vec<u64>,
    forced_logical: Vec<u64>,
    suffix_epochs: Vec<SuffixEpoch>,
    suffix_values: SuffixValues,
    build_seconds: f64,
}

impl TrellisDecoder {
    /// Construct a decoder from a sparse detector error model.
    ///
    /// Zero-probability mechanisms are discarded and probability-one mechanisms
    /// are folded into the initial state after validating the optional ordering
    /// permutation. When configured, indistinguishable probabilistic mechanisms
    /// are merged in their ordered sequence before deadline and suffix data are
    /// constructed. All indices and probabilities are checked.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError::InvalidConfiguration`] for invalid pruning
    /// parameters, probabilities, indices, column order, or suffix-record widths,
    /// or when `incremental_score` is combined with the integer metric or a
    /// non-finite static suffix value with BP scoring off.
    ///
    /// # Panics
    ///
    /// Panics if the internal post-filter BP graph and DP column counts differ.
    pub fn from_sparse_dem(dem: &SparseDem, config: TrellisConfig) -> Result<Self, DecoderError> {
        let build_started = timer_start();
        validate_config(&config, dem.mechanisms.len())?;

        let detector_words = checked_detector_words(dem.num_detectors)? as usize;
        let logical_words = words_for(dem.num_observables);
        let order = config
            .column_order
            .clone()
            .unwrap_or_else(|| (0..dem.mechanisms.len()).collect());
        let mut raw_columns: Vec<RawColumn> = Vec::with_capacity(dem.mechanisms.len());
        #[cfg(debug_assertions)]
        let mut probabilistic_order = Vec::with_capacity(dem.mechanisms.len());
        let mut forced_syndrome = vec![0; detector_words];
        let mut forced_logical = vec![0; logical_words];

        for mechanism_index in order {
            let (probability, detectors, observables) = &dem.mechanisms[mechanism_index];
            validate_probability(*probability, mechanism_index)?;
            validate_indices(
                detectors,
                dem.num_detectors,
                "detector",
                "mechanism",
                mechanism_index,
            )?;
            validate_indices(
                observables,
                dem.num_observables,
                "observable",
                "mechanism",
                mechanism_index,
            )?;
            if *probability == 0.0 {
                continue;
            }

            let detector_toggle = indices_to_words(detectors, detector_words);
            let logical_toggle = indices_to_words(observables, logical_words);
            if probability.to_bits() == 1.0_f64.to_bits() {
                xor_assign(&mut forced_syndrome, &detector_toggle);
                xor_assign(&mut forced_logical, &logical_toggle);
                continue;
            }

            raw_columns.push((detector_toggle, logical_toggle, *probability));
            #[cfg(debug_assertions)]
            probabilistic_order.push(mechanism_index);
        }

        #[cfg(debug_assertions)]
        {
            let expected_probabilistic_order: Vec<usize> = dem
                .mechanisms
                .iter()
                .enumerate()
                .filter_map(|(index, (probability, _, _))| {
                    (*probability != 0.0 && probability.to_bits() != 1.0_f64.to_bits())
                        .then_some(index)
                })
                .collect();
            let mut sorted_probabilistic_order = probabilistic_order;
            sorted_probabilistic_order.sort_unstable();
            debug_assert_eq!(sorted_probabilistic_order, expected_probabilistic_order);
        }

        if config.merge_indistinguishable {
            raw_columns = merge_indistinguishable_columns(raw_columns);
        }

        let bp_graph = if config.bp_score_iterations > 0
            && !(config.k == usize::MAX && config.delta.is_infinite())
        {
            // This graph is deliberately built from exactly the post-order,
            // post-zero/one-filter, post-merge column sequence consumed by the
            // DP, never from the raw DEM mechanisms. Posterior index j therefore
            // corresponds to DP column j.
            let bp_dem = SparseDem {
                mechanisms: raw_columns
                    .iter()
                    .map(|(detector_words, _, probability)| {
                        let detectors = set_bits(detector_words)
                            .map(|detector| {
                                u32::try_from(detector).map_err(|_| {
                                    DecoderError::InvalidConfiguration(format!(
                                        "detector index {detector} does not fit u32"
                                    ))
                                })
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        Ok((*probability, detectors, Vec::new()))
                    })
                    .collect::<Result<Vec<_>, DecoderError>>()?,
                detector_coords: BTreeMap::new(),
                num_detectors: dem.num_detectors,
                num_observables: 0,
            };
            let graph = BpGraph::from_sparse_dem(&bp_dem)?;
            assert_eq!(
                graph.mechanism_count(),
                raw_columns.len(),
                "BP mechanisms must correspond one-for-one with DP columns"
            );
            Some(graph)
        } else {
            None
        };

        let mut touched_detectors = vec![0; detector_words];
        let mut last_touch = vec![None; dem.num_detectors];
        for (column_index, (detectors, _, _)) in raw_columns.iter().enumerate() {
            or_assign(&mut touched_detectors, detectors);
            for detector in set_bits(detectors) {
                last_touch[detector] = Some(column_index);
            }
        }

        // Seed with the forced contribution: detectors carrying a forced bit
        // must stay in every active mask until their closing column, or the
        // per-step projection would erase the bit before that column arrives.
        // Forced-only detectors have no probabilistic closing column and are
        // handled by the precheck instead, so they are not active DP state.
        // The hash merge of the float binary walk relies on this: a detector bit
        // leaves the state key only at its closing column, where it is pinned to
        // the observed syndrome, so one key receives at most two children.
        let mut open_detectors = forced_syndrome.clone();
        and_assign(&mut open_detectors, &touched_detectors);
        let mut columns = Vec::with_capacity(raw_columns.len());
        let mut column_moments = Vec::with_capacity(raw_columns.len());
        let mut previous_span = (0, detector_words);
        for (column_index, (detector_toggle, logical_toggle, probability)) in
            raw_columns.into_iter().enumerate()
        {
            or_assign(&mut open_detectors, &detector_toggle);
            let mut close_mask = vec![0; detector_words];
            // A detector can close here only when this column touches it.
            // Normalized set bits enumerate the same ascending detector indices.
            for detector in set_bits(&detector_toggle) {
                if last_touch[detector] == Some(column_index) {
                    set_bit(&mut close_mask, detector);
                }
            }
            and_not_assign(&mut open_detectors, &close_mask);

            column_moments.push(1.0 - 2.0 * probability);
            let log_odds = libm::log(probability / (1.0 - probability));
            let log_one_minus_probability = libm::log(1.0 - probability);
            let compact = CompactColumn::new(
                previous_span,
                &open_detectors,
                &close_mask,
                &detector_toggle,
            );
            previous_span = (compact.first_word, compact.output.len());
            columns.push(Column {
                compact,
                detector_toggle,
                logical_toggle,
                has_closing_detectors: close_mask.iter().any(|&mask| mask != 0),
                close_mask,
                active_mask: open_detectors.clone(),
                suffix_compatibility: Vec::new(),
                log_odds,
                log_one_minus_probability,
                log_odds_int: quantize_metric(log_odds, config.int_metric_scale),
                log_one_minus_probability_int: quantize_metric(
                    log_one_minus_probability,
                    config.int_metric_scale,
                ),
            });
        }

        let (suffix_epochs, suffix_tables) = build_suffix_epochs(
            columns
                .iter()
                .map(|column| (&column.active_mask[..], &column.detector_toggle[..])),
            dem.num_detectors,
        )?;
        for (column, rows) in columns.iter_mut().zip(suffix_tables) {
            column.suffix_compatibility = rows;
        }
        let mut suffix_values = SuffixValues::new(
            suffix_epochs.len(),
            (config.metric_mode == MetricMode::MaxLogInt).then_some(config.int_metric_scale),
        );
        suffix_values.fill(
            &suffix_epochs,
            &mut vec![1.0; dem.num_detectors],
            |column, _| column_moments[column],
        );

        debug_assert_model_invariants(&columns, &touched_detectors);
        let score_updates = if config.incremental_score {
            build_score_updates(&columns, &suffix_values, config.bp_score_iterations == 0)?
        } else {
            Vec::new()
        };
        let mut model = TrellisModel {
            config,
            kernel: Kernel::Binary(columns),
            score_updates,
            num_detectors: dem.num_detectors,
            detector_words,
            logical_words,
            touched_detectors,
            forced_syndrome,
            forced_logical,
            bp_graph,
            suffix_epochs,
            suffix_values,
            build_seconds: 0.0,
        };
        let scratch = TrellisScratch::new(&model);
        model.build_seconds = timer_seconds(build_started);
        Ok(Self {
            scratch,
            model: Arc::new(model),
        })
    }

    /// Construct a decoder from a validated multi-outcome factor model.
    ///
    /// Binary-shaped models delegate to [`Self::from_sparse_dem`] and are
    /// bitwise-identical to the equivalent sparse DEM parameterized by each
    /// toggle probability. A stored baseline may differ from that DEM's implied
    /// complement only when the induced relative baseline log-mass error is
    /// within the engine's `1e-9` acceptance tolerance. Models containing any
    /// genuinely multi-outcome factor use the N-ary kernel.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError::InvalidConfiguration`] for invalid pruning or
    /// ordering configuration, or when binary-only BP scoring or mechanism
    /// merging is requested for a genuinely N-ary model, or if suffix-record
    /// widths exceed their limits; `incremental_score` also rejects N-ary models,
    /// the integer metric, and non-finite static suffix values with BP scoring off.
    pub fn from_factor_model(
        model: &FactorModel,
        config: TrellisConfig,
    ) -> Result<Self, DecoderError> {
        let normalized_factors = model.normalized_factors();
        if normalized_factors
            .iter()
            .all(|factor| !matches!(factor, NormalizedFactor::Nary(_)))
        {
            let mechanisms = normalized_factors
                .into_iter()
                .map(|factor| match factor {
                    NormalizedFactor::Forced(outcome) => {
                        (1.0, outcome.detectors, outcome.observables)
                    }
                    NormalizedFactor::Binary { toggle, .. } => {
                        (toggle.probability, toggle.detectors, toggle.observables)
                    }
                    NormalizedFactor::Nary(_) => unreachable!("model was classified binary-shaped"),
                })
                .collect();
            let dem = SparseDem {
                mechanisms,
                detector_coords: BTreeMap::new(),
                num_detectors: model.num_detectors(),
                num_observables: model.num_observables(),
            };
            return Self::from_sparse_dem(&dem, config);
        }

        if config.incremental_score {
            return Err(DecoderError::InvalidConfiguration(
                "incremental_score requires a binary model; disable incremental_score for N-ary factors".into(),
            ));
        }
        if config.bp_score_iterations > 0 && !(config.k == usize::MAX && config.delta.is_infinite())
        {
            return Err(DecoderError::InvalidConfiguration(
                "BP-guided pruning requires a binary model".into(),
            ));
        }
        if config.merge_indistinguishable {
            return Err(DecoderError::InvalidConfiguration(
                "indistinguishable-mechanism merging is defined for binary mechanisms only".into(),
            ));
        }
        validate_config(&config, model.factors().len())?;

        let build_started = timer_start();
        let detector_words = checked_detector_words(model.num_detectors())? as usize;
        let logical_words = words_for(model.num_observables());
        let order = config
            .column_order
            .clone()
            .unwrap_or_else(|| (0..model.factors().len()).collect());
        let mut forced_syndrome = vec![0; detector_words];
        let mut forced_logical = vec![0; logical_words];
        let mut raw_columns: Vec<Vec<ColumnOutcome>> = Vec::with_capacity(model.factors().len());
        let mut normalized_factors: Vec<Option<NormalizedFactor>> =
            normalized_factors.into_iter().map(Some).collect();

        for factor_index in order {
            let factor = normalized_factors
                .get_mut(factor_index)
                .and_then(Option::take)
                .ok_or_else(|| {
                    DecoderError::InternalError(
                        "validated column_order did not select each normalized factor once".into(),
                    )
                })?;
            match factor {
                NormalizedFactor::Forced(outcome) => {
                    let detector_toggle = indices_to_words(&outcome.detectors, detector_words);
                    let logical_toggle = indices_to_words(&outcome.observables, logical_words);
                    xor_assign(&mut forced_syndrome, &detector_toggle);
                    xor_assign(&mut forced_logical, &logical_toggle);
                }
                NormalizedFactor::Binary { outcomes, .. } | NormalizedFactor::Nary(outcomes) => {
                    raw_columns.push(
                        outcomes
                            .into_iter()
                            .map(|outcome| {
                                column_outcome(
                                    &outcome,
                                    detector_words,
                                    logical_words,
                                    config.int_metric_scale,
                                )
                            })
                            .collect(),
                    );
                }
            }
        }

        let mut touched_detectors = vec![0; detector_words];
        let mut last_touch = vec![None; model.num_detectors()];
        let supports: Vec<Vec<u64>> = raw_columns
            .iter()
            .enumerate()
            .map(|(column_index, outcomes)| {
                let mut support = vec![0; detector_words];
                for outcome in outcomes {
                    or_assign(&mut support, &outcome.detector_toggle);
                }
                or_assign(&mut touched_detectors, &support);
                for detector in set_bits(&support) {
                    last_touch[detector] = Some(column_index);
                }
                support
            })
            .collect();

        let mut open_detectors = forced_syndrome.clone();
        and_assign(&mut open_detectors, &touched_detectors);
        let mut columns = Vec::with_capacity(raw_columns.len());
        for (column_index, (outcomes, support)) in
            raw_columns.into_iter().zip(&supports).enumerate()
        {
            or_assign(&mut open_detectors, support);
            let mut close_mask = vec![0; detector_words];
            // The union support includes every detector whose last touch is here.
            for detector in set_bits(support) {
                if last_touch[detector] == Some(column_index) {
                    set_bit(&mut close_mask, detector);
                }
            }
            and_not_assign(&mut open_detectors, &close_mask);
            columns.push(FactorColumn {
                outcomes,
                has_closing_detectors: close_mask.iter().any(|&mask| mask != 0),
                close_mask,
                active_mask: open_detectors.clone(),
                suffix_compatibility: Vec::new(),
            });
        }

        let (suffix_epochs, suffix_tables) = build_suffix_epochs(
            columns
                .iter()
                .zip(&supports)
                .map(|(column, support)| (&column.active_mask[..], &support[..])),
            model.num_detectors(),
        )?;
        for (column, rows) in columns.iter_mut().zip(suffix_tables) {
            column.suffix_compatibility = rows;
        }
        let mut suffix_values = SuffixValues::new(
            suffix_epochs.len(),
            (config.metric_mode == MetricMode::MaxLogInt).then_some(config.int_metric_scale),
        );
        suffix_values.fill(
            &suffix_epochs,
            &mut vec![1.0; model.num_detectors()],
            |column, detector| {
                let word_index = detector / WORD_BITS;
                let bit_mask = 1 << (detector % WORD_BITS);
                let toggle_probability = columns[column]
                    .outcomes
                    .iter()
                    .filter(|outcome| outcome.detector_toggle[word_index] & bit_mask != 0)
                    .map(|outcome| outcome.probability)
                    .sum::<f64>()
                    .min(1.0);
                1.0 - 2.0 * toggle_probability
            },
        );
        debug_assert_factor_model_invariants(&columns, &touched_detectors);
        let mut model = TrellisModel {
            config,
            kernel: Kernel::Nary(columns),
            score_updates: Vec::new(),
            num_detectors: model.num_detectors(),
            detector_words,
            logical_words,
            touched_detectors,
            forced_syndrome,
            forced_logical,
            bp_graph: None,
            suffix_epochs,
            suffix_values,
            build_seconds: 0.0,
        };
        let scratch = TrellisScratch::new(&model);
        model.build_seconds = timer_seconds(build_started);
        Ok(Self {
            scratch,
            model: Arc::new(model),
        })
    }

    /// Wall-clock seconds spent constructing this model.
    #[must_use]
    pub fn build_seconds(&self) -> f64 {
        self.model.build_seconds
    }

    /// Addresses of this decoder's BP scoring state, if BP scoring is enabled.
    /// Exists so downstream crates can assert two decoders do not share state.
    #[doc(hidden)]
    #[must_use]
    pub fn bp_state_addrs(&self) -> Option<(usize, usize)> {
        self.scratch.bp_score.as_ref().map(|bp_score| {
            let graph = self
                .model
                .bp_graph
                .as_ref()
                .expect("BP scratch has a graph");
            let scratch: &BpScratch = &bp_score.scratch;
            (
                std::ptr::from_ref(graph).addr(),
                std::ptr::from_ref(scratch).addr(),
            )
        })
    }

    /// Parse a Stim-format detector error model and construct a decoder.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if parsing or decoder validation fails.
    pub fn from_dem_str(dem_str: &str, config: TrellisConfig) -> Result<Self, DecoderError> {
        let dem = SparseDem::from_dem_str(dem_str)?;
        Self::from_sparse_dem(&dem, config)
    }

    /// Decode a dense detector syndrome.
    ///
    /// Every nonzero byte is treated as a fired detector.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] for a dimension mismatch or when the syndrome
    /// is unexplainable with the retained frontier.
    pub fn decode(&mut self, syndrome: &[u8]) -> Result<TrellisResult, DecoderError> {
        self.decode_attempt(syndrome).into_result()
    }

    /// Decode while preserving no-path work telemetry for higher-level retry
    /// policies.
    #[must_use]
    pub fn decode_attempt(&mut self, syndrome: &[u8]) -> TrellisDecodeAttempt {
        match self.prepare(syndrome) {
            Ok(TrellisPrepared::Ready { .. }) => self.attempt(PruneParams {
                k: self.model.config.k,
                delta: self.model.config.delta,
            }),
            Ok(TrellisPrepared::Residual { .. }) => TrellisDecodeAttempt::NoPath {
                error: unexplainable_error(),
                transitions: 0,
                dropped_states: 0,
                bp_seconds: 0.0,
            },
            Err(error) => TrellisDecodeAttempt::Error(error),
        }
    }

    /// Check the syndrome and refresh BP once; the DP runs later in `attempt`.
    ///
    /// # Errors
    /// Returns a dimension error or a BP engine error. Any unsuccessful prepare
    /// invalidates the previous shot, including a residual outcome.
    pub fn prepare(&mut self, syndrome: &[u8]) -> Result<TrellisPrepared, DecoderError> {
        self.scratch.prepared = None;
        check_syndrome_length(self.model.num_detectors, syndrome.len())?;
        let observed = syndrome_to_words(syndrome, self.model.detector_words);
        for (word, ((&seen, &forced), &touched)) in observed
            .iter()
            .zip(&self.model.forced_syndrome)
            .zip(&self.model.touched_detectors)
            .enumerate()
        {
            let residual = (seen ^ forced) & !touched;
            if residual != 0 {
                return Ok(TrellisPrepared::Residual {
                    detector: word * WORD_BITS + residual.trailing_zeros() as usize,
                });
            }
        }
        let seconds = self
            .model
            .refresh_bp_suffix_values(&mut self.scratch, &observed)?;
        let bp_ran = seconds.is_some();
        let bp_seconds = seconds.unwrap_or(0.0);
        self.scratch.observed = observed;
        self.scratch.prepared = Some((bp_ran, bp_seconds));
        Ok(TrellisPrepared::Ready { bp_ran, bp_seconds })
    }

    /// Run the DP on the prepared shot with independently chosen pruning parameters.
    /// Invalid parameters return `Error(InvalidConfiguration)` before checking readiness.
    ///
    /// # Panics
    /// Panics unless the latest prepare completed `Ready`.
    #[must_use]
    pub fn attempt(&mut self, params: PruneParams) -> TrellisDecodeAttempt {
        if let Err(error) = self.validate_attempt_params(params) {
            return TrellisDecodeAttempt::Error(error);
        }
        let (bp_ran, _) = self
            .scratch
            .prepared
            .expect("attempt requires a Ready prepare");
        let mut attempt = self.model.decode_attempt(&mut self.scratch, params);
        if let TrellisDecodeAttempt::Success(result) = &mut attempt {
            result.bp_runs = u32::from(bp_ran);
        }
        attempt
    }

    fn validate_attempt_params(&self, params: PruneParams) -> Result<(), DecoderError> {
        params.validate(self.model.config.metric_mode)?;
        if self.model.config.bp_score_iterations > 0
            && self.model.bp_graph.is_none()
            && !(params.k == usize::MAX && params.delta.is_infinite())
        {
            return Err(DecoderError::InvalidConfiguration(
                "non-exact pruning parameters require a BP graph when bp_score_iterations > 0"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Configured pruning parameters used by `decode_attempt`.
    #[must_use]
    pub fn prune_params(&self) -> PruneParams {
        PruneParams {
            k: self.model.config.k,
            delta: self.model.config.delta,
        }
    }

    /// Initial observable contribution of probability-one mechanisms.
    #[must_use]
    pub fn forced_observables(&self) -> ObsMask {
        ObsMask::from_words(&self.model.forced_logical)
    }

    /// Lifetime count of BP refreshes run by this decoder's scratch.
    #[must_use]
    pub fn bp_refreshes(&self) -> u64 {
        self.scratch.bp_refreshes
    }

    /// Share the immutable model with a decoder owning fresh scratch.
    #[must_use]
    pub fn fresh_worker(&self) -> Self {
        Self {
            model: Arc::clone(&self.model),
            scratch: TrellisScratch::new(&self.model),
        }
    }

    /// Consume this decoder into an exact resumable batch wrapper.
    ///
    /// BP is prepared once by `begin`, exactly as in a normal batch attempt.
    ///
    /// # Errors
    /// Returns `InvalidConfiguration` for a non-binary or non-float kernel,
    /// together with this unchanged decoder so the caller can keep using it.
    pub fn into_resumable(self) -> Result<TrellisResumableDecoder, (DecoderError, Box<Self>)> {
        let metric_mode = self.model.config.metric_mode;
        let binary = matches!(self.model.kernel, Kernel::Binary(_));
        if metric_mode != MetricMode::LogSumExpFloat || !binary {
            let kernel = if binary { "binary" } else { "N-ary" };
            return Err((
                DecoderError::InvalidConfiguration(format!(
                    "resumable batch attempts require a binary LogSumExpFloat kernel, got a \
                     {kernel} {metric_mode:?} kernel; build from a sparse DEM with \
                     MetricMode::LogSumExpFloat"
                )),
                Box::new(self),
            ));
        }
        Ok(TrellisResumableDecoder {
            decoder: self,
            attempt: None,
        })
    }

    /// Decode dense shots in input order using independent worker scratch.
    ///
    /// Workers are capped at one per shot, with one worker for an empty batch.
    ///
    /// # Errors
    /// Returns `InvalidConfiguration` for zero workers and `InternalError` for a pool creation failure.
    pub fn decode_batch(
        &self,
        shots: &[Vec<u8>],
        workers: usize,
    ) -> Result<Vec<TrellisDecodeAttempt>, DecoderError> {
        batch::decode_batch(shots, workers, || self.fresh_worker(), Self::decode_attempt)
    }
}

impl TrellisResumableDecoder {
    /// Prepare a full-syndrome batch attempt with the configured diagnostics.
    ///
    /// Preparation failures are retained as structured terminal attempts and
    /// reported by `finish`; they are never inferred from an error string.
    /// No DP columns or terminal class aggregation are performed here.
    ///
    /// # Errors
    /// Returns `InvalidConfiguration` if another attempt is still pending.
    pub fn begin(&mut self, syndrome: &[u8]) -> Result<TrellisBoundedProgress, DecoderError> {
        if self.attempt.is_some() {
            return Err(DecoderError::InvalidConfiguration(
                "finish or cancel the pending resumable attempt before beginning another".into(),
            ));
        }
        let Kernel::Binary(columns) = &self.decoder.model.kernel else {
            unreachable!("resumable constructor validates the binary kernel");
        };
        let total_columns = columns.len();
        let mut state = BoundedBinaryAttempt {
            next_column: 0,
            total_columns,
            bp_ran: false,
            bp_seconds: 0.0,
            terminal: None,
        };
        state.terminal = match self.decoder.prepare(syndrome) {
            Ok(TrellisPrepared::Ready { bp_ran, bp_seconds }) => {
                state.bp_ran = bp_ran;
                state.bp_seconds = bp_seconds;
                match self
                    .decoder
                    .validate_attempt_params(self.decoder.prune_params())
                {
                    Ok(()) => {
                        self.decoder
                            .scratch
                            .float_progress
                            .reset(&self.decoder.model, self.decoder.prune_params());
                        None
                    }
                    Err(error) => Some(TrellisDecodeAttempt::Error(error)),
                }
            }
            Ok(TrellisPrepared::Residual { .. }) => Some(TrellisDecodeAttempt::NoPath {
                error: unexplainable_error(),
                transitions: 0,
                dropped_states: 0,
                bp_seconds: 0.0,
            }),
            Err(error) => Some(TrellisDecodeAttempt::Error(error)),
        };
        let progress = state.progress();
        self.attempt = Some(state);
        Ok(progress)
    }

    /// Process at most `max_columns` consecutive columns of the pending attempt.
    ///
    /// The same full-syndrome range walk, suffix values, expansion, pruning and
    /// telemetry accumulation are used by the unbounded batch decoder. A ready
    /// attempt is unchanged by another positive-budget step. Engine failures
    /// make the attempt ready and remain structured until `finish` consumes it.
    ///
    /// # Errors
    /// Returns `InvalidConfiguration` for zero budget or a missing begin.
    pub fn step(&mut self, max_columns: usize) -> Result<TrellisBoundedProgress, DecoderError> {
        if max_columns == 0 {
            return Err(DecoderError::InvalidConfiguration(
                "resumable attempts require a positive column budget".into(),
            ));
        }
        let state = self.attempt.as_mut().ok_or_else(|| {
            DecoderError::InvalidConfiguration("begin a resumable attempt before stepping".into())
        })?;
        if state.progress().ready_to_finish {
            return Ok(state.progress());
        }
        let end = state
            .next_column
            .saturating_add(max_columns)
            .min(state.total_columns);
        let model = &self.decoder.model;
        let scratch = &mut self.decoder.scratch;
        let suffix_values = scratch
            .bp_score
            .as_ref()
            .map_or(&model.suffix_values, |bp| &bp.suffix_values);
        let failure = model.process_binary_range_with_mode(
            &mut scratch.float_progress,
            &scratch.observed,
            suffix_values,
            state.next_column..end,
            PruneParams {
                k: model.config.k,
                delta: model.config.delta,
            },
            BinaryRangeOptions {
                mode: model.decode_mode(),
                known_count: None,
            },
        );
        if let Err(failure) = failure {
            state.terminal = Some(match failure {
                BinaryFailure::NoPath => TrellisDecodeAttempt::NoPath {
                    error: failure.error(),
                    transitions: scratch.float_progress.transitions,
                    dropped_states: scratch.float_progress.dropped_states,
                    bp_seconds: state.bp_seconds,
                },
                BinaryFailure::UnusableScores => TrellisDecodeAttempt::Error(failure.error()),
            });
        } else {
            state.next_column = end;
        }
        Ok(state.progress())
    }

    /// Inspect the pending attempt without processing columns or aggregating classes.
    #[must_use]
    pub fn progress(&self) -> Option<TrellisBoundedProgress> {
        self.attempt.as_ref().map(BoundedBinaryAttempt::progress)
    }

    /// Consume a ready attempt, using the unchanged terminal constructor.
    ///
    /// This performs no column work. Terminal sorting and class/evidence
    /// aggregation have their own invocation cost, outside the column budget.
    /// Preparation and DP failures return their original structured variant.
    ///
    /// # Errors
    /// Returns `InvalidConfiguration` for a missing or undrained attempt.
    /// A failed protocol check leaves the pending attempt unchanged.
    ///
    /// # Panics
    /// Panics if the checked private attempt disappears before consumption,
    /// indicating an internal state invariant violation.
    pub fn finish(&mut self) -> Result<TrellisDecodeAttempt, DecoderError> {
        if !self
            .attempt
            .as_ref()
            .is_some_and(|state| state.progress().ready_to_finish)
        {
            return Err(DecoderError::InvalidConfiguration(
                "drain a pending resumable attempt before finishing".into(),
            ));
        }
        let state = self.attempt.take().expect("checked pending attempt");
        if let Some(terminal) = state.terminal {
            return Ok(terminal);
        }
        let mut result = self.decoder.model.finish_binary(
            &self.decoder.scratch.float_progress,
            state.total_columns,
            state.bp_seconds,
        );
        result.bp_runs = u32::from(state.bp_ran);
        Ok(TrellisDecodeAttempt::Success(result))
    }

    /// Cancel a pending attempt. The next begin prepares and resets a fresh shot.
    pub fn cancel(&mut self) {
        self.attempt = None;
        self.decoder.scratch.prepared = None;
    }

    /// Lifetime BP refresh count, including cancelled attempts.
    #[must_use]
    pub fn bp_refreshes(&self) -> u64 {
        self.decoder.bp_refreshes()
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DecodeMode {
    Full,
    PredictionOnly,
}

#[derive(Clone, Copy)]
struct BinaryRangeOptions {
    mode: DecodeMode,
    /// Detectors at or above this index are unknown and excluded from scoring.
    known_count: Option<usize>,
}

impl TrellisModel {
    fn carries_score(&self, params: PruneParams) -> bool {
        self.config.incremental_score
            && self.config.score_alpha != 0.0
            && !(params.k == usize::MAX && params.delta.is_infinite())
    }

    fn decode_mode(&self) -> DecodeMode {
        if self.config.dropped_mass {
            DecodeMode::Full
        } else {
            DecodeMode::PredictionOnly
        }
    }

    fn decode_attempt(
        &self,
        scratch: &mut TrellisScratch,
        params: PruneParams,
    ) -> TrellisDecodeAttempt {
        let mode = self.decode_mode();
        match (self.config.metric_mode, &self.kernel) {
            (MetricMode::LogSumExpFloat, Kernel::Binary(_)) => {
                self.decode_attempt_binary(scratch, params, mode)
            }
            (MetricMode::LogSumExpFloat, Kernel::Nary(_)) => {
                self.decode_attempt_nary(scratch, params, mode)
            }
            (MetricMode::MaxLogInt, Kernel::Binary(_)) => {
                self.decode_attempt_binary_maxlog(scratch, params)
            }
            (MetricMode::MaxLogInt, Kernel::Nary(_)) => {
                self.decode_attempt_nary_maxlog(scratch, params)
            }
        }
    }

    fn decode_attempt_binary(
        &self,
        scratch: &mut TrellisScratch,
        params: PruneParams,
        mode: DecodeMode,
    ) -> TrellisDecodeAttempt {
        let observed = &scratch.observed;
        let bp_seconds = scratch.prepared.expect("prepared shot").1;
        let progress = &mut scratch.float_progress;
        progress.reset(self, params);
        let Kernel::Binary(columns) = &self.kernel else {
            unreachable!("binary decode called with N-ary kernel");
        };
        let suffix_values = scratch
            .bp_score
            .as_ref()
            .map_or(&self.suffix_values, |bp| &bp.suffix_values);
        if let Err(failure) = self.process_binary_range_with_mode(
            progress,
            observed,
            suffix_values,
            0..columns.len(),
            params,
            BinaryRangeOptions {
                mode,
                known_count: None,
            },
        ) {
            return match failure {
                BinaryFailure::NoPath => TrellisDecodeAttempt::NoPath {
                    error: failure.error(),
                    transitions: progress.transitions,
                    dropped_states: progress.dropped_states,
                    bp_seconds,
                },
                BinaryFailure::UnusableScores => TrellisDecodeAttempt::Error(failure.error()),
            };
        }
        TrellisDecodeAttempt::Success(self.finish_binary(progress, columns.len(), bp_seconds))
    }

    /// The binary float column walk shared by batch and streaming.
    fn process_binary_range_with_mode(
        &self,
        progress: &mut BinaryProgress,
        observed: &[u64],
        suffix_values: &SuffixValues,
        range: std::ops::Range<usize>,
        params: PruneParams,
        options: BinaryRangeOptions,
    ) -> Result<(), BinaryFailure> {
        self.dispatch_binary_range_with_prefixes(
            progress,
            (observed, suffix_values),
            range,
            params,
            options,
            None,
        )
    }

    fn dispatch_binary_range_with_prefixes(
        &self,
        progress: &mut BinaryProgress,
        scoring: (&[u64], &SuffixValues),
        range: std::ops::Range<usize>,
        params: PruneParams,
        options: BinaryRangeOptions,
        prefix_ends: Option<&[usize]>,
    ) -> Result<(), BinaryFailure> {
        let (observed, suffix_values) = scoring;
        let carry = self.carries_score(params);
        // Only FixedLag supplies masked rows; its public setter rejects this mode.
        assert!(
            !self.config.incremental_score
                || (options.known_count.is_none() && prefix_ends.is_none()),
            "incremental_score requires unmasked rows; use DependencyDriven streaming"
        );
        assert_eq!(
            !progress.frontier.parent.suffix_sums.is_empty(),
            carry,
            "carried scoring cannot change within a frontier"
        );
        if carry {
            self.process_binary_range_with_prefixes::<true>(
                progress,
                observed,
                suffix_values,
                range,
                params,
                options,
                prefix_ends,
            )
        } else {
            self.process_binary_range_with_prefixes::<false>(
                progress,
                observed,
                suffix_values,
                range,
                params,
                options,
                prefix_ends,
            )
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Keep the shared column walk and optional scoring plan explicit"
    )]
    #[inline(never)]
    fn process_binary_range_with_prefixes<const CARRY: bool>(
        &self,
        progress: &mut BinaryProgress,
        observed: &[u64],
        suffix_values: &SuffixValues,
        range: std::ops::Range<usize>,
        params: PruneParams,
        options: BinaryRangeOptions,
        prefix_ends: Option<&[usize]>,
    ) -> Result<(), BinaryFailure> {
        let BinaryRangeOptions { mode, known_count } = options;
        let BinaryProgress {
            frontier,
            transitions,
            dropped_states,
            dropped_log_mass,
            k_capped,
            delta_pruned,
            peak_retained_states,
            conditioned: _,
        } = progress;
        let Kernel::Binary(columns) = &self.kernel else {
            unreachable!("binary decode called with N-ary kernel");
        };
        if let Some(ends) = prefix_ends {
            assert_eq!(ends.len(), range.len());
        }
        let updates = &self.score_updates;
        let start = range.start;
        for (offset, column) in columns[range].iter().enumerate() {
            let updates = if CARRY {
                Some(&updates[start + offset])
            } else {
                None
            };
            frontier.expand_binary::<CARRY>(column, observed, suffix_values, updates, transitions);
            if frontier.parent.masses.is_empty() {
                return Err(BinaryFailure::NoPath);
            }
            let suffix_compatibility = SuffixCompatibility {
                incremental: CARRY,
                // Rows are sorted by detector index. Taking a prefix masks
                // unknown outcomes without copying or losing vectorized scoring.
                rows: &column.suffix_compatibility[..prefix_ends.map_or_else(
                    || {
                        known_count.map_or(column.suffix_compatibility.len(), |count| {
                            column.suffix_compatibility.partition_point(|row| {
                                row.word as usize * WORD_BITS + usize::from(row.bit) < count
                            })
                        })
                    },
                    |ends| ends[offset],
                )],
                values: suffix_values,
            };
            #[cfg(any(test, feature = "runtime-checks"))]
            {
                let original_end = known_count.map_or(column.suffix_compatibility.len(), |count| {
                    column.suffix_compatibility.partition_point(|row| {
                        row.word as usize * WORD_BITS + usize::from(row.bit) < count
                    })
                });
                assert_eq!(
                    suffix_compatibility.rows.len(),
                    original_end,
                    "exact cached scoring row prefix and order"
                );
            }
            let pruned = prune(
                frontier,
                params.k,
                params.delta,
                self.config.score_alpha,
                suffix_compatibility,
                observed,
                mode,
            );
            *dropped_states += pruned.dropped_states;
            if mode == DecodeMode::Full {
                *dropped_log_mass = logaddexp(*dropped_log_mass, pruned.dropped_log_mass);
            }
            *k_capped |= pruned.k_capped;
            *delta_pruned |= pruned.delta_pruned;
            if frontier.parent.masses.is_empty() {
                // Pruning always retains the best-scoring candidate of a
                // nonempty set, so an empty frontier here means the scores
                // themselves were unusable (non-finite) -- an engine fault,
                // not an unexplainable syndrome. Genuine no-path exits happen
                // above, before pruning, when no branch is compatible.
                return Err(BinaryFailure::UnusableScores);
            }
            *peak_retained_states = (*peak_retained_states).max(frontier.parent.masses.len());
        }

        Ok(())
    }

    fn finish_binary(
        &self,
        progress: &BinaryProgress,
        processed_columns: usize,
        bp_seconds: f64,
    ) -> TrellisResult {
        let BinaryProgress {
            ref frontier,
            transitions,
            dropped_states,
            dropped_log_mass,
            k_capped,
            delta_pruned,
            conditioned,
            peak_retained_states,
        } = *progress;

        let mut terminal: Vec<Candidate> = frontier
            .parent
            .masses
            .iter()
            .enumerate()
            .map(|(index, &log_mass)| {
                let words = frontier.parent.key(index, frontier.stride);
                Candidate {
                    key: StateKey {
                        active_syndrome: words[..frontier.detector_words].to_vec(),
                        logical: words[frontier.detector_words..].to_vec(),
                    },
                    log_mass,
                }
            })
            .collect();
        sort_candidates(&mut terminal);
        let winner = &terminal[0];
        let log_evidence = terminal.iter().fold(f64::NEG_INFINITY, |total, candidate| {
            logaddexp(total, candidate.log_mass)
        });
        let logical_masses = terminal
            .iter()
            .map(|candidate| TrellisLogicalMass {
                logical: ObsMask::from_words(&candidate.key.logical),
                log_mass: candidate.log_mass,
            })
            .collect();
        let status = if conditioned {
            TrellisStatus::Conditioned {
                k_capped,
                delta_pruned,
            }
        } else if dropped_states == 0 {
            TrellisStatus::Exact
        } else {
            TrellisStatus::Pruned {
                k_capped,
                delta_pruned,
            }
        };

        TrellisResult {
            predicted: ObsMask::from_words(&winner.key.logical),
            log_evidence,
            runner_up_gap: terminal
                .get(1)
                .map(|runner_up| winner.log_mass - runner_up.log_mass),
            peak_retained_states,
            processed_columns,
            transitions,
            dropped_states,
            dropped_log_mass: self.config.dropped_mass.then_some(dropped_log_mass),
            bp_seconds,
            bp_runs: 0,
            escalation_rungs_used: 0,
            status,
            logical_masses,
        }
    }

    fn finish_binary_prediction(progress: &BinaryProgress) -> ObsMask {
        let frontier = &progress.frontier;
        let winner = (0..frontier.parent.masses.len())
            .min_by(|&left, &right| {
                frontier.parent.masses[right]
                    .total_cmp(&frontier.parent.masses[left])
                    .then_with(|| {
                        compare_state_words(
                            frontier.parent.key(left, frontier.stride),
                            frontier.parent.key(right, frontier.stride),
                            frontier.detector_words,
                        )
                    })
            })
            .expect("a successful binary decode retains a terminal state");
        let key = frontier.parent.key(winner, frontier.stride);
        ObsMask::from_words(&key[frontier.detector_words..])
    }

    fn decode_attempt_nary(
        &self,
        scratch: &mut TrellisScratch,
        params: PruneParams,
        mode: DecodeMode,
    ) -> TrellisDecodeAttempt {
        let observed = &scratch.observed;
        let frontier = &mut scratch.float_progress.frontier;
        frontier.reset(
            &self.forced_syndrome,
            &self.forced_logical,
            &self.touched_detectors,
            0.0,
        );
        let mut peak_retained_states = frontier.parent.masses.len();
        let mut transitions = 0;
        let mut dropped_states = 0;
        let dropped_log_mass = &mut scratch.float_progress.dropped_log_mass;
        *dropped_log_mass = f64::NEG_INFINITY;
        let mut k_capped = false;
        let mut delta_pruned = false;

        let Kernel::Nary(columns) = &self.kernel else {
            unreachable!("N-ary decode called with binary kernel");
        };
        for column in columns {
            debug_assert!((1..frontier.parent.masses.len()).all(|index| {
                compare_state_words(
                    frontier.parent.key(index - 1, frontier.stride),
                    frontier.parent.key(index, frontier.stride),
                    frontier.detector_words,
                ) == Ordering::Less
            }));
            frontier.branches.clear(frontier.stride);
            let branch_context = BranchContext {
                detector_words: frontier.detector_words,
                has_closing_detectors: column.has_closing_detectors,
                close_mask: &column.close_mask,
                active_mask: &column.active_mask,
                observed,
            };
            for (index, &log_mass) in frontier.parent.masses.iter().enumerate() {
                let state = frontier.parent.key(index, frontier.stride);
                for outcome in &column.outcomes {
                    branch_context.emit(
                        &mut frontier.branches,
                        state,
                        Some((&outcome.detector_toggle, &outcome.logical_toggle)),
                        log_mass + outcome.log_prior,
                        &mut transitions,
                    );
                }
            }
            #[cfg(any(test, feature = "runtime-checks"))]
            let mut merge_reference = frontier.clone();
            frontier.merge(logaddexp);
            #[cfg(any(test, feature = "runtime-checks"))]
            {
                merge_reference.merge_reference(logaddexp);
                assert_eq!(
                    frontier.parent.words, merge_reference.parent.words,
                    "merged state keys"
                );
                assert!(
                    frontier
                        .parent
                        .masses
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(merge_reference.parent.masses.iter().map(|x| x.to_bits())),
                    "merged mass bits and fold order"
                );
            }
            if frontier.parent.masses.is_empty() {
                return TrellisDecodeAttempt::NoPath {
                    error: unexplainable_error(),
                    transitions,
                    dropped_states,
                    bp_seconds: 0.0,
                };
            }
            let pruned = prune(
                frontier,
                params.k,
                params.delta,
                self.config.score_alpha,
                SuffixCompatibility {
                    incremental: false,
                    rows: &column.suffix_compatibility,
                    values: &self.suffix_values,
                },
                observed,
                mode,
            );
            dropped_states += pruned.dropped_states;
            if mode == DecodeMode::Full {
                *dropped_log_mass = logaddexp(*dropped_log_mass, pruned.dropped_log_mass);
            }
            k_capped |= pruned.k_capped;
            delta_pruned |= pruned.delta_pruned;
            if frontier.parent.masses.is_empty() {
                return TrellisDecodeAttempt::Error(DecoderError::InternalError(
                    "pruning emptied a nonempty frontier; candidate scores were not finite".into(),
                ));
            }
            peak_retained_states = peak_retained_states.max(frontier.parent.masses.len());
        }

        let mut terminal: Vec<Candidate> = frontier
            .parent
            .masses
            .iter()
            .enumerate()
            .map(|(index, &log_mass)| {
                let words = frontier.parent.key(index, frontier.stride);
                Candidate {
                    key: StateKey {
                        active_syndrome: words[..frontier.detector_words].to_vec(),
                        logical: words[frontier.detector_words..].to_vec(),
                    },
                    log_mass,
                }
            })
            .collect();
        sort_candidates(&mut terminal);
        let winner = &terminal[0];
        let log_evidence = terminal.iter().fold(f64::NEG_INFINITY, |total, candidate| {
            logaddexp(total, candidate.log_mass)
        });
        let logical_masses = terminal
            .iter()
            .map(|candidate| TrellisLogicalMass {
                logical: ObsMask::from_words(&candidate.key.logical),
                log_mass: candidate.log_mass,
            })
            .collect();
        let status = if dropped_states == 0 {
            TrellisStatus::Exact
        } else {
            TrellisStatus::Pruned {
                k_capped,
                delta_pruned,
            }
        };

        TrellisDecodeAttempt::Success(TrellisResult {
            predicted: ObsMask::from_words(&winner.key.logical),
            log_evidence,
            runner_up_gap: terminal
                .get(1)
                .map(|runner_up| winner.log_mass - runner_up.log_mass),
            peak_retained_states,
            processed_columns: columns.len(),
            transitions,
            dropped_states,
            dropped_log_mass: self.config.dropped_mass.then_some(*dropped_log_mass),
            bp_seconds: 0.0,
            bp_runs: 0,
            escalation_rungs_used: 0,
            status,
            logical_masses,
        })
    }

    fn decode_attempt_binary_maxlog(
        &self,
        scratch: &mut TrellisScratch,
        params: PruneParams,
    ) -> TrellisDecodeAttempt {
        let observed = &scratch.observed;
        let bp_seconds = scratch.prepared.expect("prepared shot").1;
        let frontier = &mut scratch.int_frontier;
        frontier.reset(
            &self.forced_syndrome,
            &self.forced_logical,
            &self.touched_detectors,
            0_i64,
        );
        let mut peak_retained_states = frontier.parent.masses.len();
        let mut transitions = 0;
        let mut dropped_states = 0;
        let mut dropped_log_mass = INT_METRIC_NEG_INF;
        let mut k_capped = false;
        let mut delta_pruned = false;
        let scale = self.config.int_metric_scale;
        let delta_int = quantize_metric(params.delta, scale);
        debug_assert!(
            delta_int >= 0,
            "validate_config rejects negative and non-finite delta under maxlog_int"
        );
        let alpha_int = quantize_metric(self.config.score_alpha, scale);

        let suffix_values = scratch
            .bp_score
            .as_ref()
            .map_or(&self.suffix_values, |bp| &bp.suffix_values);
        let Kernel::Binary(columns) = &self.kernel else {
            unreachable!("binary max-log decode called with N-ary kernel");
        };
        for column in columns {
            debug_assert!((1..frontier.parent.masses.len()).all(|index| {
                compare_state_words(
                    frontier.parent.key(index - 1, frontier.stride),
                    frontier.parent.key(index, frontier.stride),
                    frontier.detector_words,
                ) == Ordering::Less
            }));
            frontier.branches.clear(frontier.stride);
            let branch_context = BranchContext {
                detector_words: frontier.detector_words,
                has_closing_detectors: column.has_closing_detectors,
                close_mask: &column.close_mask,
                active_mask: &column.active_mask,
                observed,
            };
            for (index, &log_mass) in frontier.parent.masses.iter().enumerate() {
                let state = frontier.parent.key(index, frontier.stride);
                let branch_base = int_metric_add(log_mass, column.log_one_minus_probability_int);
                branch_context.emit(
                    &mut frontier.branches,
                    state,
                    None,
                    branch_base,
                    &mut transitions,
                );
                branch_context.emit(
                    &mut frontier.branches,
                    state,
                    Some((&column.detector_toggle, &column.logical_toggle)),
                    int_metric_add(branch_base, column.log_odds_int),
                    &mut transitions,
                );
            }
            frontier.merge(i64::max);
            if frontier.parent.masses.is_empty() {
                return TrellisDecodeAttempt::NoPath {
                    error: unexplainable_error(),
                    transitions,
                    dropped_states,
                    bp_seconds,
                };
            }
            let suffix_compatibility = SuffixCompatibility {
                incremental: false,
                rows: &column.suffix_compatibility,
                values: suffix_values,
            };
            let pruned = prune_maxlog(
                frontier,
                params.k,
                delta_int,
                alpha_int,
                scale,
                suffix_compatibility,
                observed,
            );
            dropped_states += pruned.dropped_states;
            dropped_log_mass = dropped_log_mass.max(pruned.dropped_log_mass);
            k_capped |= pruned.k_capped;
            delta_pruned |= pruned.delta_pruned;
            peak_retained_states = peak_retained_states.max(frontier.parent.masses.len());
        }

        finish_maxlog_decode(
            self.config.dropped_mass,
            frontier,
            scale,
            MaxLogDecodeStats {
                peak_retained_states,
                processed_columns: columns.len(),
                transitions,
                dropped_states,
                dropped_log_mass,
                bp_seconds,
                k_capped,
                delta_pruned,
            },
        )
    }

    fn decode_attempt_nary_maxlog(
        &self,
        scratch: &mut TrellisScratch,
        params: PruneParams,
    ) -> TrellisDecodeAttempt {
        let observed = &scratch.observed;
        let frontier = &mut scratch.int_frontier;
        frontier.reset(
            &self.forced_syndrome,
            &self.forced_logical,
            &self.touched_detectors,
            0_i64,
        );
        let mut peak_retained_states = frontier.parent.masses.len();
        let mut transitions = 0;
        let mut dropped_states = 0;
        let mut dropped_log_mass = INT_METRIC_NEG_INF;
        let mut k_capped = false;
        let mut delta_pruned = false;
        let scale = self.config.int_metric_scale;
        let delta_int = quantize_metric(params.delta, scale);
        debug_assert!(
            delta_int >= 0,
            "validate_config rejects negative and non-finite delta under maxlog_int"
        );
        let alpha_int = quantize_metric(self.config.score_alpha, scale);

        let Kernel::Nary(columns) = &self.kernel else {
            unreachable!("N-ary max-log decode called with binary kernel");
        };
        for column in columns {
            debug_assert!((1..frontier.parent.masses.len()).all(|index| {
                compare_state_words(
                    frontier.parent.key(index - 1, frontier.stride),
                    frontier.parent.key(index, frontier.stride),
                    frontier.detector_words,
                ) == Ordering::Less
            }));
            frontier.branches.clear(frontier.stride);
            let branch_context = BranchContext {
                detector_words: frontier.detector_words,
                has_closing_detectors: column.has_closing_detectors,
                close_mask: &column.close_mask,
                active_mask: &column.active_mask,
                observed,
            };
            for (index, &log_mass) in frontier.parent.masses.iter().enumerate() {
                let state = frontier.parent.key(index, frontier.stride);
                for outcome in &column.outcomes {
                    branch_context.emit(
                        &mut frontier.branches,
                        state,
                        Some((&outcome.detector_toggle, &outcome.logical_toggle)),
                        int_metric_add(log_mass, outcome.log_prior_int),
                        &mut transitions,
                    );
                }
            }
            frontier.merge(i64::max);
            if frontier.parent.masses.is_empty() {
                return TrellisDecodeAttempt::NoPath {
                    error: unexplainable_error(),
                    transitions,
                    dropped_states,
                    bp_seconds: 0.0,
                };
            }
            let pruned = prune_maxlog(
                frontier,
                params.k,
                delta_int,
                alpha_int,
                scale,
                SuffixCompatibility {
                    incremental: false,
                    rows: &column.suffix_compatibility,
                    values: &self.suffix_values,
                },
                observed,
            );
            dropped_states += pruned.dropped_states;
            dropped_log_mass = dropped_log_mass.max(pruned.dropped_log_mass);
            k_capped |= pruned.k_capped;
            delta_pruned |= pruned.delta_pruned;
            peak_retained_states = peak_retained_states.max(frontier.parent.masses.len());
        }

        finish_maxlog_decode(
            self.config.dropped_mass,
            frontier,
            scale,
            MaxLogDecodeStats {
                peak_retained_states,
                processed_columns: columns.len(),
                transitions,
                dropped_states,
                dropped_log_mass,
                bp_seconds: 0.0,
                k_capped,
                delta_pruned,
            },
        )
    }

    fn refresh_bp_suffix_values(
        &self,
        scratch: &mut TrellisScratch,
        observed: &[u64],
    ) -> Result<Option<f64>, DecoderError> {
        let Kernel::Binary(columns) = &self.kernel else {
            return Ok(None);
        };
        let Some(bp_score) = &mut scratch.bp_score else {
            return Ok(None);
        };

        let started = timer_start();
        for (detector, residual) in bp_score.residual_syndrome.iter_mut().enumerate() {
            let word_index = detector / WORD_BITS;
            let bit_mask = 1 << (detector % WORD_BITS);
            *residual =
                u8::from((observed[word_index] ^ self.forced_syndrome[word_index]) & bit_mask != 0);
        }
        scratch.bp_refreshes += 1;
        min_sum_bp_into(
            self.bp_graph.as_ref().expect("BP scratch has a graph"),
            &bp_score.residual_syndrome,
            self.config.bp_score_iterations,
            BP_MIN_SUM_SCALE,
            true,
            &mut bp_score.scratch,
            &mut bp_score.posterior,
        )?;
        assert_eq!(
            bp_score.posterior.len(),
            columns.len(),
            "BP beliefs must correspond one-for-one with DP columns"
        );

        // These clamped probabilities are a heuristic for score arithmetic
        // only. The BP output never replaces the DEM probabilities used by
        // branch mass arithmetic.
        for (moment, &llr) in bp_score.column_moments.iter_mut().zip(&bp_score.posterior) {
            *moment = 1.0 - 2.0 * bp_score_probability(llr);
        }
        bp_score.suffix_values.fill(
            &self.suffix_epochs,
            &mut bp_score.row_moments,
            |column, _| bp_score.column_moments[column],
        );
        Ok(Some(timer_seconds(started)))
    }
}

impl ObservableDecoder for TrellisDecoder {
    fn decode_obs(&mut self, syndrome: &[u8]) -> Result<ObsMask, DecoderError> {
        Ok(self.decode_attempt(syndrome).into_result()?.predicted)
    }

    fn decode_to_observables(&mut self, syndrome: &[u8]) -> Result<u64, DecoderError> {
        if self.model.logical_words > 1 {
            return Err(DecoderError::InvalidConfiguration(
                "decoder has more than 64 observables; use decode_obs() for the wide mask".into(),
            ));
        }
        let decoded = self.decode_obs(syndrome)?;
        Ok(decoded.words().first().copied().unwrap_or(0))
    }
}

type DeadlineKey = (usize, usize, usize, usize, usize);

fn deadline_order_for_sequence(
    supports: &[Vec<u32>],
    num_detectors: usize,
    item_noun: &str,
    sequence: &[usize],
) -> Result<Vec<usize>, DecoderError> {
    let sentinel = supports.len() + 1;
    let mut first_touch = vec![sentinel; num_detectors];
    let mut last_touch = vec![sentinel; num_detectors];

    for (position, &mechanism_index) in sequence.iter().enumerate() {
        let detectors = &supports[mechanism_index];
        validate_indices(
            detectors,
            num_detectors,
            "detector",
            item_noun,
            mechanism_index,
        )?;
        for &detector in detectors {
            let detector = detector as usize;
            first_touch[detector] = first_touch[detector].min(position);
            last_touch[detector] = position;
        }
    }

    let mut positions: Vec<usize> = (0..sequence.len()).collect();
    positions.sort_by_key(|&position| -> DeadlineKey {
        let mechanism_index = sequence[position];
        let detectors = &supports[mechanism_index];
        if detectors.is_empty() {
            return (sentinel, sentinel, sentinel, mechanism_index, position);
        }

        let (earliest_last, latest_last, earliest_first) = detectors.iter().fold(
            (sentinel, 0, sentinel),
            |(min_last, max_last, min_first), &detector| {
                let detector = detector as usize;
                (
                    min_last.min(last_touch[detector]),
                    max_last.max(last_touch[detector]),
                    min_first.min(first_touch[detector]),
                )
            },
        );
        (
            earliest_last,
            latest_last,
            earliest_first,
            mechanism_index,
            position,
        )
    });
    let ordered_sequence: Vec<usize> = positions
        .into_iter()
        .map(|position| sequence[position])
        .collect();
    #[cfg(debug_assertions)]
    {
        let mut sorted_input = sequence.to_vec();
        sorted_input.sort_unstable();
        let mut sorted_output = ordered_sequence.clone();
        sorted_output.sort_unstable();
        debug_assert_eq!(
            sorted_output, sorted_input,
            "generated order must permute input"
        );
    }
    Ok(ordered_sequence)
}

fn factor_supports(model: &FactorModel) -> Vec<Vec<u32>> {
    model
        .factors()
        .iter()
        .map(|factor| {
            factor
                .outcomes
                .iter()
                .flat_map(|outcome| outcome.detectors.iter().copied())
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect()
        })
        .collect()
}

fn validate_config(config: &TrellisConfig, mechanism_count: usize) -> Result<(), DecoderError> {
    config.validate()?;
    if let Some(order) = &config.column_order {
        if order.len() != mechanism_count {
            return Err(DecoderError::InvalidConfiguration(format!(
                "column_order must be a permutation of 0..{mechanism_count}"
            )));
        }
        let mut seen = vec![false; mechanism_count];
        for &index in order {
            if index >= mechanism_count || seen[index] {
                return Err(DecoderError::InvalidConfiguration(format!(
                    "column_order must be a permutation of 0..{mechanism_count}"
                )));
            }
            seen[index] = true;
        }
    }
    Ok(())
}

fn validate_probability(probability: f64, index: usize) -> Result<(), DecoderError> {
    if !(0.0..=1.0).contains(&probability) {
        return Err(DecoderError::InvalidConfiguration(format!(
            "mechanism {index} probability must satisfy 0 <= p <= 1, got {probability}"
        )));
    }
    Ok(())
}

fn merge_indistinguishable_columns(raw_columns: Vec<RawColumn>) -> Vec<RawColumn> {
    let mut first_positions: BTreeMap<(Vec<u64>, Vec<u64>), usize> = BTreeMap::new();
    let mut merged_columns: Vec<RawColumn> = Vec::with_capacity(raw_columns.len());

    for (detectors, observables, probability) in raw_columns {
        let symptoms = (detectors.clone(), observables.clone());
        if let Some(&first_position) = first_positions.get(&symptoms) {
            let first_probability = &mut merged_columns[first_position].2;
            *first_probability = xor_combined_probability(*first_probability, probability);
        } else {
            first_positions.insert(symptoms, merged_columns.len());
            merged_columns.push((detectors, observables, probability));
        }
    }

    merged_columns
}

fn xor_combined_probability(first: f64, second: f64) -> f64 {
    debug_assert!(first > 0.0 && first < 1.0);
    debug_assert!(second > 0.0 && second < 1.0);
    let combined = first * (1.0 - second) + second * (1.0 - first);
    debug_assert!(
        combined > 0.0 && combined < 1.0,
        "the XOR probability of two probabilities in (0, 1) must remain in (0, 1)"
    );
    combined
}

fn column_outcome(
    outcome: &Outcome,
    detector_words: usize,
    logical_words: usize,
    int_metric_scale: i32,
) -> ColumnOutcome {
    let log_prior = libm::log(outcome.probability);
    ColumnOutcome {
        detector_toggle: indices_to_words(&outcome.detectors, detector_words),
        logical_toggle: indices_to_words(&outcome.observables, logical_words),
        probability: outcome.probability,
        log_prior,
        log_prior_int: quantize_metric(log_prior, int_metric_scale),
    }
}

fn validate_indices(
    indices: &[u32],
    upper_bound: usize,
    kind: &str,
    item_noun: &str,
    item_index: usize,
) -> Result<(), DecoderError> {
    let mut seen = std::collections::BTreeSet::new();
    for &index in indices {
        if index as usize >= upper_bound {
            return Err(DecoderError::InvalidConfiguration(format!(
                "{item_noun} {item_index} {kind} index {index} is out of range 0..{upper_bound}"
            )));
        }
        if !seen.insert(index) {
            return Err(DecoderError::InvalidConfiguration(format!(
                "{item_noun} {item_index} repeats {kind} index {index}"
            )));
        }
    }
    Ok(())
}

fn compare_words_as_unsigned(left: &[u64], right: &[u64]) -> Ordering {
    left.iter().rev().cmp(right.iter().rev())
}

/// Quantizes with an `f64` product and round-half-away-from-zero. Upstream's
/// intermediate `long double` width is x86-specific. Divergence is confined to
/// non-power-of-two scales whose exact product lands within one ulp of a half
/// boundary; PECOS owns these numerics, and fixture parity covers the shipped
/// power-of-two scales.
fn quantize_metric(value: f64, scale: i32) -> i64 {
    debug_assert!(
        value != f64::INFINITY,
        "positive-infinite metric input would saturate to the negative sentinel"
    );
    if !value.is_finite() {
        return INT_METRIC_NEG_INF;
    }
    let scaled = value * f64::from(scale);
    let lo = i64_to_f64(INT_METRIC_NEG_INF + 1);
    let hi = i64_to_f64(INT_METRIC_MAX);
    if scaled <= lo {
        INT_METRIC_NEG_INF
    } else if scaled >= hi {
        INT_METRIC_MAX
    } else {
        integral_f64_to_i64(scaled.round())
    }
}

fn i64_to_f64(value: i64) -> f64 {
    let high = i32::try_from(value >> 32).expect("the high i64 word must fit i32");
    let low =
        u32::try_from(value & i64::from(u32::MAX)).expect("the masked low i64 word must fit u32");
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

fn integral_f64_to_i64(value: f64) -> i64 {
    debug_assert!(
        value.is_finite() && value.fract() == 0.0 && value.abs() <= i64_to_f64(INT_METRIC_MAX),
        "integral metric conversion requires a finite integer within the metric saturation range"
    );
    let bits = value.to_bits();
    let negative = bits >> 63 != 0;
    let biased_exponent = i32::try_from((bits >> 52) & 0x7ff).expect("exponent fits i32");
    let exponent = biased_exponent - 1023;
    if exponent < 0 {
        return 0;
    }
    let significand = (bits & ((1_u64 << 52) - 1)) | (1_u64 << 52);
    let magnitude = if exponent >= 52 {
        significand << u32::try_from(exponent - 52).expect("nonnegative shift fits u32")
    } else {
        significand >> u32::try_from(52 - exponent).expect("nonnegative shift fits u32")
    };
    let magnitude = i64::try_from(magnitude).expect("quantized metric magnitude fits i64");
    if negative { -magnitude } else { magnitude }
}

fn saturating_i128_to_i64(value: i128) -> i64 {
    if value > i128::from(i64::MAX) {
        i64::MAX
    } else if value < i128::from(i64::MIN) {
        i64::MIN
    } else {
        i64::try_from(value).expect("range was checked above")
    }
}

fn fixed_mul_round(value: i64, multiplier: i64, scale: i64) -> i64 {
    if value <= INT_METRIC_NEG_INF / 2 {
        return INT_METRIC_NEG_INF;
    }
    if multiplier == 0 {
        return 0;
    }
    if multiplier == scale {
        return value;
    }
    let mut product = i128::from(value) * i128::from(multiplier);
    let divisor = i128::from(scale);
    let rounded = if product >= 0 {
        product += divisor / 2;
        product / divisor
    } else {
        product = -product + divisor / 2;
        -(product / divisor)
    };
    saturating_i128_to_i64(rounded)
}

fn fixed_mul_round_fast(value: i64, multiplier: i64, scale: i64) -> i64 {
    if value <= INT_METRIC_NEG_INF / 2 {
        return INT_METRIC_NEG_INF;
    }
    if multiplier == 0 {
        return 0;
    }
    if multiplier == scale {
        return value;
    }
    if scale == 1024 {
        let mut product = i128::from(value) * i128::from(multiplier);
        let rounded = if product >= 0 {
            product += 512;
            product >> 10
        } else {
            product = -product + 512;
            -(product >> 10)
        };
        return saturating_i128_to_i64(rounded);
    }
    fixed_mul_round(value, multiplier, scale)
}

fn int_metric_add(left: i64, right: i64) -> i64 {
    if left <= INT_METRIC_NEG_INF / 2 || right <= INT_METRIC_NEG_INF / 2 {
        INT_METRIC_NEG_INF
    } else {
        left.saturating_add(right)
    }
}

fn score_int_metric(log_mass: i64, parity: i64, alpha_int: i64, scale: i32) -> i64 {
    int_metric_add(
        log_mass,
        fixed_mul_round_fast(parity, alpha_int, i64::from(scale)),
    )
}

// The oracle's scalar row read; the walk reads rows resolved once per column.
#[cfg(any(test, feature = "runtime-checks"))]
fn suffix_row_value(
    row: &SuffixRow,
    key: &[u64],
    detector_word_offset: usize,
    observed: &[u64],
    values: &SuffixValues,
) -> f64 {
    let pair = &values.probabilities[row.epoch as usize];
    let bit = (key[row.word as usize - detector_word_offset] ^ observed[row.word as usize])
        & (1_u64 << row.bit);
    if bit == 0 { pair.zero } else { pair.one }
}

fn score_prune_candidates(
    frontier: &mut FrontierScratch<f64>,
    score_alpha: f64,
    compatibility: SuffixCompatibility<'_>,
    observed: &[u64],
) {
    if !compatibility.incremental {
        score_candidates(frontier, score_alpha, compatibility, observed);
        return;
    }
    assert_eq!(
        frontier.parent.masses.len(),
        frontier.parent.suffix_sums.len()
    );
    frontier.scores.clear();
    frontier.scores.extend(
        frontier
            .parent
            .masses
            .iter()
            .zip(&frontier.parent.suffix_sums)
            .map(|(&mass, &sum)| mass + score_alpha * sum),
    );
    #[cfg(any(test, feature = "runtime-checks"))]
    {
        let mut reference = frontier.clone_frontier();
        score_candidates(&mut reference, score_alpha, compatibility, observed);
        for (&carried, &summed) in frontier.scores.iter().zip(&reference.scores) {
            assert!(
                if carried.is_finite() && summed.is_finite() {
                    // Relative to the current score: carried rounding error follows the
                    // largest sum a lineage reached, which stays far below this bound for
                    // the row counts and depths decoded here.
                    (carried - summed).abs() <= 1e-9 * (1.0 + summed.abs())
                } else {
                    // A NaN BP posterior makes both scores NaN (payloads may differ);
                    // pruning then drops them.
                    (carried.is_nan() && summed.is_nan()) || carried.to_bits() == summed.to_bits()
                },
                "incremental_score disagrees with summed score: carried={carried}, summed={summed}"
            );
        }
    }
}

/// One suffix row as seen by every candidate: its transposed detector word,
/// bit mask, and the probability selected for a candidate bit of zero or one.
#[derive(Clone, Copy)]
struct ScoreRow<'a> {
    candidates: &'a [u64],
    mask: u64,
    zero: f64,
    one: f64,
}

/// Add `N` rows to each candidate's sum in row order, then store
/// `finalize(candidate, sum)`.
#[inline]
fn add_score_rows<const N: usize>(
    scores: &mut [f64],
    rows: [ScoreRow<'_>; N],
    finalize: impl Fn(usize, f64) -> f64,
) {
    let count = scores.len();
    let rows = rows.map(|row| ScoreRow {
        candidates: &row.candidates[..count],
        ..row
    });
    for (index, accumulator) in scores.iter_mut().enumerate() {
        let mut sum = *accumulator;
        for row in &rows {
            sum += if row.candidates[index] & row.mask != 0 {
                row.one
            } else {
                row.zero
            };
        }
        *accumulator = finalize(index, sum);
    }
}

/// Rows must remain in ascending detector order: each candidate performs the
/// original left-to-right sum. Only the independent candidates may vectorize.
fn score_candidates(
    frontier: &mut FrontierScratch<f64>,
    score_alpha: f64,
    suffix_compatibility: SuffixCompatibility<'_>,
    observed: &[u64],
) {
    frontier.scores.clear();
    if score_alpha == 0.0 {
        frontier.scores.extend_from_slice(&frontier.parent.masses);
        return;
    }
    // Bit-identity requires the standard library's Sum neutral element and
    // left-fold order; the cfg(test) scalar oracle catches changes to either.
    let neutral = std::iter::empty::<f64>().sum::<f64>();
    let rows = suffix_compatibility.rows;
    let (Some(first), Some(last)) = (rows.first(), rows.last()) else {
        frontier.scores.extend(
            frontier
                .parent
                .masses
                .iter()
                .map(|&log_mass| log_mass + score_alpha * neutral),
        );
        return;
    };
    let first_word = first.word as usize;
    frontier.transpose_detectors(
        first_word - frontier.detector_word_offset,
        last.word as usize - frontier.detector_word_offset,
    );
    let count = frontier.parent.masses.len();
    frontier.scores.resize(count, neutral);
    // Load and store each candidate's accumulator once per group of up to four
    // rows. Every candidate keeps exactly the same ordered additions.
    let row_values = |row: &SuffixRow| {
        let probabilities = &suffix_compatibility.values.probabilities[row.epoch as usize];
        let word = row.word as usize;
        let mask = 1_u64 << row.bit;
        let (zero, one) = if observed[word] & mask == 0 {
            (probabilities.zero, probabilities.one)
        } else {
            (probabilities.one, probabilities.zero)
        };
        let offset = word - first_word;
        ScoreRow {
            candidates: &frontier.transposed[offset * count..(offset + 1) * count],
            mask,
            zero,
            one,
        }
    };
    // Leave one final group of one to four rows for score finalization.
    let prefix_len = ((rows.len() - 1) / 4) * 4;
    let (prefix, final_rows) = rows.split_at(prefix_len);
    let (groups, _) = prefix.as_chunks::<4>();
    for group in groups {
        add_score_rows(
            &mut frontier.scores,
            group.each_ref().map(row_values),
            |_, sum| sum,
        );
    }
    let masses = &frontier.parent.masses[..count];
    let finalize = |index: usize, sum: f64| masses[index] + score_alpha * sum;
    match final_rows {
        [a] => add_score_rows(&mut frontier.scores, [row_values(a)], finalize),
        [a, b] => add_score_rows(&mut frontier.scores, [a, b].map(row_values), finalize),
        [a, b, c] => add_score_rows(&mut frontier.scores, [a, b, c].map(row_values), finalize),
        [a, b, c, d] => {
            add_score_rows(&mut frontier.scores, [a, b, c, d].map(row_values), finalize);
        }
        _ => unreachable!("nonempty final scoring group"),
    }
    #[cfg(any(test, feature = "runtime-checks"))]
    {
        // Independent original scalar XOR selection and left fold, reading
        // physical parent keys rather than the transposed candidate buffer.
        for (index, &mass) in frontier.parent.masses.iter().enumerate() {
            let key = frontier.parent.key(index, frontier.stride);
            let parity: f64 = suffix_compatibility
                .rows
                .iter()
                .map(|row| {
                    let pair = &suffix_compatibility.values.probabilities[row.epoch as usize];
                    let original = (key[row.word as usize - frontier.detector_word_offset]
                        ^ observed[row.word as usize])
                        & (1_u64 << row.bit);
                    if original == 0 { pair.zero } else { pair.one }
                })
                .sum();
            let expected = mass + score_alpha * parity;
            assert_eq!(
                frontier.scores[index].to_bits(),
                expected.to_bits(),
                "observed-row scalar score bits"
            );
        }
    }
}

/// The scorer as it was before grouping, kept verbatim as the test oracle.
#[cfg(test)]
fn score_candidates_reference(
    frontier: &mut FrontierScratch<f64>,
    score_alpha: f64,
    suffix_compatibility: SuffixCompatibility<'_>,
    observed: &[u64],
) {
    frontier.scores.clear();
    if score_alpha == 0.0 {
        frontier.scores.extend_from_slice(&frontier.parent.masses);
        return;
    }
    // Bit-identity requires the standard library's Sum neutral element and
    // left-fold order; the cfg(test) scalar oracle catches changes to either.
    let neutral = std::iter::empty::<f64>().sum::<f64>();
    let rows = suffix_compatibility.rows;
    let (Some(first), Some(last)) = (rows.first(), rows.last()) else {
        frontier.scores.extend(
            frontier
                .parent
                .masses
                .iter()
                .map(|&log_mass| log_mass + score_alpha * neutral),
        );
        return;
    };
    let first_word = first.word as usize;
    frontier.transpose_detectors(
        first_word - frontier.detector_word_offset,
        last.word as usize - frontier.detector_word_offset,
    );
    let count = frontier.parent.masses.len();
    frontier.scores.resize(count, neutral);
    for row in suffix_compatibility.rows {
        let probabilities = &suffix_compatibility.values.probabilities[row.epoch as usize];
        let (zero, one) = (probabilities.zero, probabilities.one);
        let word = row.word as usize;
        let observed_word = observed[word];
        let mask = 1_u64 << row.bit;
        let offset = word - first_word;
        let candidates = &frontier.transposed[offset * count..(offset + 1) * count];
        for (accumulator, &candidate) in frontier.scores.iter_mut().zip(candidates) {
            let mismatch = (candidate ^ observed_word) & mask != 0;
            *accumulator += if mismatch { one } else { zero };
        }
    }
    for (score, &log_mass) in frontier.scores.iter_mut().zip(&frontier.parent.masses) {
        *score = log_mass + score_alpha * *score;
    }
}

fn score_candidates_int(
    frontier: &mut FrontierScratch<i64>,
    alpha_int: i64,
    scale: i32,
    suffix_compatibility: SuffixCompatibility<'_>,
    observed: &[u64],
) {
    frontier.scores.clear();
    // Skip entirely: fixed_mul_round* handles sentinel parity before a zero
    // multiplier, so multiplying an ln(0) suffix by zero would poison the score.
    if alpha_int == 0 {
        frontier.scores.extend_from_slice(&frontier.parent.masses);
        return;
    }
    let rows = suffix_compatibility.rows;
    let (Some(first), Some(last)) = (rows.first(), rows.last()) else {
        frontier.scores.extend(
            frontier
                .parent
                .masses
                .iter()
                .map(|&log_mass| score_int_metric(log_mass, 0, alpha_int, scale)),
        );
        return;
    };
    let first_word = first.word as usize;
    frontier.transpose_detectors(first_word, last.word as usize);
    let count = frontier.parent.masses.len();
    frontier.scores.resize(count, 0);
    for row in suffix_compatibility.rows {
        let probabilities = &suffix_compatibility.values.probabilities[row.epoch as usize];
        let (zero, one) = (probabilities.zero_int, probabilities.one_int);
        let word = row.word as usize;
        let observed_word = observed[word];
        let mask = 1_u64 << row.bit;
        let offset = word - first_word;
        let candidates = &frontier.transposed[offset * count..(offset + 1) * count];
        for (accumulator, &candidate) in frontier.scores.iter_mut().zip(candidates) {
            let mismatch = (candidate ^ observed_word) & mask != 0;
            *accumulator = int_metric_add(*accumulator, if mismatch { one } else { zero });
        }
    }
    for (score, &log_mass) in frontier.scores.iter_mut().zip(&frontier.parent.masses) {
        *score = score_int_metric(log_mass, *score, alpha_int, scale);
    }
}

fn prune(
    frontier: &mut FrontierScratch<f64>,
    k: usize,
    delta: f64,
    score_alpha: f64,
    suffix_compatibility: SuffixCompatibility<'_>,
    observed: &[u64],
    mode: DecodeMode,
) -> PruneResult<f64> {
    #[cfg(any(test, feature = "runtime-checks"))]
    let mut reference = frontier.clone_frontier();
    // A walk that skips rescoring hands its carried scores to the prune.
    #[cfg(any(test, feature = "runtime-checks"))]
    reference.scores.clone_from(&frontier.scores);
    let result = prune_impl(
        frontier,
        k,
        delta,
        score_alpha,
        suffix_compatibility,
        observed,
        mode,
    );
    #[cfg(any(test, feature = "runtime-checks"))]
    {
        retention_equivalence_self_test();
        let expected = prune_reference(
            &mut reference,
            k,
            delta,
            score_alpha,
            suffix_compatibility,
            observed,
            mode,
        );
        assert_eq!(
            frontier.parent.words, reference.parent.words,
            "retained state/key order"
        );
        assert!(
            frontier
                .parent
                .masses
                .iter()
                .map(|x| x.to_bits())
                .eq(reference.parent.masses.iter().map(|x| x.to_bits())),
            "mass bits"
        );
        assert!(
            frontier
                .parent
                .suffix_sums
                .iter()
                .map(|x| x.to_bits())
                .eq(reference.parent.suffix_sums.iter().map(|x| x.to_bits())),
            "suffix sum bits"
        );
        assert!(
            frontier
                .scores
                .iter()
                .map(|x| x.to_bits())
                .eq(reference.scores.iter().map(|x| x.to_bits())),
            "score bits"
        );
        assert_eq!(
            (
                frontier.stride,
                frontier.detector_words,
                frontier.detector_word_offset
            ),
            (
                reference.stride,
                reference.detector_words,
                reference.detector_word_offset
            )
        );
        assert_eq!(
            (
                result.dropped_states,
                result.dropped_log_mass.to_bits(),
                result.k_capped,
                result.delta_pruned
            ),
            (
                expected.dropped_states,
                expected.dropped_log_mass.to_bits(),
                expected.k_capped,
                expected.delta_pruned
            )
        );
    }
    result
}
#[cfg(any(test, feature = "runtime-checks"))]
fn retention_equivalence_self_test() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let mut seed = 0x89ab_cd01_2345_6789_u64;
        let mut random = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            seed
        };
        for stride in [0, 1, 2, 4, 13] {
            for count in [0, 1, 2, 63, 256, 512] {
                for pattern in 0..4 {
                    let mut a = FrontierScratch::<f64> {
                        stride,
                        detector_words: stride,
                        ..Default::default()
                    };
                    a.parent.words.extend((0..stride * count).map(|_| random()));
                    a.parent
                        .masses
                        .extend((0..count).map(|_| f64::from_bits(random())));
                    a.parent
                        .suffix_sums
                        .extend((0..count).map(|_| f64::from_bits(random())));
                    a.retained.extend((0..count).map(|i| match pattern {
                        0 => false,
                        1 => true,
                        2 => i % 2 == 0,
                        _ => random() >> 63 != 0,
                    }));
                    a.branches.words.resize(3 * stride, u64::MAX);
                    a.branches.masses.resize(3, -1.0);
                    let mut b = a.clone();
                    a.retain();
                    b.retain_in_place();
                    assert_eq!(a.parent.words, b.parent.words);
                    assert!(
                        a.parent.masses.iter().map(|x| x.to_bits()).eq(b
                            .parent
                            .masses
                            .iter()
                            .map(|x| x.to_bits()))
                    );
                    assert!(
                        a.parent.suffix_sums.iter().map(|x| x.to_bits()).eq(b
                            .parent
                            .suffix_sums
                            .iter()
                            .map(|x| x.to_bits()))
                    );
                    b.reset(&vec![0; stride], &[], &vec![0; stride], 0.0);
                }
            }
        }
    });
}

#[cfg(any(test, feature = "runtime-checks"))]
fn prune_reference(
    frontier: &mut FrontierScratch<f64>,
    k: usize,
    delta: f64,
    score_alpha: f64,
    suffix_compatibility: SuffixCompatibility<'_>,
    observed: &[u64],
    mode: DecodeMode,
) -> PruneResult<f64> {
    if k == usize::MAX && delta.is_infinite() {
        return PruneResult {
            dropped_states: 0,
            dropped_log_mass: f64::NEG_INFINITY,
            k_capped: false,
            delta_pruned: false,
        };
    }

    score_prune_candidates(frontier, score_alpha, suffix_compatibility, observed);
    let better = |&left: &usize, &right: &usize| {
        frontier.scores[right]
            .total_cmp(&frontier.scores[left])
            .then_with(|| {
                compare_state_words(
                    frontier.parent.key(left, frontier.stride),
                    frontier.parent.key(right, frontier.stride),
                    frontier.detector_words,
                )
            })
    };
    let best = (0..frontier.parent.masses.len())
        .min_by(better)
        .expect("a nonempty merged frontier must have a score");
    let cutoff = frontier.scores[best] - delta;
    frontier.indices.clear();
    frontier.indices.extend(
        (0..frontier.parent.masses.len()).filter(|&candidate| frontier.scores[candidate] >= cutoff),
    );
    let eligible = frontier.indices.len();
    if eligible > k {
        frontier.indices.select_nth_unstable_by(k, better);
        frontier.indices.truncate(k);
    }

    frontier.retained.clear();
    frontier
        .retained
        .resize(frontier.parent.masses.len(), false);
    for &candidate in &frontier.indices {
        frontier.retained[candidate] = true;
    }
    let original_states = frontier.parent.masses.len();
    let retained_states = frontier.indices.len();
    let mut dropped_log_mass = f64::NEG_INFINITY;
    if mode == DecodeMode::Full {
        // Keep the existing score-ordered summation for bitwise telemetry stability.
        frontier.indices.clear();
        frontier
            .indices
            .extend((0..original_states).filter(|&i| !frontier.retained[i]));
        frontier.indices.sort_unstable_by(better);
        for &candidate in &frontier.indices {
            dropped_log_mass = logaddexp(dropped_log_mass, frontier.parent.masses[candidate]);
        }
    }
    frontier.retain();
    PruneResult {
        dropped_states: (original_states - retained_states) as u64,
        dropped_log_mass,
        k_capped: original_states > k,
        delta_pruned: original_states.min(k) > eligible,
    }
}

// A sufficient guard, not a decoder parameter or an approximation.
//
// Finite delta: b=delta/4 and h=delta/2 are exact. If every score is in
// [-b,b], best-delta <= -3delta/4 < -h. Monotonic binary64 rounding gives
// cutoff <= -h (negative overflow also satisfies this), while every score
// >= -b >= -h. Therefore all original >= tests pass.
//
// Infinite delta: a finite best score gives cutoff = -inf, which every finite
// score passes. The bound f64::MAX admits exactly the finite scores.
//
// The comparison against a finite bound excludes both infinities and every
// NaN. The 1e6 threshold is no part of the proof: it only skips this scan
// when delta is small enough that the cutoff is likely to drop states.
fn wide_delta_all_scores_pass(scores: &[f64], delta: f64) -> bool {
    if scores.is_empty() || delta.is_nan() || delta < 1e6 {
        return false;
    }
    let bound = if delta.is_infinite() {
        f64::MAX
    } else {
        delta * 0.25
    };
    scores.iter().all(|score| score.abs() <= bound)
}

fn prune_impl(
    frontier: &mut FrontierScratch<f64>,
    k: usize,
    delta: f64,
    score_alpha: f64,
    suffix_compatibility: SuffixCompatibility<'_>,
    observed: &[u64],
    mode: DecodeMode,
) -> PruneResult<f64> {
    if k == usize::MAX && delta.is_infinite() {
        return PruneResult {
            dropped_states: 0,
            dropped_log_mass: f64::NEG_INFINITY,
            k_capped: false,
            delta_pruned: false,
        };
    }

    score_prune_candidates(frontier, score_alpha, suffix_compatibility, observed);
    let better = |&left: &usize, &right: &usize| {
        frontier.scores[right]
            .total_cmp(&frontier.scores[left])
            .then_with(|| {
                compare_state_words(
                    frontier.parent.key(left, frontier.stride),
                    frontier.parent.key(right, frontier.stride),
                    frontier.detector_words,
                )
            })
    };
    let eligible = if wide_delta_all_scores_pass(&frontier.scores, delta) {
        let count = frontier.parent.masses.len();
        frontier.indices.clear();
        frontier.retained.clear();
        if count > k {
            // Identical to the original all-eligible filtered index sequence.
            // Preserve the original full-key comparator and selection call.
            frontier.indices.extend(0..count);
            frontier.indices.select_nth_unstable_by(k, better);
            frontier.indices.truncate(k);
            frontier.retained.resize(count, false);
            for &candidate in &frontier.indices {
                frontier.retained[candidate] = true;
            }
        } else {
            // Vec<bool> stores ordinary boolean byte flags; resize can fill
            // them in bulk rather than pushing one flag per membership test.
            frontier.retained.resize(count, true);
        }
        count
    } else {
        let best = (0..frontier.parent.masses.len())
            .min_by(better)
            .expect("a nonempty merged frontier must have a score");
        let cutoff = frontier.scores[best] - delta;
        frontier.indices.clear();
        frontier.retained.clear();
        // Most frontiers need only their cutoff mask. Count the same decisions
        // without writing an index for every survivor unless selection needs it.
        let mut eligible = 0;
        for candidate in 0..frontier.parent.masses.len() {
            let keep = frontier.scores[candidate] >= cutoff;
            frontier.retained.push(keep);
            eligible += usize::from(keep);
        }
        if eligible > k {
            frontier.indices.extend(
                (0..frontier.parent.masses.len()).filter(|&candidate| frontier.retained[candidate]),
            );
            frontier.indices.select_nth_unstable_by(k, better);
            frontier.indices.truncate(k);
            // Selection uses the unchanged total-score/full-key comparator. Rebuild
            // the mask only when the cap actually removes an eligible state.
            frontier.retained.fill(false);
            for &candidate in &frontier.indices {
                frontier.retained[candidate] = true;
            }
        }
        eligible
    };
    let original_states = frontier.parent.masses.len();
    let retained_states = eligible.min(k);
    let mut dropped_log_mass = f64::NEG_INFINITY;
    if mode == DecodeMode::Full {
        // Keep the existing score-ordered summation for bitwise telemetry stability.
        frontier.indices.clear();
        frontier
            .indices
            .extend((0..original_states).filter(|&i| !frontier.retained[i]));
        frontier.indices.sort_unstable_by(better);
        for &candidate in &frontier.indices {
            dropped_log_mass = logaddexp(dropped_log_mass, frontier.parent.masses[candidate]);
        }
    }
    frontier.retain_in_place();
    PruneResult {
        dropped_states: (original_states - retained_states) as u64,
        dropped_log_mass,
        k_capped: original_states > k,
        delta_pruned: original_states.min(k) > eligible,
    }
}

fn prune_maxlog(
    frontier: &mut FrontierScratch<i64>,
    k: usize,
    delta_int: i64,
    alpha_int: i64,
    scale: i32,
    suffix_compatibility: SuffixCompatibility<'_>,
    observed: &[u64],
) -> PruneResult<i64> {
    assert!(
        suffix_compatibility.values.int_metric_scale == Some(scale),
        "integer suffix scoring requires a table quantized at the decoder's metric scale"
    );
    score_candidates_int(frontier, alpha_int, scale, suffix_compatibility, observed);
    frontier.indices.clear();
    frontier.indices.extend(0..frontier.parent.masses.len());
    // Preserve the integer score tie-break: mass descending, then key.
    frontier.indices.sort_unstable_by(|&left, &right| {
        frontier.scores[right]
            .cmp(&frontier.scores[left])
            .then_with(|| frontier.parent.masses[right].cmp(&frontier.parent.masses[left]))
            .then_with(|| {
                compare_state_words(
                    frontier.parent.key(left, frontier.stride),
                    frontier.parent.key(right, frontier.stride),
                    frontier.detector_words,
                )
            })
            .then_with(|| left.cmp(&right))
    });
    let cutoff = frontier.scores[frontier.indices[0]].saturating_sub(delta_int);
    frontier.retained.clear();
    frontier
        .retained
        .resize(frontier.parent.masses.len(), false);
    let mut dropped_states = 0;
    let mut dropped_log_mass = INT_METRIC_NEG_INF;
    let mut k_capped = false;
    let mut delta_pruned = false;

    for (index, &candidate) in frontier.indices.iter().enumerate() {
        let within_k = index < k;
        let within_delta = frontier.scores[candidate] >= cutoff;
        if within_k && within_delta {
            frontier.retained[candidate] = true;
        } else {
            dropped_states += 1;
            dropped_log_mass = dropped_log_mass.max(frontier.parent.masses[candidate]);
            k_capped |= !within_k;
            delta_pruned |= within_k && !within_delta;
        }
    }

    frontier.retain();
    PruneResult {
        dropped_states,
        dropped_log_mass,
        k_capped,
        delta_pruned,
    }
}

#[derive(Clone, Debug)]
struct ScoreUpdates {
    before: Vec<SuffixRow>,
    after: Vec<SuffixRow>,
}

fn build_score_updates(
    columns: &[Column],
    values: &SuffixValues,
    check_finite: bool,
) -> Result<Vec<ScoreUpdates>, DecoderError> {
    let mut tables = Vec::with_capacity(columns.len());
    for (index, column) in columns.iter().enumerate() {
        let toggled =
            |row: &&SuffixRow| column.detector_toggle[row.word as usize] & (1_u64 << row.bit) != 0;
        let before = if index == 0 {
            Vec::new()
        } else {
            columns[index - 1]
                .suffix_compatibility
                .iter()
                .filter(toggled)
                .cloned()
                .collect()
        };
        let after = column
            .suffix_compatibility
            .iter()
            .filter(|row| index == 0 || toggled(row))
            .cloned()
            .collect();
        let updates = ScoreUpdates { before, after };
        if check_finite {
            for row in updates.before.iter().chain(&updates.after) {
                let pair = &values.probabilities[row.epoch as usize];
                if !pair.zero.is_finite() || !pair.one.is_finite() {
                    let detector = row.word as usize * WORD_BITS + usize::from(row.bit);
                    return Err(DecoderError::InvalidConfiguration(format!(
                        "incremental_score has a non-finite suffix score at detector {detector}: a mechanism probability so small that 1 - 2p rounds to 1 makes the suffix score -inf; leave incremental_score off for this model"
                    )));
                }
            }
        }
        tables.push(updates);
    }
    Ok(tables)
}

fn build_suffix_epochs<'a>(
    columns: impl DoubleEndedIterator<Item = (&'a [u64], &'a [u64])> + ExactSizeIterator,
    num_detectors: usize,
) -> Result<(Vec<SuffixEpoch>, Vec<Vec<SuffixRow>>), DecoderError> {
    let detector_words = checked_detector_words(num_detectors)?;
    let mut tables = vec![Vec::new(); columns.len()];
    let mut epochs: Vec<SuffixEpoch> = (0..num_detectors)
        .map(|detector| SuffixEpoch {
            detector,
            column_index: None,
        })
        .collect();
    let mut current_epochs: Vec<usize> = (0..num_detectors).collect();
    for (column_index, (active_mask, detector_toggle)) in columns.enumerate().rev() {
        debug_assert_eq!(active_mask.len(), detector_words as usize);
        for (word, mask) in (0..detector_words).zip(active_mask) {
            for bit in set_bits(std::slice::from_ref(mask)) {
                let detector = word as usize * WORD_BITS + bit;
                // Only referenced epochs must fit; final first-toggle updates
                // can create epochs that no column ever reads.
                let epoch = u32::try_from(current_epochs[detector]).map_err(|_| {
                    DecoderError::InvalidConfiguration(
                        "referenced suffix epoch must fit u32".into(),
                    )
                })?;
                tables[column_index].push(SuffixRow {
                    word,
                    epoch,
                    bit: u8::try_from(bit).expect("detector bit must fit u8"),
                });
            }
        }
        for detector in set_bits(detector_toggle) {
            current_epochs[detector] = epochs.len();
            epochs.push(SuffixEpoch {
                detector,
                column_index: Some(column_index),
            });
        }
    }
    Ok((epochs, tables))
}

fn checked_detector_words(num_detectors: usize) -> Result<u32, DecoderError> {
    u32::try_from(words_for(num_detectors))
        .map_err(|_| DecoderError::InvalidConfiguration("detector word count must fit u32".into()))
}

fn bp_score_probability(posterior_llr: f64) -> f64 {
    let probability = 1.0 / (1.0 + libm::exp(posterior_llr));
    probability.clamp(BP_SCORE_PROBABILITY_MIN, 1.0 - BP_SCORE_PROBABILITY_MIN)
}

#[cfg(not(debug_assertions))]
fn debug_assert_model_invariants(_columns: &[Column], _touched_detectors: &[u64]) {}

#[cfg(debug_assertions)]
fn debug_assert_model_invariants(columns: &[Column], touched_detectors: &[u64]) {
    let mut closed_detectors = vec![0; touched_detectors.len()];
    for column in columns {
        debug_assert!(
            closed_detectors
                .iter()
                .zip(&column.close_mask)
                .all(|(&closed, &closing)| closed & closing == 0),
            "close masks must be disjoint"
        );
        or_assign(&mut closed_detectors, &column.close_mask);
        debug_assert!(
            closed_detectors
                .iter()
                .zip(&column.active_mask)
                .all(|(&closed, &active)| closed & active == 0),
            "a detector must not remain active after its closing column"
        );
    }
    debug_assert_eq!(
        closed_detectors, touched_detectors,
        "close masks must partition touched detectors"
    );
    debug_assert!(
        columns
            .last()
            .is_none_or(|column| column.active_mask.iter().all(|&word| word == 0)),
        "the final column must have an empty active mask"
    );
}

#[cfg(not(debug_assertions))]
fn debug_assert_factor_model_invariants(_columns: &[FactorColumn], _touched_detectors: &[u64]) {}

#[cfg(debug_assertions)]
fn debug_assert_factor_model_invariants(columns: &[FactorColumn], touched_detectors: &[u64]) {
    let mut closed_detectors = vec![0; touched_detectors.len()];
    for column in columns {
        debug_assert!(
            closed_detectors
                .iter()
                .zip(&column.close_mask)
                .all(|(&closed, &closing)| closed & closing == 0),
            "close masks must be disjoint"
        );
        or_assign(&mut closed_detectors, &column.close_mask);
        debug_assert!(
            closed_detectors
                .iter()
                .zip(&column.active_mask)
                .all(|(&closed, &active)| closed & active == 0),
            "a detector must not remain active after its closing column"
        );
    }
    debug_assert_eq!(
        closed_detectors, touched_detectors,
        "close masks must partition touched detectors"
    );
    debug_assert!(
        columns
            .last()
            .is_none_or(|column| column.active_mask.iter().all(|&word| word == 0)),
        "the final column must have an empty active mask"
    );
}

#[cfg(test)]
fn suffix_compatibility_score(
    active_syndrome: &[u64],
    observed: &[u64],
    suffix_compatibility: SuffixCompatibility<'_>,
) -> f64 {
    suffix_compatibility
        .rows
        .iter()
        .map(|reference| {
            let row = &suffix_compatibility.values.probabilities[reference.epoch as usize];
            let word_index = reference.word as usize;
            let bit_mask = 1 << reference.bit;
            if (active_syndrome[word_index] ^ observed[word_index]) & bit_mask == 0 {
                row.zero
            } else {
                row.one
            }
        })
        .sum()
}

#[cfg(test)]
fn suffix_compatibility_score_int(
    active_syndrome: &[u64],
    observed: &[u64],
    suffix_compatibility: SuffixCompatibility<'_>,
) -> i64 {
    suffix_compatibility
        .rows
        .iter()
        .fold(0, |total, reference| {
            let row = &suffix_compatibility.values.probabilities[reference.epoch as usize];
            let word_index = reference.word as usize;
            let bit_mask = 1 << reference.bit;
            let term = if (active_syndrome[word_index] ^ observed[word_index]) & bit_mask == 0 {
                row.zero_int
            } else {
                row.one_int
            };
            int_metric_add(total, term)
        })
}

fn finish_maxlog_decode(
    dropped_mass: bool,
    frontier: &FrontierScratch<i64>,
    scale: i32,
    stats: MaxLogDecodeStats,
) -> TrellisDecodeAttempt {
    let mut terminal_by_logical = BTreeMap::<Vec<u64>, i64>::new();
    for (index, &log_mass) in frontier.parent.masses.iter().enumerate() {
        let logical =
            frontier.parent.key(index, frontier.stride)[frontier.detector_words..].to_vec();
        // The final column closes every active detector, so StateKey uniqueness
        // already implies one terminal entry per logical label. Upstream's
        // per-label MAX fold is therefore a no-op in this representation.
        assert!(
            terminal_by_logical.insert(logical, log_mass).is_none(),
            "terminal boundary states must be unique per logical label"
        );
    }
    let mut terminal: Vec<(Vec<u64>, i64)> = terminal_by_logical.into_iter().collect();
    terminal.sort_by(|(left_logical, left_mass), (right_logical, right_mass)| {
        right_mass
            .cmp(left_mass)
            .then_with(|| compare_words_as_unsigned(left_logical, right_logical))
    });
    let (winner_logical, winner_mass) = &terminal[0];
    let scale_f64 = f64::from(scale);
    let runner_up_gap = terminal
        .get(1)
        .map(|(_, runner_up_mass)| i64_to_f64(*winner_mass - *runner_up_mass) / scale_f64);
    let logical_masses = terminal
        .iter()
        .map(|(logical, log_mass)| TrellisLogicalMass {
            logical: ObsMask::from_words(logical),
            log_mass: i64_to_f64(*log_mass) / scale_f64,
        })
        .collect();
    let status = if stats.dropped_states == 0 {
        TrellisStatus::Exact
    } else {
        TrellisStatus::Pruned {
            k_capped: stats.k_capped,
            delta_pruned: stats.delta_pruned,
        }
    };

    TrellisDecodeAttempt::Success(TrellisResult {
        predicted: ObsMask::from_words(winner_logical),
        log_evidence: i64_to_f64(*winner_mass) / scale_f64,
        runner_up_gap,
        peak_retained_states: stats.peak_retained_states,
        processed_columns: stats.processed_columns,
        transitions: stats.transitions,
        dropped_states: stats.dropped_states,
        dropped_log_mass: dropped_mass.then(|| {
            if stats.dropped_log_mass == INT_METRIC_NEG_INF {
                f64::NEG_INFINITY
            } else {
                i64_to_f64(stats.dropped_log_mass) / scale_f64
            }
        }),
        bp_seconds: stats.bp_seconds,
        bp_runs: 0,
        escalation_rungs_used: 0,
        status,
        logical_masses,
    })
}

fn sort_candidates(candidates: &mut [Candidate]) {
    candidates.sort_by(|left, right| {
        right
            .log_mass
            .total_cmp(&left.log_mass)
            .then_with(|| left.key.cmp(&right.key))
    });
}

fn logaddexp(left: f64, right: f64) -> f64 {
    if left == f64::NEG_INFINITY {
        return right;
    }
    if right == f64::NEG_INFINITY {
        return left;
    }
    let (high, low) = if left.total_cmp(&right) == Ordering::Less {
        (right, left)
    } else {
        (left, right)
    };
    high + libm::log1p(libm::exp(low - high))
}

fn unexplainable_error() -> DecoderError {
    DecoderError::DecodingFailed("syndrome is unexplainable at the given pruning parameters".into())
}

const fn words_for(bits: usize) -> usize {
    bits.div_ceil(WORD_BITS)
}

fn indices_to_words(indices: &[u32], word_count: usize) -> Vec<u64> {
    let mut words = vec![0; word_count];
    for &index in indices {
        set_bit(&mut words, index as usize);
    }
    words
}

fn syndrome_to_words(syndrome: &[u8], word_count: usize) -> Vec<u64> {
    let mut words = vec![0; word_count];
    for (index, &value) in syndrome.iter().enumerate() {
        if value != 0 {
            set_bit(&mut words, index);
        }
    }
    words
}

fn set_bit(words: &mut [u64], index: usize) {
    words[index / WORD_BITS] |= 1 << (index % WORD_BITS);
}

fn set_bits(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    // Ascending visit order is load-bearing: downstream float reductions sum in
    // this order and the bitwise snapshots pin it. Skipping zero words
    // and clearing lowest set bits preserves that order exactly.
    words.iter().enumerate().flat_map(|(word_index, &word)| {
        let mut remaining = word;
        std::iter::from_fn(move || {
            if remaining == 0 {
                return None;
            }
            let bit = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            Some(word_index * WORD_BITS + bit)
        })
    })
}

fn xor_assign(left: &mut [u64], right: &[u64]) {
    for (left_word, &right_word) in left.iter_mut().zip(right) {
        *left_word ^= right_word;
    }
}

fn or_assign(left: &mut [u64], right: &[u64]) {
    for (left_word, &right_word) in left.iter_mut().zip(right) {
        *left_word |= right_word;
    }
}

fn and_assign(left: &mut [u64], right: &[u64]) {
    for (left_word, &right_word) in left.iter_mut().zip(right) {
        *left_word &= right_word;
    }
}

fn and_not_assign(left: &mut [u64], right: &[u64]) {
    for (left_word, &right_word) in left.iter_mut().zip(right) {
        *left_word &= !right_word;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn resumable_unusable_scores_remain_an_engine_fault_and_can_be_cancelled() {
        let decoder = super::TrellisDecoder::from_dem_str(
            "error(0.2) D0 L0\nerror(0.1) D0",
            super::TrellisConfig {
                k: 1,
                ..super::TrellisConfig::default()
            },
        )
        .unwrap();
        let mut bounded = decoder.into_resumable().unwrap();
        bounded.begin(&[0]).unwrap();
        // Inject an engine fault after valid preparation. It must never be
        // reclassified as a genuine no-path that a committee could absorb.
        bounded
            .decoder
            .scratch
            .float_progress
            .frontier
            .parent
            .masses[0] = f64::NAN;
        let progress = bounded.step(1).unwrap();
        assert!(progress.ready_to_finish);
        assert_eq!(bounded.step(1).unwrap(), progress);
        assert!(matches!(
            bounded.finish().unwrap(),
            super::TrellisDecodeAttempt::Error(super::DecoderError::InternalError(_))
        ));
        bounded.begin(&[0]).unwrap();
        bounded.step(1).unwrap();
        bounded.cancel();
        bounded.begin(&[1]).unwrap();
        bounded.step(usize::MAX).unwrap();
        assert!(matches!(
            bounded.finish().unwrap(),
            super::TrellisDecodeAttempt::Success(_)
        ));
    }

    use super::{
        INT_METRIC_MAX, INT_METRIC_NEG_INF, MetricMode, SparseDem, TrellisConfig, TrellisDecoder,
        bp_score_probability, fixed_mul_round, fixed_mul_round_fast, i64_to_f64, logaddexp,
        merge_indistinguishable_columns, quantize_metric,
    };
    use std::collections::BTreeMap;

    fn assert_retained_equal(a: &super::TrellisResult, b: &super::TrellisResult) {
        let super::TrellisResult {
            predicted,
            log_evidence,
            runner_up_gap,
            peak_retained_states,
            processed_columns,
            transitions,
            dropped_states,
            dropped_log_mass,
            bp_seconds,
            bp_runs,
            escalation_rungs_used,
            status,
            logical_masses,
        } = a;
        assert_eq!(predicted, &b.predicted);
        assert_eq!(log_evidence.to_bits(), b.log_evidence.to_bits());
        assert_eq!(
            runner_up_gap.map(f64::to_bits),
            b.runner_up_gap.map(f64::to_bits)
        );
        assert_eq!(*peak_retained_states, b.peak_retained_states);
        assert_eq!(*processed_columns, b.processed_columns);
        assert_eq!(*transitions, b.transitions);
        assert_eq!(*dropped_states, b.dropped_states);
        assert_eq!(*bp_runs, b.bp_runs);
        assert_eq!(*escalation_rungs_used, b.escalation_rungs_used);
        assert_eq!(*status, b.status);
        assert!(bp_seconds.is_finite() && *bp_seconds >= 0.0);
        assert!(b.bp_seconds.is_finite() && b.bp_seconds >= 0.0);
        if *bp_runs == 0 {
            assert_eq!(bp_seconds.to_bits(), b.bp_seconds.to_bits());
        }
        assert_eq!(logical_masses.len(), b.logical_masses.len());
        for (left, right) in logical_masses.iter().zip(&b.logical_masses) {
            assert_eq!(left.logical, right.logical);
            assert_eq!(left.log_mass.to_bits(), right.log_mass.to_bits());
        }
        assert!(dropped_log_mass.is_some());
        assert_eq!(b.dropped_log_mass, None);
    }

    #[test]
    fn dropped_mass_flag_controls_accumulation_and_observable_adapter() {
        use pecos_decoder_core::ObservableDecoder;
        assert!(!TrellisConfig::default().dropped_mass);
        assert!(!super::bp_trellis::BpTrellisConfig::default().dropped_mass);
        let mut predictions = Vec::new();
        for dropped_mass in [false, true] {
            let mut decoder = TrellisDecoder::from_dem_str(
                "error(0.25) L0\nerror(0.2) L1",
                TrellisConfig {
                    dropped_mass,
                    k: 1,
                    ..TrellisConfig::default()
                },
            )
            .unwrap();
            let full = decoder.decode(&[]).unwrap();
            assert!(full.dropped_states > 0);
            assert_eq!(full.dropped_log_mass.is_some(), dropped_mass);
            assert_eq!(
                decoder.scratch.float_progress.dropped_log_mass == f64::NEG_INFINITY,
                !dropped_mass
            );
            let predicted = decoder.decode_obs(&[]).unwrap();
            assert_eq!(predicted, full.predicted);
            assert_eq!(
                decoder.scratch.float_progress.dropped_log_mass == f64::NEG_INFINITY,
                !dropped_mass
            );
            assert_eq!(
                decoder.decode_to_observables(&[]).unwrap(),
                predicted.to_u64().unwrap()
            );
            predictions.push(predicted);
        }
        assert_eq!(predictions[0], predictions[1]);
    }

    #[test]
    fn nary_dropped_mass_flag_controls_accumulation_and_observable_adapter() {
        use crate::factor::{Factor, FactorModel, Outcome};
        use pecos_decoder_core::ObservableDecoder;

        let model = FactorModel::new(
            vec![Factor {
                outcomes: vec![
                    Outcome {
                        probability: 0.5,
                        detectors: vec![],
                        observables: vec![],
                    },
                    Outcome {
                        probability: 0.3,
                        detectors: vec![],
                        observables: vec![0],
                    },
                    Outcome {
                        probability: 0.2,
                        detectors: vec![],
                        observables: vec![1],
                    },
                ],
            }],
            0,
            2,
        )
        .unwrap();
        let mut predictions = Vec::new();
        for dropped_mass in [false, true] {
            let mut decoder = TrellisDecoder::from_factor_model(
                &model,
                TrellisConfig {
                    k: 1,
                    dropped_mass,
                    ..TrellisConfig::default()
                },
            )
            .unwrap();
            assert!(matches!(decoder.model.kernel, super::Kernel::Nary(_)));
            let result = decoder.decode(&[]).unwrap();
            assert!(result.dropped_states > 0);
            assert_eq!(result.dropped_log_mass.is_some(), dropped_mass);
            let raw_mass = decoder.scratch.float_progress.dropped_log_mass;
            if dropped_mass {
                assert!(raw_mass.is_finite());
                assert_eq!(
                    result.dropped_log_mass.expect("enabled").to_bits(),
                    raw_mass.to_bits()
                );
            } else {
                assert_eq!(
                    raw_mass.to_bits(),
                    f64::NEG_INFINITY.to_bits(),
                    "flag off must not accumulate N-ary dropped mass"
                );
            }
            // Each entry point starts a fresh attempt and follows the same flag.
            assert_eq!(decoder.decode_obs(&[]).unwrap(), result.predicted);
            assert_eq!(
                decoder.scratch.float_progress.dropped_log_mass.to_bits(),
                raw_mass.to_bits()
            );
            assert_eq!(
                decoder.decode_to_observables(&[]).unwrap(),
                result.predicted.to_u64().unwrap()
            );
            assert_eq!(
                decoder.scratch.float_progress.dropped_log_mass.to_bits(),
                raw_mass.to_bits()
            );
            predictions.push(result.predicted);
        }
        assert_eq!(predictions[0], predictions[1]);
    }

    #[test]
    fn resumable_dropped_mass_flag_controls_accumulation() {
        for dropped_mass in [false, true] {
            let mut decoder = TrellisDecoder::from_dem_str(
                "error(0.25) L0\nerror(0.2) L1",
                TrellisConfig {
                    dropped_mass,
                    k: 1,
                    ..TrellisConfig::default()
                },
            )
            .unwrap()
            .into_resumable()
            .unwrap();
            let mut progress = decoder.begin(&[]).unwrap();
            while !progress.ready_to_finish {
                progress = decoder.step(1).unwrap();
            }
            let super::TrellisDecodeAttempt::Success(result) = decoder.finish().unwrap() else {
                panic!("pruning must retain a path");
            };
            let progress = &decoder.decoder.scratch.float_progress;
            assert!(progress.dropped_states > 0);
            assert_eq!(result.dropped_states, progress.dropped_states);
            if dropped_mass {
                assert!(progress.dropped_log_mass.is_finite());
                assert_eq!(
                    result.dropped_log_mass.expect("enabled").to_bits(),
                    progress.dropped_log_mass.to_bits()
                );
            } else {
                assert_eq!(
                    progress.dropped_log_mass.to_bits(),
                    f64::NEG_INFINITY.to_bits()
                );
                assert_eq!(result.dropped_log_mass, None);
            }
        }
    }

    #[test]
    fn dropped_mass_flag_preserves_retained_results_and_errors() {
        use super::TrellisDecodeAttempt::{Error, NoPath, Success};
        let dem = SparseDem {
            mechanisms: vec![
                (0.2, vec![0, 1], vec![0]),
                (0.1, vec![0], vec![1]),
                (0.05, vec![1], vec![0]),
            ],
            detector_coords: BTreeMap::new(),
            num_detectors: 3,
            num_observables: 2,
        };
        let mut full = TrellisDecoder::from_sparse_dem(
            &dem,
            TrellisConfig {
                dropped_mass: true,
                k: 1,
                delta: 1.0,
                ..TrellisConfig::default()
            },
        )
        .unwrap();
        let mut config = full.model.config.clone();
        config.dropped_mass = false;
        let mut skipped = TrellisDecoder::from_sparse_dem(&dem, config).unwrap();
        let mut syndromes: Vec<Vec<u8>> = (0..8)
            .map(|value| (0..3).map(|bit| (value >> bit) & 1).collect())
            .collect();
        syndromes.extend([vec![], vec![0], vec![0, 0, 0, 0], vec![1, 0, 0]]);
        for syndrome in syndromes {
            match (
                full.decode_attempt(&syndrome),
                skipped.decode_attempt(&syndrome),
            ) {
                (Success(expected), Success(actual)) => {
                    assert_eq!(actual.dropped_log_mass, None);
                    assert!(expected.dropped_log_mass.is_some());
                    assert_retained_equal(&expected, &actual);
                }
                (
                    NoPath {
                        error: a,
                        transitions: at,
                        dropped_states: ad,
                        bp_seconds: ab,
                    },
                    NoPath {
                        error: b,
                        transitions: bt,
                        dropped_states: bd,
                        bp_seconds: bb,
                    },
                ) => {
                    assert_eq!(a.to_string(), b.to_string());
                    assert_eq!((at, ad, ab.to_bits()), (bt, bd, bb.to_bits()));
                }
                (Error(a), Error(b)) => assert_eq!(a.to_string(), b.to_string()),
                _ => panic!("flag-on and flag-off decoders disagree on failure provenance"),
            }
        }
    }

    #[test]
    fn expanded_records_preserve_scalar_order_mass_and_fallbacks() {
        let mut scratch = super::FrontierScratch::<f64>::default();
        // Reuse across the old/new arrival-bit boundary, both packed formats,
        // unsupported key shapes, a count fallback and a return to the old path.
        for count in [512_u32, 513, 1023, 1024, 1025, 64] {
            let arrival_bits = if count <= 512 { 9 } else { 10 };
            for width in [2, 3] {
                for wide in [false, true] {
                    for shape in 0..4 {
                        let stride = if wide { 7 } else { width };
                        let detector_words = stride - 1;
                        scratch.reset(
                            &vec![0; detector_words],
                            &[0],
                            &vec![u64::MAX; detector_words],
                            0.0,
                        );
                        let positions = if width == 2 {
                            [detector_words - 1, stride - 1, 0]
                        } else {
                            [detector_words - 1, 0, stride - 1]
                        };
                        for index in 0..count {
                            let logical = if width == 2 { 1 } else { 2 };
                            let mut key = [0_u64; 3];
                            if shape == 0 {
                                key[0] = 1 + u64::from(index % 7);
                                key[1] = 1 + u64::from((index / 7) % 5);
                                if width == 3 {
                                    key[2] = 1 + u64::from((index / 35) % 3);
                                }
                            } else {
                                key[0] = if width == 2 {
                                    u64::MAX - u64::from(index % 7)
                                } else if shape == 2 {
                                    1_u64 << (63 - arrival_bits)
                                } else {
                                    (1_u64 << (63 - arrival_bits)) - 1
                                };
                                if width == 3 {
                                    key[1] = u64::MAX - u64::from((index / 7) % 5);
                                }
                                key[logical] = if shape == 3 || (shape == 2 && width == 2) {
                                    2
                                } else {
                                    u64::from((index / 35) % 2)
                                };
                            }
                            let mut words = vec![0_u64; stride];
                            for slot in 0..width {
                                words[positions[slot]] = key[slot];
                            }
                            scratch.branches.words.extend_from_slice(&words);
                            scratch.branches.masses.push(match index % 4 {
                                0 => -1e-16,
                                1 => -80.0,
                                2 => -0.2,
                                _ => -5.0,
                            });
                        }
                        let mut oracle = scratch.clone();
                        oracle.merge_reference(super::logaddexp);
                        scratch.merge(super::logaddexp);
                        assert_eq!(scratch.indices, oracle.indices);
                        assert_eq!(scratch.parent.words, oracle.parent.words);
                        assert!(
                            scratch.parent.masses.iter().map(|x| x.to_bits()).eq(oracle
                                .parent
                                .masses
                                .iter()
                                .map(|x| x.to_bits()))
                        );
                        assert_eq!(scratch.merge_record_arrival_bits, arrival_bits);
                        assert_eq!(
                            scratch.use_narrow_merge_records,
                            count <= 1024 && shape == 0
                        );
                        assert_eq!(
                            scratch.use_compact_merge_records,
                            (count <= 1024 && shape <= 1) || scratch.use_generalized_merge_records
                        );
                        if count <= 1024 && shape <= 1 {
                            assert!(
                                !scratch.use_generalized_merge_records,
                                "existing packing keeps precedence"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn generalized_records_preserve_multibit_classes_at_u128_boundaries() {
        let mut scratch = super::FrontierScratch::<f64>::default();
        let cases = [
            (2, [32, 32, 0, 0]),
            (2, [64, 32, 0, 0]),
            (3, [43, 43, 32, 0]), //118 bits: fits ten arrival bits exactly.
            (3, [44, 43, 32, 0]), //119 bits: only the nine-bit path fits.
            (3, [45, 43, 32, 0]),
            (3, [64, 22, 32, 0]),
            (3, [64, 23, 32, 0]),
            (4, [22, 32, 32, 32]),
            (4, [23, 32, 32, 32]),
            (4, [24, 32, 32, 32]),
            (4, [40, 0, 40, 32]),
        ];
        for count in [0, 1, 63, 64, 511, 512, 513, 1023, 1024, 1025, 64] {
            for (width, spans) in cases {
                for wide in [false, true] {
                    for top_aligned in [false, true] {
                        let stride = if wide { 8 } else { width };
                        let detector_words = stride - 1;
                        scratch.reset(
                            &vec![0; detector_words],
                            &[0],
                            &vec![u64::MAX; detector_words],
                            0.0,
                        );
                        let positions = match width {
                            2 => [detector_words - 1, stride - 1, 0, 0],
                            3 => [detector_words - 1, 0, stride - 1, 0],
                            _ => [detector_words - 1, detector_words - 2, 0, stride - 1],
                        };
                        for index in 0..count {
                            let mut words = vec![0; stride];
                            for slot in 0..width {
                                let bits = spans[slot];
                                let mask = if bits == 64 {
                                    u64::MAX
                                } else {
                                    (1_u64 << bits) - 1
                                };
                                let shift = if top_aligned && bits != 0 {
                                    64 - bits
                                } else {
                                    0
                                };
                                words[positions[slot]] =
                                    (mask & !(((index / (slot + 1)) % 9) as u64)) << shift;
                            }
                            scratch.branches.words.extend_from_slice(&words);
                            scratch.branches.masses.push(match index % 4 {
                                0 => -0.0,
                                1 => -80.0,
                                2 => -0.2,
                                _ => -1e-10,
                            });
                        }
                        let mut oracle = scratch.clone();
                        oracle.merge_reference(super::logaddexp);
                        scratch.merge(super::logaddexp);
                        assert_eq!(scratch.indices, oracle.indices);
                        assert_eq!(scratch.parent.words, oracle.parent.words);
                        assert!(
                            scratch.parent.masses.iter().map(|v| v.to_bits()).eq(oracle
                                .parent
                                .masses
                                .iter()
                                .map(|v| v.to_bits()))
                        );
                        let arrival_bits = if count <= 512 { 9 } else { 10 };
                        assert_eq!(
                            scratch.use_generalized_merge_records,
                            (64..=1024).contains(&count)
                                && spans.iter().sum::<u32>() <= 128 - arrival_bits
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn generalized_records_reject_unsampled_overflow_and_unsupported_width() {
        let mut scratch = super::FrontierScratch::<f64>::default();
        for count in [512_u32, 513, 1024] {
            let high_width = if count <= 512 { 44 } else { 43 };
            for special in [0, 1, count - 1] {
                scratch.reset(&[0, 0], &[0], &[u64::MAX; 2], 0.0);
                for index in 0..count {
                    let logical =
                        u64::from(u32::MAX) | if index == special { 1_u64 << 32 } else { 0 };
                    scratch.branches.words.extend_from_slice(&[
                        (1_u64 << 43) - 1,
                        (1_u64 << high_width) - 1,
                        logical,
                    ]);
                    scratch.branches.masses.push(-f64::from(index) * 0.125);
                }
                let mut oracle = scratch.clone();
                oracle.merge_reference(super::logaddexp);
                scratch.merge(super::logaddexp);
                assert!(!scratch.use_generalized_merge_records);
                assert_eq!(scratch.indices, oracle.indices);
                assert_eq!(scratch.parent.words, oracle.parent.words);
                assert!(
                    scratch.parent.masses.iter().map(|v| v.to_bits()).eq(oracle
                        .parent
                        .masses
                        .iter()
                        .map(|v| v.to_bits()))
                );
            }
            // Five nonzero components remain on the generic complete-key path,
            // even when their small values would fit in a numeric record.
            scratch.reset(&[0; 4], &[0], &[u64::MAX; 4], 0.0);
            for index in 0..count {
                scratch
                    .branches
                    .words
                    .extend_from_slice(&[1, 1, 1, 1, 1 + u64::from(index % 17)]);
                scratch.branches.masses.push(-f64::from(index) * 0.25);
            }
            let mut oracle = scratch.clone();
            oracle.merge_reference(super::logaddexp);
            scratch.merge(super::logaddexp);
            assert!(!scratch.use_generalized_merge_records);
            assert_eq!(scratch.indices, oracle.indices);
            assert_eq!(scratch.parent.words, oracle.parent.words);
            assert!(
                scratch.parent.masses.iter().map(|v| v.to_bits()).eq(oracle
                    .parent
                    .masses
                    .iter()
                    .map(|v| v.to_bits()))
            );
        }
    }

    #[test]
    fn short_state_comparisons_match_generic_word_order() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(918_341);
        for detector_words in [0, 1, 2, 3, 12] {
            for logical_words in 0..=3 {
                let stride = detector_words + logical_words;
                for _ in 0..256 {
                    let left: Vec<u64> = (0..stride).map(|_| rng.random()).collect();
                    for first_changed in 0..=stride {
                        let mut right = left.clone();
                        for word in &mut right[first_changed..] {
                            *word = rng.random();
                        }
                        let expected = super::compare_words_as_unsigned(
                            &left[..detector_words],
                            &right[..detector_words],
                        )
                        .then_with(|| {
                            super::compare_words_as_unsigned(
                                &left[detector_words..],
                                &right[detector_words..],
                            )
                        });
                        assert_eq!(
                            super::compare_state_words(&left, &right, detector_words),
                            expected
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn retention_preserves_order_and_mass_bits() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(381_929);
        for stride in [0, 1, 2, 3, 13] {
            for count in [0, 1, 2, 64, 129] {
                for pattern in 0..4 {
                    let mut frontier = super::FrontierScratch::<f64> {
                        stride,
                        detector_words: stride,
                        ..Default::default()
                    };
                    let mut expected = super::StateBuffer::<f64>::default();
                    for index in 0..count {
                        frontier
                            .parent
                            .words
                            .extend((0..stride).map(|_| rng.random::<u64>()));
                        frontier.parent.masses.push(f64::from_bits(rng.random()));
                        let keep = match pattern {
                            0 => false,
                            1 => true,
                            2 => index % 2 == 0,
                            _ => rng.random_bool(0.5),
                        };
                        frontier.retained.push(keep);
                        if keep {
                            expected.copy_state(&frontier.parent, index, stride);
                        }
                    }
                    frontier.branches.words.resize(3 * stride, u64::MAX);
                    frontier.branches.masses.resize(3, -1.0);
                    frontier.retain();
                    assert_eq!(frontier.parent.words, expected.words);
                    assert_eq!(
                        frontier
                            .parent
                            .masses
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .masses
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>()
                    );
                    frontier.reset(&vec![0; stride], &[], &vec![0; stride], 0.0);
                    assert_eq!(frontier.parent.words, vec![0; stride]);
                    assert_eq!(frontier.parent.masses, vec![0.0]);
                }
            }
        }
    }

    #[test]
    fn narrow_records_preserve_order_and_mass_bits_across_fallbacks() {
        let mut scratch = super::FrontierScratch::<f64>::default();
        // Reuse the same scratch across narrow, overflow, invalid logical and
        // branch-count fallback paths, including duplicate full keys.
        for count in [0, 1, 63, 64, 65, 127, 128, 256, 511, 512, 513, 64] {
            for shape in [0, 1, 2, 0] {
                scratch.reset(&[0], &[0], &[u64::MAX], 0.0);
                for index in 0..count {
                    let high = match shape {
                        1 if index == count - 1 => 1_u64 << 54,
                        _ => (index as u64 % 17) | ((1_u64 << 54) - 32),
                    };
                    let logical = if shape == 2 && index == count - 1 {
                        2
                    } else {
                        (index as u64 / 17) % 2
                    };
                    scratch.branches.words.extend_from_slice(&[high, logical]);
                    scratch
                        .branches
                        .masses
                        .push(-(f64::from(u32::try_from(index % 19).unwrap())) * 0.25);
                }
                let mut oracle = scratch.clone();
                oracle.indices = (0..count).collect();
                oracle.indices.sort_unstable_by(|&left, &right| {
                    super::compare_state_words(
                        oracle.branches.key(left, oracle.stride),
                        oracle.branches.key(right, oracle.stride),
                        oracle.detector_words,
                    )
                    .then_with(|| left.cmp(&right))
                });
                oracle.parent.clear(oracle.stride);
                for &index in &oracle.indices {
                    let len = oracle.parent.masses.len();
                    if len > 0
                        && oracle.parent.key(len - 1, oracle.stride)
                            == oracle.branches.key(index, oracle.stride)
                    {
                        oracle.parent.masses[len - 1] = super::logaddexp(
                            oracle.parent.masses[len - 1],
                            oracle.branches.masses[index],
                        );
                    } else {
                        oracle
                            .parent
                            .copy_state(&oracle.branches, index, oracle.stride);
                    }
                }
                scratch.merge(super::logaddexp);
                assert_eq!(scratch.indices, oracle.indices);
                assert_eq!(scratch.parent.words, oracle.parent.words);
                assert_eq!(
                    scratch
                        .parent
                        .masses
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    oracle
                        .parent
                        .masses
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    scratch.use_narrow_merge_records,
                    (64..=512).contains(&count) && shape == 0
                );
            }
        }
    }

    #[test]
    fn trimmed_complete_keys_preserve_order_at_bit_and_count_boundaries() {
        let mut scratch = super::FrontierScratch::<f64>::default();
        for width in [2, 3] {
            for wide in [false, true] {
                let stride = if wide { 7 } else { width };
                for count in [0, 1, 63, 64, 65, 127, 511, 512, 513, 1023, 1024, 1025, 64] {
                    for spans in [
                        [0, 0, 0],
                        [1, 1, 1],
                        [27, 27, 1],
                        [28, 27, 1],
                        [54, 1, 0],
                        [55, 0, 0],
                        [56, 0, 0],
                        [64, 1, 1],
                        [0, 54, 1],
                        [54, 0, 1],
                        [1, 1, 1],
                    ] {
                        for top_aligned in [false, true] {
                            let detector_words = stride - 1;
                            scratch.reset(
                                &vec![0; detector_words],
                                &[0],
                                &vec![u64::MAX; detector_words],
                                0.0,
                            );
                            let positions = if width == 2 {
                                [detector_words - 1, stride - 1, 0]
                            } else {
                                [detector_words - 1, 0, stride - 1]
                            };
                            for index in 0..count {
                                let mut words = vec![0_u64; stride];
                                for slot in 0..width {
                                    let bits: u32 = spans[slot];
                                    let mask = if bits == 64 {
                                        u64::MAX
                                    } else {
                                        (1_u64 << bits) - 1
                                    };
                                    let shift = if top_aligned && bits > 0 {
                                        64 - bits
                                    } else {
                                        0
                                    };
                                    let value = mask & !((index / (1 + slot * 3)) as u64 % 11);
                                    words[positions[slot]] = value << shift;
                                }
                                scratch.branches.words.extend_from_slice(&words);
                                scratch
                                    .branches
                                    .masses
                                    .push(-(f64::from(u32::try_from(index % 19).unwrap())) * 0.25);
                            }
                            let mut oracle = scratch.clone();
                            oracle.indices = (0..count).collect();
                            oracle.indices.sort_unstable_by(|&a, &b| {
                                super::compare_state_words(
                                    oracle.branches.key(a, oracle.stride),
                                    oracle.branches.key(b, oracle.stride),
                                    oracle.detector_words,
                                )
                                .then_with(|| a.cmp(&b))
                            });
                            oracle.parent.clear(oracle.stride);
                            for &index in &oracle.indices {
                                let len = oracle.parent.masses.len();
                                if len > 0
                                    && oracle.parent.key(len - 1, oracle.stride)
                                        == oracle.branches.key(index, oracle.stride)
                                {
                                    oracle.parent.masses[len - 1] = super::logaddexp(
                                        oracle.parent.masses[len - 1],
                                        oracle.branches.masses[index],
                                    );
                                } else {
                                    oracle.parent.copy_state(
                                        &oracle.branches,
                                        index,
                                        oracle.stride,
                                    );
                                }
                            }
                            scratch.merge(super::logaddexp);
                            assert_eq!(scratch.indices, oracle.indices);
                            assert_eq!(scratch.parent.words, oracle.parent.words);
                            assert_eq!(
                                scratch
                                    .parent
                                    .masses
                                    .iter()
                                    .map(|x| x.to_bits())
                                    .collect::<Vec<_>>(),
                                oracle
                                    .parent
                                    .masses
                                    .iter()
                                    .map(|x| x.to_bits())
                                    .collect::<Vec<_>>()
                            );
                            let key_bits = if count <= 512 { 55 } else { 54 };
                            let expected = (64..=1024).contains(&count)
                                && (2..=3).contains(&scratch.merge_word_indices.len())
                                && spans[..width].iter().sum::<u32>() <= key_bits;
                            assert_eq!(scratch.use_narrow_merge_records, expected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sampled_and_unsampled_overflow_preserve_exact_merge_order() {
        let mut scratch = super::FrontierScratch::<f64>::default();
        for width in [2, 3] {
            for count in [64, 128, 512, 513, 1023, 1024, 1025] {
                for special in [0, 1, count / 3, count - 1] {
                    for high_bit in [52, 53, 54] {
                        let detector_words = width - 1;
                        scratch.reset(
                            &vec![0; detector_words],
                            &[0],
                            &vec![u64::MAX; detector_words],
                            0.0,
                        );
                        for index in 0..count {
                            let mut words = vec![0_u64; width];
                            words[detector_words - 1] = 1;
                            if index == special {
                                words[detector_words - 1] |= 1_u64 << high_bit;
                                words[width - 1] = 1;
                            }
                            scratch.branches.words.extend_from_slice(&words);
                            scratch
                                .branches
                                .masses
                                .push(-(f64::from(u32::try_from(index % 19).unwrap())) * 0.25);
                        }
                        let mut oracle = scratch.clone();
                        oracle.indices = (0..count).collect();
                        oracle.indices.sort_unstable_by(|&a, &b| {
                            super::compare_state_words(
                                oracle.branches.key(a, oracle.stride),
                                oracle.branches.key(b, oracle.stride),
                                oracle.detector_words,
                            )
                            .then_with(|| a.cmp(&b))
                        });
                        oracle.parent.clear(oracle.stride);
                        for &index in &oracle.indices {
                            let len = oracle.parent.masses.len();
                            if len > 0
                                && oracle.parent.key(len - 1, oracle.stride)
                                    == oracle.branches.key(index, oracle.stride)
                            {
                                oracle.parent.masses[len - 1] = super::logaddexp(
                                    oracle.parent.masses[len - 1],
                                    oracle.branches.masses[index],
                                );
                            } else {
                                oracle
                                    .parent
                                    .copy_state(&oracle.branches, index, oracle.stride);
                            }
                        }
                        scratch.merge(super::logaddexp);
                        assert_eq!(scratch.indices, oracle.indices);
                        assert_eq!(scratch.parent.words, oracle.parent.words);
                        assert_eq!(
                            scratch
                                .parent
                                .masses
                                .iter()
                                .map(|x| x.to_bits())
                                .collect::<Vec<_>>(),
                            oracle
                                .parent
                                .masses
                                .iter()
                                .map(|x| x.to_bits())
                                .collect::<Vec<_>>()
                        );
                        let key_bits = if count <= 512 { 55 } else { 54 };
                        assert_eq!(
                            scratch.use_narrow_merge_records,
                            count <= 1024 && high_bit + 2 <= key_bits
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn compact_branches_match_full_width_bit_for_bit() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(78123);
        for width in [0, 1, 2, 12] {
            for _ in 0..256 {
                let start = rng.random_range(0..=width);
                let end = rng.random_range(start..=width);
                let mut full_parent = vec![0_u64; width];
                for word in &mut full_parent[start..end] {
                    *word = rng.random();
                }
                let logical = [rng.random::<u64>(), rng.random::<u64>()];
                let toggle: Vec<u64> = (0..width).map(|_| rng.random()).collect();
                let close: Vec<u64> = (0..width)
                    .map(|_| {
                        if rng.random_bool(0.1) {
                            rng.random()
                        } else {
                            0
                        }
                    })
                    .collect();
                let active: Vec<u64> = close
                    .iter()
                    .map(|&mask| if rng.random_bool(0.5) { !mask } else { 0 })
                    .collect();
                let logical_toggle = vec![rng.random(), rng.random()];
                let plan =
                    super::CompactColumn::new((start, end - start), &active, &close, &toggle);
                let column = super::Column {
                    detector_toggle: toggle.clone(),
                    logical_toggle: logical_toggle.clone(),
                    close_mask: close.clone(),
                    has_closing_detectors: close.iter().any(|&mask| mask != 0),
                    active_mask: active.clone(),
                    suffix_compatibility: Vec::new(),
                    log_odds: 0.0,
                    log_one_minus_probability: 0.0,
                    log_odds_int: 0,
                    log_one_minus_probability_int: 0,
                    compact: plan,
                };
                for take in [false, true] {
                    for compatible in [false, true] {
                        let observed: Vec<u64> = (0..width)
                            .map(|i| {
                                if compatible {
                                    full_parent[i] ^ if take { toggle[i] } else { 0 }
                                } else {
                                    rng.random()
                                }
                            })
                            .collect();
                        let mut parent = full_parent[start..end].to_vec();
                        parent.extend(logical);
                        let mut expanded_parent = full_parent.clone();
                        expanded_parent.extend(logical);
                        let context = super::BranchContext {
                            detector_words: width,
                            has_closing_detectors: close.iter().any(|&x| x != 0),
                            close_mask: &close,
                            active_mask: &active,
                            observed: &observed,
                        };
                        let mut expected = super::StateBuffer::<f64>::default();
                        let mut actual = super::StateBuffer::<f64>::default();
                        let (mut expected_count, mut actual_count) = (0, 0);
                        context.emit(
                            &mut expected,
                            &expanded_parent,
                            take.then_some((&toggle[..], &logical_toggle[..])),
                            -0.5,
                            &mut expected_count,
                        );
                        column.emit_compact(
                            &mut actual,
                            &parent,
                            &observed,
                            take,
                            -0.5,
                            &mut actual_count,
                        );
                        assert_eq!(actual_count, expected_count);
                        assert_eq!(actual.masses, expected.masses);
                        if !actual.masses.is_empty() {
                            let mut expanded = vec![0; width];
                            let first = column.compact.first_word;
                            let count = column.compact.output.len();
                            expanded[first..first + count].copy_from_slice(&actual.words[..count]);
                            expanded.extend_from_slice(&actual.words[count..]);
                            assert_eq!(expanded, expected.words);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn branch_compatibility_precheck_matches_copy_then_check() {
        // Exhaust all two-bit parent, toggle, observed, and closing masks.
        // Keep previously emitted states to catch accidental truncation.
        for parent_bits in 0..4_u64 {
            for toggle_bits in 0..4_u64 {
                for observed in 0..4_u64 {
                    for closing in 0..4_u64 {
                        for take in [false, true] {
                            let parent = [parent_bits, 7];
                            let toggle = [toggle_bits];
                            let logical_toggle = [3];
                            let context = super::BranchContext {
                                detector_words: 1,
                                has_closing_detectors: closing != 0,
                                close_mask: &[closing],
                                active_mask: &[!closing],
                                observed: &[observed],
                            };
                            let mut actual = super::StateBuffer::<f64>::default();
                            actual.words.extend_from_slice(&[9, 11]);
                            actual.masses.push(-0.25);
                            let mut expected_words = actual.words.clone();
                            let mut expected_masses = actual.masses.clone();
                            let syndrome = parent_bits ^ if take { toggle_bits } else { 0 };
                            if (syndrome ^ observed) & closing == 0 {
                                expected_words.extend_from_slice(&[
                                    syndrome & !closing,
                                    7 ^ if take { 3 } else { 0 },
                                ]);
                                expected_masses.push(-0.5);
                            }
                            let mut transitions = 0;
                            context.emit(
                                &mut actual,
                                &parent,
                                take.then_some((&toggle[..], &logical_toggle[..])),
                                -0.5,
                                &mut transitions,
                            );
                            assert_eq!(transitions, 1);
                            assert_eq!(actual.words, expected_words);
                            assert_eq!(actual.masses, expected_masses);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn merge_order_matches_stable_sort_bit_for_bit() {
        use rand::{RngExt, SeedableRng};
        use rand_xoshiro::Xoshiro256PlusPlus;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(20_260_929);
        for detector_words in [0, 1, 6, 12] {
            for count in [0, 1, 8, 64, 256, 1024] {
                let stride = detector_words + 1;
                let mut frontier = super::FrontierScratch::<f64> {
                    detector_words,
                    stride,
                    ..Default::default()
                };
                for _ in 0..count {
                    // Duplicate keys exercise arrival-order-sensitive mass folds.
                    let key = rng.random_range(0..8_u64);
                    frontier.branches.words.extend(
                        (0..stride).map(|word| key.rotate_left(u32::try_from(word).unwrap())),
                    );
                    frontier
                        .branches
                        .masses
                        .push(-rng.random_range(0.0..1000.0));
                }
                let mut indices: Vec<_> = (0..count).collect();
                indices.sort_by(|&a, &b| {
                    super::compare_state_words(
                        frontier.branches.key(a, stride),
                        frontier.branches.key(b, stride),
                        detector_words,
                    )
                });
                let mut expected = super::StateBuffer::<f64>::default();
                for &index in &indices {
                    let length = expected.masses.len();
                    if length > 0
                        && expected.key(length - 1, stride) == frontier.branches.key(index, stride)
                    {
                        expected.masses[length - 1] =
                            logaddexp(expected.masses[length - 1], frontier.branches.masses[index]);
                    } else {
                        expected.copy_state(&frontier.branches, index, stride);
                    }
                }
                #[cfg(any(test, feature = "runtime-checks"))]
                let mut merge_reference = frontier.clone();
                frontier.merge(logaddexp);
                #[cfg(any(test, feature = "runtime-checks"))]
                {
                    merge_reference.merge_reference(logaddexp);
                    assert_eq!(
                        frontier.parent.words, merge_reference.parent.words,
                        "merged state keys"
                    );
                    assert!(
                        frontier
                            .parent
                            .masses
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(merge_reference.parent.masses.iter().map(|x| x.to_bits())),
                        "merged mass bits and fold order"
                    );
                }
                assert_eq!(frontier.indices, indices);
                assert_eq!(frontier.parent.words, expected.words);
                assert_eq!(
                    frontier
                        .parent
                        .masses
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .masses
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn detector_word_width_is_checked_before_allocation() {
        let largest_width = u32::MAX as usize * super::WORD_BITS;
        assert_eq!(
            super::checked_detector_words(largest_width).unwrap(),
            u32::MAX
        );
        let dem = SparseDem {
            mechanisms: Vec::new(),
            detector_coords: BTreeMap::new(),
            num_detectors: largest_width + 1,
            num_observables: 0,
        };
        assert!(matches!(
            TrellisDecoder::from_sparse_dem(&dem, TrellisConfig::default()),
            Err(super::DecoderError::InvalidConfiguration(_))
        ));
    }

    #[test]
    fn flat_merge_preserves_branch_arrival_fold_order() {
        let (first, second, third) = (-0.1, -0.2, -1.0);
        let expected = logaddexp(logaddexp(first, second), third);
        let right_associated = logaddexp(first, logaddexp(second, third));
        let reordered = logaddexp(logaddexp(first, third), second);
        assert_ne!(expected.to_bits(), right_associated.to_bits());
        assert_ne!(expected.to_bits(), reordered.to_bits());

        let mut frontier = super::FrontierScratch::<f64>::default();
        frontier.reset(&[0, 0], &[0], &[0, 0], 0.0);
        let context = super::BranchContext {
            detector_words: frontier.detector_words,
            has_closing_detectors: false,
            close_mask: &[0, 0],
            active_mask: &[u64::MAX, u64::MAX],
            observed: &[0, 0],
        };
        let mut transitions = 0;
        // Interleave other keys so sorting must move the colliding arrivals.
        // Detector words compare most-significant first, before logical words.
        for (key, mass) in [
            ([0, 1, 0], -4.0),
            ([1, 0, 1], first),
            ([1, 0, 0], -5.0),
            ([1, 0, 1], second),
            ([0, 1, 0], -6.0),
            ([1, 0, 1], third),
        ] {
            context.emit(&mut frontier.branches, &key, None, mass, &mut transitions);
        }
        frontier.merge(logaddexp);
        assert_eq!(transitions, 6);
        assert_eq!(frontier.parent.masses.len(), 3);
        assert_eq!(frontier.parent.words, [1, 0, 0, 1, 0, 1, 0, 1, 0]);
        assert_eq!(frontier.parent.masses[1].to_bits(), expected.to_bits());
        assert_ne!(
            frontier.parent.masses[1].to_bits(),
            right_associated.to_bits()
        );
        assert_ne!(frontier.parent.masses[1].to_bits(), reordered.to_bits());
    }

    #[test]
    fn merge_sort_matches_stable_full_key_order() {
        use rand::{RngExt, SeedableRng};
        use rand_xoshiro::Xoshiro256PlusPlus;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x534f_5254);
        let mut frontier = super::FrontierScratch::<f64>::default();
        for stride in [0, 1, 2, 3, 4, 5, 8, 16, 17, 33] {
            for detector_words in 0..=stride {
                for nonzero_words in [0, 1, 4, 5, stride] {
                    // Sparse keys zero every odd word in every branch, so wide keys
                    // drop words from the inline prefix and still keep more than four.
                    for (sparse, count) in [false, true]
                        .into_iter()
                        .flat_map(|sparse| [0, 1, 2, 31, 128].map(|count| (sparse, count)))
                    {
                        let detectors = vec![0; detector_words];
                        let logical = vec![0; stride - detector_words];
                        frontier.reset(&detectors, &logical, &detectors, 0.0);
                        let mut keys: Vec<Vec<u64>> = Vec::new();
                        for index in 0..count {
                            let key = if index % 3 == 2 {
                                // Equal full keys arrive separated by other keys.
                                keys[index - 2].clone()
                            } else if nonzero_words > 4 && stride > 4 && index % 4 == 0 {
                                // Equal inline prefixes must still compare the tail.
                                let mut key = vec![1; stride];
                                key[0] = rng.random();
                                key
                            } else {
                                (0..stride)
                                    .map(|word| {
                                        if word < nonzero_words {
                                            rng.random::<u64>()
                                        } else {
                                            0
                                        }
                                    })
                                    .collect()
                            };
                            let mut key = key;
                            if sparse {
                                key.iter_mut().skip(1).step_by(2).for_each(|word| *word = 0);
                            }
                            frontier.branches.words.extend_from_slice(&key);
                            frontier.branches.masses.push(rng.random_range(-100.0..0.0));
                            keys.push(key);
                        }
                        let mut expected: Vec<_> = (0..count).collect();
                        expected.sort_by(|&left, &right| {
                            super::compare_state_words(&keys[left], &keys[right], detector_words)
                        });
                        #[cfg(any(test, feature = "runtime-checks"))]
                        let mut merge_reference = frontier.clone();
                        frontier.merge(logaddexp);
                        #[cfg(any(test, feature = "runtime-checks"))]
                        {
                            merge_reference.merge_reference(logaddexp);
                            assert_eq!(
                                frontier.parent.words, merge_reference.parent.words,
                                "merged state keys"
                            );
                            assert!(
                                frontier
                                    .parent
                                    .masses
                                    .iter()
                                    .map(|x| x.to_bits())
                                    .eq(merge_reference.parent.masses.iter().map(|x| x.to_bits())),
                                "merged mass bits and fold order"
                            );
                        }
                        assert_eq!(frontier.indices, expected);
                        let mut merged_keys: Vec<Vec<u64>> = Vec::new();
                        let mut merged_masses = Vec::new();
                        for index in expected {
                            let mass = frontier.branches.masses[index];
                            if merged_keys.last() == Some(&keys[index]) {
                                let last = merged_masses.last_mut().unwrap();
                                *last = logaddexp(*last, mass);
                            } else {
                                merged_keys.push(keys[index].clone());
                                merged_masses.push(mass);
                            }
                        }
                        assert_eq!(frontier.parent.words, merged_keys.concat());
                        assert_eq!(
                            frontier
                                .parent
                                .masses
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            merged_masses
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn candidate_scores_match_scalar_suffix_folds() {
        use rand::{RngExt, SeedableRng};
        use rand_xoshiro::Xoshiro256PlusPlus;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5343_4f52_4553);
        for (num_detectors, window) in [(70, 0..70), (200, 70..190)] {
            let dem = SparseDem {
                mechanisms: (0..24)
                    .map(|_| {
                        (
                            rng.random_range(0.001..0.999),
                            window.clone().filter(|_| rng.random_bool(0.2)).collect(),
                            vec![0],
                        )
                    })
                    .collect(),
                detector_coords: BTreeMap::new(),
                num_detectors,
                num_observables: 1,
            };
            let decoder = TrellisDecoder::from_sparse_dem(
                &dem,
                TrellisConfig {
                    metric_mode: MetricMode::MaxLogInt,
                    ..TrellisConfig::default()
                },
            )
            .unwrap();
            let super::Kernel::Binary(columns) = &decoder.model.kernel else {
                panic!("binary DEM");
            };
            assert!(columns.last().unwrap().suffix_compatibility.is_empty());
            let mut float = super::FrontierScratch::<f64>::default();
            let mut integer = super::FrontierScratch::<i64>::default();
            let detector_words = super::words_for(num_detectors);
            let zeros = vec![0; detector_words];
            let mut nonzero_origins = 0;
            let mut nonzero_multiword_spans = 0;
            for column in columns {
                let rows = &column.suffix_compatibility;
                if let (Some(first), Some(last)) = (rows.first(), rows.last()) {
                    nonzero_origins += usize::from(first.word > 0);
                    nonzero_multiword_spans +=
                        usize::from(first.word > 0 && last.word > first.word);
                }
                for count in [1, 3, 16, 33] {
                    float.reset(&zeros, &[0], &zeros, 0.0);
                    float.branches.clear(float.stride);
                    // Include duplicate arrivals so the oracle sees a merged set.
                    for candidate in 0..count {
                        let mut key: Vec<_> = column
                            .active_mask
                            .iter()
                            .map(|mask| rng.random::<u64>() & mask)
                            .collect();
                        key.push(candidate);
                        float.branches.words.extend_from_slice(&key);
                        float.branches.masses.push(if candidate == 0 {
                            // Empty suffix sums must also preserve negative zero.
                            if count == 1 { -0.0 } else { 0.0 }
                        } else {
                            rng.random_range(-100.0..0.0)
                        });
                        if candidate != 0 {
                            float.branches.words.extend_from_slice(&key);
                            float.branches.masses.push(-200.0);
                        }
                        // Same scored detector state, distinct logical key and
                        // mass: suffix scores must still match the scalar oracle.
                        let mut alternative = key.clone();
                        alternative[detector_words] ^= 1_u64 << 63;
                        float.branches.words.extend_from_slice(&alternative);
                        float.branches.masses.push(-300.0);
                    }
                    float.merge(logaddexp);
                    assert!(float.parent.masses.contains(&0.0));
                    integer.reset(&zeros, &[0], &zeros, 0);
                    integer.parent.words.clone_from(&float.parent.words);
                    integer.parent.masses = float
                        .parent
                        .masses
                        .iter()
                        .map(|&mass| quantize_metric(mass, 1024))
                        .collect();
                    let compatibility = super::SuffixCompatibility {
                        incremental: false,
                        rows: &column.suffix_compatibility,
                        values: &decoder.model.suffix_values,
                    };
                    for _ in 0..4 {
                        let observed: Vec<u64> =
                            (0..detector_words).map(|_| rng.random()).collect();
                        for alpha in [0.0, 0.8, 1.0] {
                            super::score_candidates(&mut float, alpha, compatibility, &observed);
                            let first = compatibility
                                .rows
                                .first()
                                .map_or(0, |row| row.word as usize);
                            let end = compatibility
                                .rows
                                .last()
                                .map_or(0, |row| row.word as usize + 1);
                            let mut compact = super::FrontierScratch::<f64> {
                                detector_word_offset: first,
                                detector_words: end - first,
                                stride: end - first + 1,
                                ..Default::default()
                            };
                            for index in 0..float.parent.masses.len() {
                                let key = float.parent.key(index, float.stride);
                                compact.parent.words.extend_from_slice(&key[first..end]);
                                compact.parent.words.push(key[detector_words]);
                                compact.parent.masses.push(float.parent.masses[index]);
                            }
                            super::score_candidates(&mut compact, alpha, compatibility, &observed);
                            assert_eq!(
                                compact
                                    .scores
                                    .iter()
                                    .map(|x| x.to_bits())
                                    .collect::<Vec<_>>(),
                                float.scores.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                            );
                            for (index, &mass) in float.parent.masses.iter().enumerate() {
                                let expected = if alpha == 0.0 {
                                    mass
                                } else {
                                    mass + alpha
                                        * super::suffix_compatibility_score(
                                            &float.parent.key(index, float.stride)
                                                [..detector_words],
                                            &observed,
                                            compatibility,
                                        )
                                };
                                assert_eq!(float.scores[index].to_bits(), expected.to_bits());
                            }
                        }
                        for alpha in [0, 819, 1024] {
                            super::score_candidates_int(
                                &mut integer,
                                alpha,
                                1024,
                                compatibility,
                                &observed,
                            );
                            for (index, &mass) in integer.parent.masses.iter().enumerate() {
                                let expected = if alpha == 0 {
                                    mass
                                } else {
                                    super::score_int_metric(
                                        mass,
                                        super::suffix_compatibility_score_int(
                                            &integer.parent.key(index, integer.stride)
                                                [..detector_words],
                                            &observed,
                                            compatibility,
                                        ),
                                        alpha,
                                        1024,
                                    )
                                };
                                assert_eq!(integer.scores[index], expected);
                            }
                        }
                    }
                }
            }
            if window.start > 0 {
                assert!(
                    nonzero_origins > 0,
                    "windowed model must exercise nonzero origins"
                );
                assert!(
                    nonzero_multiword_spans > 0,
                    "windowed model must exercise nonzero multiword spans"
                );
            }
        }
    }

    #[test]
    fn suffix_epochs_match_direct_recomputation() {
        use rand::{RngExt, SeedableRng};
        use rand_xoshiro::Xoshiro256PlusPlus;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x4550_4f43_4853);
        // Cross a word boundary and include positive, negative, and zero moments.
        let dem = SparseDem {
            mechanisms: (0..96)
                .map(|column| {
                    let probability = if column % 11 == 0 {
                        0.5
                    } else {
                        rng.random_range(0.001..0.999)
                    };
                    let detectors = (0..70).filter(|_| rng.random_bool(0.12)).collect();
                    (probability, detectors, Vec::new())
                })
                .collect(),
            detector_coords: BTreeMap::new(),
            num_detectors: 70,
            num_observables: 0,
        };
        let prior_moments: Vec<f64> = dem
            .mechanisms
            .iter()
            .map(|(p, _, _)| 1.0 - 2.0 * p)
            .collect();
        for metric_mode in [MetricMode::default(), MetricMode::MaxLogInt] {
            let mut decoder = TrellisDecoder::from_sparse_dem(
                &dem,
                TrellisConfig {
                    k: 2,
                    bp_score_iterations: 5,
                    metric_mode,
                    ..TrellisConfig::default()
                },
            )
            .unwrap();
            let super::Kernel::Binary(columns) = &decoder.model.kernel else {
                panic!("binary DEM");
            };
            assert_eq!(
                decoder.model.suffix_epochs.len(),
                dem.num_detectors
                    + columns
                        .iter()
                        .map(|column| super::set_bits(&column.detector_toggle).count())
                        .sum::<usize>()
            );
            assert_direct_suffix_values(
                columns,
                &decoder.model.suffix_values,
                &prior_moments,
                dem.num_detectors,
            );
            let allocation = decoder
                .scratch
                .bp_score
                .as_ref()
                .unwrap()
                .suffix_values
                .probabilities
                .as_ptr();
            for _ in 0..4 {
                let observed = super::indices_to_words(
                    &(0..70).filter(|_| rng.random_bool(0.5)).collect::<Vec<_>>(),
                    decoder.model.detector_words,
                );
                assert!(
                    decoder
                        .model
                        .refresh_bp_suffix_values(&mut decoder.scratch, &observed)
                        .unwrap()
                        .is_some()
                );
                let bp = decoder.scratch.bp_score.as_ref().unwrap();
                assert_eq!(allocation, bp.suffix_values.probabilities.as_ptr());
                let moments: Vec<f64> = bp
                    .posterior
                    .iter()
                    .map(|&llr| 1.0 - 2.0 * bp_score_probability(llr))
                    .collect();
                let super::Kernel::Binary(columns) = &decoder.model.kernel else {
                    panic!("binary DEM");
                };
                assert_direct_suffix_values(
                    columns,
                    &bp.suffix_values,
                    &moments,
                    dem.num_detectors,
                );
            }
        }
    }

    /// Independent old per-(column, row) formula, retained only as a test oracle.
    fn assert_direct_suffix_values(
        columns: &[super::Column],
        values: &super::SuffixValues,
        moments: &[f64],
        num_detectors: usize,
    ) {
        let mut row_moments = vec![1.0; num_detectors];
        for (column, &moment) in columns.iter().zip(moments).rev() {
            let detectors: Vec<usize> = super::set_bits(&column.active_mask).collect();
            assert_eq!(column.suffix_compatibility.len(), detectors.len());
            for (reference, detector) in column.suffix_compatibility.iter().zip(detectors) {
                assert_eq!(reference.word as usize, detector / super::WORD_BITS);
                assert_eq!(usize::from(reference.bit), detector % super::WORD_BITS);
                let eta = row_moments[detector];
                let zero = libm::log(1.0_f64.midpoint(eta));
                let one = libm::log(1.0_f64.midpoint(-eta));
                let pair = &values.probabilities[reference.epoch as usize];
                assert_eq!(pair.zero.to_bits(), zero.to_bits());
                assert_eq!(pair.one.to_bits(), one.to_bits());
                if let Some(scale) = values.int_metric_scale {
                    assert_eq!(pair.zero_int, quantize_metric(zero, scale));
                    assert_eq!(pair.one_int, quantize_metric(one, scale));
                }
            }
            for detector in super::set_bits(&column.detector_toggle) {
                row_moments[detector] *= moment;
            }
        }
    }

    #[test]
    fn logaddexp_handles_negative_infinity_on_either_side() {
        assert_eq!(
            logaddexp(f64::NEG_INFINITY, -2.5).to_bits(),
            (-2.5_f64).to_bits()
        );
        assert_eq!(
            logaddexp(-2.5, f64::NEG_INFINITY).to_bits(),
            (-2.5_f64).to_bits()
        );
    }

    #[test]
    fn integer_metric_quantization_saturates_at_its_boundaries() {
        for non_finite in [f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(quantize_metric(non_finite, 1024), INT_METRIC_NEG_INF);
        }
        #[cfg(debug_assertions)]
        assert!(
            std::panic::catch_unwind(|| quantize_metric(f64::INFINITY, 1024)).is_err(),
            "positive infinity must trip the debug-only caller-contract assertion"
        );
        // Release builds compile the caller-contract assertion out; the
        // upstream-faithful fallback (saturate to the negative sentinel)
        // must hold there.
        #[cfg(not(debug_assertions))]
        assert_eq!(quantize_metric(f64::INFINITY, 1024), INT_METRIC_NEG_INF);
        assert_eq!(quantize_metric(f64::MIN, 1024), INT_METRIC_NEG_INF);
        assert_eq!(quantize_metric(f64::MAX, 1024), INT_METRIC_MAX);
        assert_eq!(quantize_metric(-3e18, 1), INT_METRIC_NEG_INF);
        // `INT_METRIC_NEG_INF + 1` rounds back to the same f64 as the sentinel,
        // so upstream's `+ 1` low-bound detail is inert in this f64 port.
        let just_inside_low = i64_to_f64(INT_METRIC_NEG_INF) + 1024.0;
        assert_eq!(
            quantize_metric(just_inside_low, 1),
            INT_METRIC_NEG_INF + 1024
        );
        assert_eq!(
            quantize_metric(i64_to_f64(INT_METRIC_MAX), 1),
            INT_METRIC_MAX
        );
        assert_eq!(quantize_metric(1.5 / 1024.0, 1024), 2);
        assert_eq!(quantize_metric(-1.5 / 1024.0, 1024), -2);
        // Unlike 1.5, 2.5 distinguishes half-away from ties-to-even.
        assert_eq!(quantize_metric(2.5 / 1024.0, 1024), 3);
        assert_eq!(quantize_metric(-2.5 / 1024.0, 1024), -3);
    }

    #[test]
    fn integer_fixed_multiply_fast_path_matches_general_rounding() {
        for value in [
            1,
            -1,
            1_025,
            -1_025,
            987_654_321,
            -987_654_321,
            INT_METRIC_NEG_INF,
        ] {
            for multiplier in [0, 1, 512, 800, 1024] {
                assert_eq!(
                    fixed_mul_round_fast(value, multiplier, 1024),
                    fixed_mul_round(value, multiplier, 1024)
                );
            }
        }
        assert_eq!(fixed_mul_round(1, 512, 1024), 1);
        assert_eq!(fixed_mul_round(-1, 512, 1024), -1);
        assert_eq!(fixed_mul_round_fast(1, 512, 1024), 1);
        assert_eq!(fixed_mul_round_fast(-1, 512, 1024), -1);
    }

    #[test]
    fn xor_probability_arithmetic_is_pinned() {
        let two_copies =
            merge_indistinguishable_columns(vec![(vec![1], vec![2], 0.3), (vec![1], vec![2], 0.3)]);
        // Exactly one of two p=0.3 variables fires with probability
        // 0.3*0.7 + 0.3*0.7 = 0.3*0.7*2 = 0.42.
        assert_eq!(two_copies.len(), 1);
        assert_eq!(two_copies[0].2.to_bits(), (0.3_f64 * 0.7 * 2.0).to_bits());

        let three_copies = merge_indistinguishable_columns(vec![
            (vec![1], vec![2], 0.5),
            (vec![1], vec![2], 0.5),
            (vec![1], vec![2], 0.5),
        ]);
        // XOR with a fair bit is fair. The first pair folds to 0.5, and
        // folding the third fair bit therefore remains exactly 0.5.
        assert_eq!(three_copies.len(), 1);
        assert_eq!(three_copies[0].2.to_bits(), 0.5_f64.to_bits());

        let dem = SparseDem {
            mechanisms: vec![
                (0.5, vec![0], vec![0]),
                (0.5, vec![0], vec![0]),
                (0.5, vec![0], vec![0]),
            ],
            detector_coords: BTreeMap::new(),
            num_detectors: 1,
            num_observables: 1,
        };
        let mut decoder = TrellisDecoder::from_sparse_dem(
            &dem,
            TrellisConfig {
                merge_indistinguishable: true,
                ..TrellisConfig::default()
            },
        )
        .unwrap();
        let result = decoder.decode(&[1]).unwrap();
        assert_eq!(result.processed_columns, 1);
        assert_eq!(result.log_evidence.to_bits(), libm::log(0.5).to_bits());
    }

    #[test]
    fn bp_score_probability_clamps_saturated_llrs() {
        assert_eq!(bp_score_probability(1_000.0).to_bits(), 1e-6_f64.to_bits());
        assert_eq!(
            bp_score_probability(-1_000.0).to_bits(),
            (1.0 - 1e-6_f64).to_bits()
        );
    }

    #[test]
    fn bp_enabled_decoders_do_not_share_state() {
        let dem = SparseDem {
            mechanisms: vec![
                (0.15, vec![0], vec![]),
                (0.15, vec![0, 1], vec![0]),
                (0.08, vec![1], vec![]),
            ],
            detector_coords: BTreeMap::new(),
            num_detectors: 2,
            num_observables: 1,
        };
        let config = TrellisConfig {
            k: 1,
            delta: f64::INFINITY,
            score_alpha: 0.8,
            column_order: None,
            merge_indistinguishable: false,
            bp_score_iterations: 5,
            metric_mode: MetricMode::default(),
            int_metric_scale: 1024,
            dropped_mass: false,
            incremental_score: false,
        };
        let first = TrellisDecoder::from_sparse_dem(&dem, config.clone()).unwrap();
        let second = TrellisDecoder::from_sparse_dem(&dem, config).unwrap();
        let (first_graph, first_scratch) = first.bp_state_addrs().unwrap();
        let (second_graph, second_scratch) = second.bp_state_addrs().unwrap();

        assert_ne!(first_graph, first_scratch);
        assert_ne!(first_graph, second_graph);
        assert_ne!(first_graph, second_scratch);
        assert_ne!(first_scratch, second_graph);
        assert_ne!(first_scratch, second_scratch);
        assert_ne!(second_graph, second_scratch);
    }
}

#[cfg(any(test, feature = "runtime-checks"))]
fn sort_equivalence_self_test() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        for count in [0, 1, 2, 63, 64, 65, 255, 256, 512] {
            for pattern in 0..5 {
                let mut actual = FrontierScratch::<f64> {
                    stride: 3,
                    detector_words: 2,
                    ..Default::default()
                };
                for index in 0..count {
                    let high = [0, (1u64 << 63) - 1, 1, 1][index % 4];
                    let low = [u64::MAX, 0, 1u64 << 63, (1u64 << 63) - 1][(index / 2) % 4];
                    let mut key = [low, high, (index % 2) as u64];
                    if pattern == 1 {
                        key = [7, 9, 1];
                    }
                    if pattern == 2 && index + 1 == count {
                        key[1] = 1u64 << 63;
                    }
                    if pattern == 3 && index + 1 == count {
                        key[2] = 2;
                    }
                    if pattern == 4 && index + 1 == count {
                        key = [u64::MAX; 3];
                    }
                    actual.branches.words.extend_from_slice(&key);
                    actual.branches.masses.push(0.0);
                }
                let mut expected = actual.clone();
                actual.sort_merge_indices_impl();
                expected.sort_merge_indices_reference();
                assert_eq!(
                    actual.indices, expected.indices,
                    "packed sort boundary ordering"
                );
            }
        }
        let mut seed = 0x7261_6e6b_736f_7274_u64;
        let mut random = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            seed
        };
        for stride in [0, 1, 2, 3, 4, 5, 13] {
            for detector_words in 0..=stride {
                for count in [0, 1, 2, 63, 256, 512] {
                    // All zero, one/two live words, wide random, and duplicate keys.
                    for pattern in 0..6 {
                        let mut actual = FrontierScratch::<f64> {
                            detector_words,
                            stride,
                            ..Default::default()
                        };
                        for index in 0..count {
                            for word in 0..stride {
                                actual.branches.words.push(match pattern {
                                    1 if word == stride / 2 => random(),
                                    2 if word == 0 || word == stride - 1 => random(),
                                    3 => random(),
                                    4 => ((index % 5) ^ word) as u64,
                                    5 if word < 3 => random(),
                                    _ => 0,
                                });
                            }
                            actual.branches.masses.push(0.0);
                        }
                        let mut expected = actual.clone();
                        actual.sort_merge_indices_impl();
                        expected.sort_merge_indices_reference();
                        assert_eq!(actual.indices, expected.indices, "synthetic merge ordering");
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod bulk_emission_tests {
    use super::*;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn paired_bulk_emission_matches_scalar_bits_order_and_growth() {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(160_016);
        for width in [0, 1, 2, 3, 12] {
            for logical_words in [0, 1, 3] {
                for trial in 0..64 {
                    let start = rng.random_range(0..=width);
                    let end = rng.random_range(start..=width);
                    let toggle: Vec<u64> = (0..width).map(|_| rng.random()).collect();
                    let close: Vec<u64> = (0..width)
                        .map(|_| if trial % 4 == 0 { 0 } else { rng.random() })
                        .collect();
                    // Every fourth trial has no closing detector, so both children
                    // are kept; half of those get arbitrary active bits.
                    let active: Vec<u64> = close
                        .iter()
                        .map(|&mask| {
                            if trial % 8 == 4 {
                                rng.random()
                            } else if rng.random_bool(0.5) {
                                !mask
                            } else {
                                0
                            }
                        })
                        .collect();
                    let column = Column {
                        compact: CompactColumn::new((start, end - start), &active, &close, &toggle),
                        detector_toggle: toggle.clone(),
                        logical_toggle: (0..logical_words).map(|_| rng.random()).collect(),
                        has_closing_detectors: close.iter().any(|&x| x != 0),
                        close_mask: close,
                        active_mask: active,
                        suffix_compatibility: Vec::new(),
                        log_odds: 0.0,
                        log_one_minus_probability: 0.0,
                        log_odds_int: 0,
                        log_one_minus_probability_int: 0,
                    };
                    let stride = column.compact.output.len() + logical_words;
                    let mut actual = StateBuffer::<f64>::default();
                    if trial % 2 == 0 {
                        actual.words.reserve(16 * stride);
                        actual.masses.reserve(16);
                    }
                    actual.words.extend(std::iter::repeat_n(0x1234, stride));
                    actual.masses.push(-0.0);
                    let mut expected = actual.clone();
                    let (mut actual_count, mut expected_count) = (17, 17);
                    for branch in 0..8 {
                        let mut full_parent = vec![0_u64; width];
                        for word in &mut full_parent[start..end] {
                            *word = rng.random();
                        }
                        let mut parent = full_parent[start..end].to_vec();
                        parent.extend((0..logical_words).map(|_| rng.random::<u64>()));
                        let observed: Vec<u64> = (0..width)
                            .map(|i| match branch % 3 {
                                0 => full_parent[i],
                                1 => full_parent[i] ^ toggle[i],
                                _ => rng.random(),
                            })
                            .collect();
                        let zero_mass = f64::from_bits(rng.random());
                        let one_mass = f64::from_bits(rng.random());
                        column.emit_compact_pair::<false>(
                            &mut actual,
                            &parent,
                            &observed,
                            zero_mass,
                            one_mass,
                            &mut actual_count,
                        );
                        column.emit_compact(
                            &mut expected,
                            &parent,
                            &observed,
                            false,
                            zero_mass,
                            &mut expected_count,
                        );
                        column.emit_compact(
                            &mut expected,
                            &parent,
                            &observed,
                            true,
                            one_mass,
                            &mut expected_count,
                        );
                        assert_eq!(actual.words, expected.words);
                        assert!(
                            actual
                                .masses
                                .iter()
                                .map(|x| x.to_bits())
                                .eq(expected.masses.iter().map(|x| x.to_bits()))
                        );
                        assert_eq!(actual_count, expected_count);
                        assert_eq!(actual.words.len(), actual.masses.len() * stride);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn compact_records_preserve_full_keys_arrival_and_mass_bits_at_boundaries() {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(200_020);
    assert_eq!(std::mem::size_of::<u128>(), 16);
    let mut packed_cases = 0;
    let mut fallback_cases = 0;
    for stride in [2, 3, 6] {
        let mut frontier = FrontierScratch::<f64> {
            stride,
            detector_words: stride - 1,
            ..Default::default()
        };
        // Reuse scratch across packed and fallback shapes, including a shorter
        // next column, to catch stale mode flags or partially built records.
        for count in [
            0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 511, 512, 513, 1023, 1024, 1025, 64, 128, 1,
        ] {
            for pattern in 0..7 {
                frontier.branches.words.clear();
                frontier.branches.masses.clear();
                let mut keys: Vec<Vec<u64>> = Vec::new();
                for index in 0..count {
                    let (mut low, mut high, mut logical) = (
                        rng.random::<u64>(),
                        rng.random::<u64>() & ((1u64 << 54) - 1),
                        rng.random::<u64>() & 1,
                    );
                    if pattern == 1 {
                        low = u64::MAX;
                        high = (1u64 << 54) - 1;
                        logical = 1;
                    }
                    if pattern == 2 {
                        low = 0;
                        high = 0;
                        logical = 0;
                    }
                    let mut key = vec![0; stride];
                    if stride == 2 {
                        key[0] = low;
                    } else {
                        key[usize::from(stride != 3)] = low;
                        key[stride - 2] = high;
                    }
                    key[stride - 1] = logical;
                    if index % 3 == 2 {
                        key = keys[index - 2].clone();
                    }
                    if pattern == 3 && index + 1 == count {
                        key[stride - 1] = 2;
                    }
                    if pattern == 4 && index + 1 == count && stride > 2 {
                        key[stride - 2] = 1u64 << 54;
                    }
                    if pattern == 5 && index == 0 && stride > 2 {
                        key[stride - 2] = u64::MAX;
                    }
                    if pattern == 6 && index + 1 == count {
                        key.fill(u64::MAX);
                    }
                    frontier.branches.words.extend_from_slice(&key);
                    frontier.branches.masses.push(if index % 7 == 0 {
                        -0.0
                    } else {
                        rng.random_range(-800.0..0.0)
                    });
                    keys.push(key);
                }
                let mut order: Vec<usize> = (0..count).collect();
                order.sort_by(|&a, &b| compare_state_words(&keys[a], &keys[b], stride - 1));
                let mut expected_keys: Vec<Vec<u64>> = Vec::new();
                let mut expected_masses: Vec<f64> = Vec::new();
                for &index in &order {
                    let mass = frontier.branches.masses[index];
                    if expected_keys.last() == Some(&keys[index]) {
                        let last = expected_masses.last_mut().unwrap();
                        *last = logaddexp(*last, mass);
                    } else {
                        expected_keys.push(keys[index].clone());
                        expected_masses.push(mass);
                    }
                }
                frontier.merge(logaddexp);
                assert_eq!(frontier.indices, order, "complete key and arrival order");
                assert_eq!(
                    frontier.parent.words,
                    expected_keys.into_iter().flatten().collect::<Vec<_>>()
                );
                assert!(
                    frontier
                        .parent
                        .masses
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(expected_masses.iter().map(|v| v.to_bits())),
                    "original left fold bits"
                );
                if !(64..=1024).contains(&count)
                    || pattern == 3
                    || pattern == 6
                    || (stride > 2 && (pattern == 4 || pattern == 5))
                {
                    assert!(
                        !frontier.use_compact_merge_records
                            || frontier.use_generalized_merge_records
                    );
                }
                if frontier.use_compact_merge_records {
                    packed_cases += 1;
                } else {
                    fallback_cases += 1;
                }
            }
        }
    }
    assert!(packed_cases > 20 && fallback_cases > 20);
}

#[cfg(test)]
mod closing_masks_tests;
