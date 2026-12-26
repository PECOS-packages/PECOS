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

//! Beam search with independent windows and a full residual pass.

use pecos_decoder_core::ObservableDecoder;
use pecos_decoder_core::correlated_decoder::EdgeTrackingDecoder;
use pecos_decoder_core::errors::{DecoderError, check_syndrome_length};
use pecos_decoder_core::window::{DemBoundaryKind, StructuredDem};

/// Configuration for the windowed decoder.
#[derive(Debug, Clone, Copy, Default)]
pub struct BeamWindowConfig {
    /// Commit rounds per window (step size). 0 = auto (code distance).
    pub step_size: usize,
    /// Buffer rounds on each side of the core. For positive-probability
    /// components at non-negative times, use at least `core_extend` plus the
    /// longest detector time span rounded up. No buffer is needed if that
    /// span is zero or one window covers the model with no further windows.
    /// Detector times must be finite. Negative times require phase 2, and
    /// a positive-probability component must not mix negative and non-negative times.
    /// Zero here means no buffer. The `beamsearch` spec resolves zero automatically.
    pub buffer_size: usize,
    /// Half-width of Type-2 seam windows in rounds. 0 = auto (step/2).
    pub seam_half_width: usize,
    /// Extend core by this many layers into the buffer on each side.
    /// Committed edges can touch the extended core, capturing more
    /// boundary corrections. 0 = strict core only (default).
    pub core_extend: usize,
    /// Maximum edge weight for Phase-1 commit. Only correction edges
    /// with weight below this are committed (high-confidence corrections).
    /// 0.0 = no threshold (commit all core edges, default).
    pub commit_weight_max: f64,
}

fn window_parameters(
    dem: &StructuredDem,
    config: &BeamWindowConfig,
) -> Result<(Vec<f64>, usize, usize, f64), DecoderError> {
    // Every edge-tracking window family and its residual/beam aggregation use
    // u64 observable masks internally. Reject a wider model before creating
    // any sub-decoder so no global observable bit can be truncated.
    dem.ensure_observables_fit_u64()?;
    let num_detectors = dem.num_detectors;
    let det_times = dem.detector_times();
    let max_time = det_times.iter().copied().fold(0.0f64, f64::max);

    let num_rounds = (max_time + 1.0) as usize;
    let num_stab = num_detectors
        .checked_div(num_rounds)
        .unwrap_or(num_detectors);
    let d_est = ((num_stab as f64).sqrt().ceil() as usize).max(3);
    let step_size = if config.step_size > 0 {
        config.step_size
    } else {
        d_est
    };
    let total_t = num_rounds as f64;

    Ok((det_times, num_detectors, step_size, total_t))
}

// A committed detector is in both core and window, at most min(X, B)
// beyond the core for extension X and buffer B. Containment needs
// B >= min(X, B) + span, automatic for zero span and otherwise met
// by B >= X + span. A single full window cannot cut non-negative times.
fn check_beam_buffer(
    dem: &StructuredDem,
    times: &[f64],
    step: usize,
    total: f64,
    config: &BeamWindowConfig,
    has_phase_two: bool,
) -> Result<(), DecoderError> {
    // Phase 1 starts at zero. Check even detectors absent from all components.
    for (d, &time) in times.iter().enumerate() {
        if !time.is_finite() {
            return Err(DecoderError::InvalidConfiguration(format!(
                "beamsearch detector D{d} has non-finite time {time}; detector times must be finite"
            )));
        }
        if !has_phase_two && time < 0.0 {
            return Err(DecoderError::InvalidConfiguration(format!(
                "beamsearch detector D{d} has negative time {time}; use phase 2 or non-negative detector times"
            )));
        }
    }
    let buffer = config.buffer_size;
    let extend = config.core_extend;
    let mut longest = 0.0_f64;
    let mut detectors = &[][..];
    for error in dem.errors.iter().filter(|error| error.probability > 0.0) {
        for part in &error.components {
            let mut first = f64::INFINITY;
            let mut last = f64::NEG_INFINITY;
            let mut negative = None;
            for &d in &part.detectors {
                let &t = times.get(d as usize).ok_or_else(|| {
                    DecoderError::InvalidConfiguration(format!("missing time for detector {d}"))
                })?;
                if t < 0.0 {
                    negative = Some((d, t));
                }
                first = first.min(t);
                last = last.max(t);
            }
            // No window reaches below zero, so a wholly negative component is never
            // committed. One that also reaches zero or later can be cut at zero.
            if let Some((d, t)) = negative {
                if last >= 0.0 {
                    return Err(DecoderError::InvalidConfiguration(format!(
                        "beamsearch buffer {buffer} cannot cover detector {d} at negative time {t}, which shares an error component with a detector at time {last}; no window extends below zero, so use non-negative detector times. A detector without a time coordinate has time 0"
                    )));
                }
                continue;
            }
            if last - first > longest {
                longest = last - first;
                detectors = &part.detectors;
            }
        }
    }
    // The loop still starts a tail window at step when step < total,
    // even if the first window already reaches the end.
    if longest == 0.0 || step as f64 >= total {
        return Ok(());
    }
    let minimum = (longest.ceil() as u128).saturating_add(extend as u128);
    if (buffer as u128) < minimum {
        let mut shown = detectors
            .iter()
            .take(5)
            .map(|&d| format!("D{d} at time {}", times[d as usize]))
            .collect::<Vec<_>>()
            .join(", ");
        if detectors.len() > 5 {
            shown.push_str(", ...");
        }
        let advice = if detectors.len() > 2 {
            ". Raising the buffer alone is insufficient: beamsearch phase 1 needs graphlike components; decompose this error with ^"
        } else {
            ""
        };
        return Err(DecoderError::InvalidConfiguration(format!(
            "beamsearch buffer {buffer} is too small for longest component span {longest} ({shown}) and core_extend {extend}; raise buffer to at least {minimum}. A detector without a time coordinate has time 0{advice}"
        )));
    }
    Ok(())
}

/// Extract a soft-boundary window from the shared structured DEM.
///
/// Detectors in `[t_start, t_end)` are included and remapped to local IDs.
/// Detectors outside the window are dropped from error mechanisms, creating
/// implicit boundary edges.
fn render_soft_window(
    dem: &StructuredDem,
    t_start: f64,
    t_end: f64,
) -> Result<(Vec<u32>, String), DecoderError> {
    let window = dem.window_by_time(t_start, t_end, DemBoundaryKind::Soft)?;
    Ok((window.local_to_global, window.model.to_dem_string()))
}

/// Configuration for the beam search windowed decoder.
#[derive(Debug, Clone, Copy)]
pub struct BeamSearchConfig {
    /// Windowed decoder parameters.
    pub window: BeamWindowConfig,
    /// Number of beam hypotheses (K). Must be at least 1. Default 5.
    pub beam_width: usize,
    /// Perturbation sigma for log-normal weight noise. Default 0.5.
    pub perturbation_sigma: f64,
    /// RNG seed for reproducibility.
    pub seed: u64,
}

impl Default for BeamSearchConfig {
    fn default() -> Self {
        Self {
            window: BeamWindowConfig::default(),
            beam_width: 5,
            perturbation_sigma: 0.5,
            seed: 42,
        }
    }
}

/// One beam hypothesis: accumulated state from windows processed so far.
struct Hypothesis {
    correction_effect: Vec<u8>,
    obs_mask: u64,
    total_weight: f64,
}

/// Per-window storage: K decoders (1 unperturbed + K-1 perturbed).
struct BeamWindow<D> {
    decoders: Vec<D>,
    parity_rules: pecos_decoder_core::feasibility::ParityRules,
    local_to_global: Vec<u32>,
    is_core: Vec<bool>,
    num_local: usize,
}

/// Beam search windowed decoder.
///
/// Each Phase-1 window uses the original syndrome and expands up to K
/// hypotheses with K decoders. The beam retains up to K candidates by total
/// correction weight. Surviving hypotheses vote on the final prediction
/// after an optional Phase-2 decode of each residual syndrome.
///
/// With Phase 2, a window commits nothing if its syndrome is outside the span
/// of its [`DemMatchingGraph`](pecos_decoder_core::DemMatchingGraph). This is
/// the graph used by [`UfDecoder`](crate::UfDecoder), the only Phase-1 decoder
/// built by the spec layer. Phase 2 decides feasibility on the residual
/// syndrome. Without Phase 2, any such window rejects the shot before decoding.
pub struct BeamSearchWindowedDecoder<D> {
    windows: Vec<BeamWindow<D>>,
    unflippable: Vec<usize>,
    num_detectors: usize,
    beam_width: usize,
    commit_weight_max: f64,
    residual_decoder: Option<Box<dyn ObservableDecoder>>,
    normalized_syndrome: Vec<u8>,
}

impl<D: EdgeTrackingDecoder> BeamSearchWindowedDecoder<D> {
    /// Create from a DEM string.
    ///
    /// `phase1_factory` builds the inner edge-tracking decoder from a sub-DEM.
    /// `phase2_factory` (optional) builds the full-graph residual decoder.
    ///
    /// # Errors
    ///
    /// Returns `DecoderError` if the DEM is outside
    /// [`StructuredDem::from_dem_str`]'s strict flattened grammar, the beam width
    /// is zero, the buffer is insufficient, a negative time lacks phase 2,
    /// or a factory fails.
    pub fn from_dem<F1, F2>(
        dem: &str,
        config: BeamSearchConfig,
        phase1_factory: F1,
        phase2_factory: Option<F2>,
    ) -> Result<Self, DecoderError>
    where
        F1: FnMut(&str) -> Result<D, DecoderError>,
        F2: FnMut(&str) -> Result<Box<dyn ObservableDecoder>, DecoderError>,
    {
        let dem = StructuredDem::from_dem_str(dem)?;
        let phase2_factory = phase2_factory
            .map(|mut factory| move |model: &StructuredDem| factory(&model.to_dem_string()));
        Self::from_structured_dem(&dem, config, phase1_factory, phase2_factory)
    }

    /// Create a beam-search decoder from an already parsed structured DEM.
    ///
    /// # Errors
    ///
    /// Returns `DecoderError` if the beam width is zero, the buffer is
    /// insufficient, any time is non-finite, a negative time lacks phase 2,
    /// the model is incompatible, or a factory fails.
    pub fn from_structured_dem<F1, F2>(
        dem: &StructuredDem,
        config: BeamSearchConfig,
        mut phase1_factory: F1,
        mut phase2_factory: Option<F2>,
    ) -> Result<Self, DecoderError>
    where
        F1: FnMut(&str) -> Result<D, DecoderError>,
        F2: FnMut(&StructuredDem) -> Result<Box<dyn ObservableDecoder>, DecoderError>,
    {
        let k = config.beam_width;
        if k == 0 {
            return Err(DecoderError::InvalidConfiguration(
                "beam_width must be at least 1, got 0".into(),
            ));
        }
        let (det_times, num_detectors, step_size, total_t) =
            window_parameters(dem, &config.window)?;
        check_beam_buffer(
            dem,
            &det_times,
            step_size,
            total_t,
            &config.window,
            phase2_factory.is_some(),
        )?;
        let buffer_size = config.window.buffer_size;

        let mut windows = Vec::new();
        let mut unflippable = Vec::new();
        let mut t_start = 0.0f64;

        while t_start < total_t {
            let is_last = t_start + 2.0 * step_size as f64 > total_t;
            let t_core_end = if is_last {
                total_t + 1.0
            } else {
                t_start + step_size as f64
            };
            let t_win_start = (t_start - buffer_size as f64).max(0.0);
            let t_win_end = if is_last {
                total_t + 1.0
            } else {
                t_core_end + buffer_size as f64
            };

            let (local_to_global, window_dem) = render_soft_window(dem, t_win_start, t_win_end)?;

            let graph = pecos_decoder_core::DemMatchingGraph::from_dem_str(&window_dem)?;
            let parity_rules = pecos_decoder_core::feasibility::ParityRules::new(
                local_to_global.len(),
                graph.edges.iter().map(|edge| {
                    std::iter::once(edge.node1 as usize).chain(edge.node2.map(|d| d as usize))
                }),
            );
            unflippable.extend(
                parity_rules
                    .untouched()
                    .iter()
                    .map(|&d| local_to_global[d] as usize),
            );
            let ext = config.window.core_extend as f64;
            let is_core: Vec<bool> = local_to_global
                .iter()
                .map(|&gid| {
                    let t = det_times[gid as usize];
                    t >= (t_start - ext) && t < (t_core_end + ext)
                })
                .collect();

            let num_local = local_to_global.len();
            if num_local > 0 {
                let mut decoders = Vec::with_capacity(k);

                // Decoder 0: unperturbed anchor
                decoders.push(phase1_factory(&window_dem)?);

                // Decoders 1..K-1: perturbed weights
                for member_idx in 1..k {
                    let mut rng = pecos_random::PecosRng::seed_from_u64(
                        config.seed.wrapping_add(member_idx as u64),
                    );
                    let mut next_f64 = || rng.next_f64();
                    let perturbed = pecos_decoder_core::perturbed::perturb_dem(
                        &window_dem,
                        config.perturbation_sigma,
                        &mut next_f64,
                    )?;
                    if let Ok(dec) = phase1_factory(&perturbed) {
                        decoders.push(dec);
                    }
                }

                windows.push(BeamWindow {
                    decoders,
                    parity_rules,
                    local_to_global,
                    is_core,
                    num_local,
                });
            }

            t_start += step_size as f64;
        }

        let residual_decoder = if let Some(ref mut f2) = phase2_factory {
            Some(f2(dem)?)
        } else {
            None
        };

        unflippable.sort_unstable();
        unflippable.dedup();
        Ok(Self {
            unflippable,
            windows,
            num_detectors,
            beam_width: k,
            commit_weight_max: config.window.commit_weight_max,
            residual_decoder,
            normalized_syndrome: vec![0; num_detectors],
        })
    }

    /// Number of windows.
    #[must_use]
    pub fn num_windows(&self) -> usize {
        self.windows.len()
    }
}

impl<D: EdgeTrackingDecoder> ObservableDecoder for BeamSearchWindowedDecoder<D> {
    fn num_detectors(&self) -> Option<usize> {
        Some(self.num_detectors)
    }

    /// # Errors
    /// Rejects a wrong syndrome length and propagates decoder errors.
    /// With Phase 2, skips any window whose syndrome fires a detector with
    /// no incident edge or violates a parity rule of its matching graph.
    /// Phase 2 decides feasibility on the residual syndrome and returns any
    /// error in its decoder family's own wording. Without Phase 2, either
    /// violation returns `InvalidSyndrome` naming global detectors before
    /// window dispatch.
    fn decode_obs(
        &mut self,
        syndrome: &[u8],
    ) -> Result<pecos_decoder_core::obs_mask::ObsMask, DecoderError> {
        check_syndrome_length(self.num_detectors, syndrome.len())?;
        if self.residual_decoder.is_none() {
            pecos_decoder_core::errors::check_unflippable_detectors(&self.unflippable, syndrome)?;
        }
        for (dst, &src) in self.normalized_syndrome.iter_mut().zip(syndrome) {
            *dst = u8::from(src != 0);
        }
        let syndrome = &self.normalized_syndrome;
        if self.residual_decoder.is_none() {
            for window in &self.windows {
                if let Some(mut violation) = window
                    .parity_rules
                    .check(|d| syndrome[window.local_to_global[d] as usize] != 0)
                {
                    for d in &mut violation.set_detectors {
                        *d = window.local_to_global[*d] as usize;
                    }
                    return Err(DecoderError::InvalidSyndrome(violation.message()));
                }
            }
        }
        let k = self.beam_width;
        let commit_weight_max = self.commit_weight_max;

        // Initialize beam with K identical empty hypotheses.
        let mut beam: Vec<Hypothesis> = (0..k)
            .map(|_| Hypothesis {
                correction_effect: vec![0u8; self.num_detectors],
                obs_mask: 0,
                total_weight: 0.0,
            })
            .collect();

        // Process each window: expand K hypotheses × K decoders → prune to K.
        for window in &mut self.windows {
            // Build window syndrome from the original (Phase-1 windows are
            // independent — correction_effect is only used for Phase-2 residual).
            let mut window_syn = vec![0u8; window.num_local];
            for (local_id, &global_id) in window.local_to_global.iter().enumerate() {
                window_syn[local_id] = syndrome[global_id as usize];
            }
            // The full residual model can include edges missing from this window.
            let rules = &window.parity_rules;
            let is_fired = |d: usize| window_syn[d] != 0;
            if self.residual_decoder.is_some()
                && (rules.untouched().iter().copied().any(is_fired)
                    || rules.check(is_fired).is_some())
            {
                continue;
            }

            let actual_k = window.decoders.len();
            let mut candidates: Vec<Hypothesis> = Vec::with_capacity(beam.len() * actual_k);
            for hyp in &beam {
                // Decode with each perturbed decoder.
                for decoder in &mut window.decoders {
                    let (_, matched_edges) = decoder.decode_with_matching(&window_syn)?;

                    let mut new_obs = hyp.obs_mask;
                    let mut new_correction = hyp.correction_effect.clone();
                    let mut new_weight = hyp.total_weight;
                    let boundary = window.num_local as u32;

                    for &edge_idx in &matched_edges {
                        let n1 = decoder.edge_node1(edge_idx);
                        let n2 = decoder.edge_node2(edge_idx);

                        let n1_core = n1 >= boundary
                            || ((n1 as usize) < window.is_core.len()
                                && window.is_core[n1 as usize]);
                        let n2_core = n2 >= boundary
                            || ((n2 as usize) < window.is_core.len()
                                && window.is_core[n2 as usize]);

                        let weight_ok = commit_weight_max <= 0.0
                            || decoder.edge_weight(edge_idx) <= commit_weight_max;

                        if n1_core && n2_core && weight_ok {
                            new_obs ^= decoder.edge_obs_mask(edge_idx);
                            new_weight += decoder.edge_weight(edge_idx);

                            if (n1 as usize) < window.num_local {
                                let gid = window.local_to_global[n1 as usize] as usize;
                                new_correction[gid] ^= 1;
                            }
                            if (n2 as usize) < window.num_local {
                                let gid = window.local_to_global[n2 as usize] as usize;
                                new_correction[gid] ^= 1;
                            }
                        }
                    }

                    candidates.push(Hypothesis {
                        correction_effect: new_correction,
                        obs_mask: new_obs,
                        total_weight: new_weight,
                    });
                }
            }

            // Prune: sort by total weight (lower = more likely), dedup, truncate.
            candidates.sort_by(|a, b| {
                a.total_weight
                    .partial_cmp(&b.total_weight)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            candidates.dedup_by(|a, b| a.correction_effect == b.correction_effect);
            candidates.truncate(k);
            beam = candidates;
        }

        debug_assert!(
            !beam.is_empty(),
            "beam_width >= 1 is checked at construction and every window keeps its anchor decoder"
        );

        // Collect final observable predictions from each hypothesis.
        let mut predictions: Vec<u64> = Vec::with_capacity(beam.len());
        if let Some(ref mut residual_dec) = self.residual_decoder {
            // Window pruning removes only adjacent duplicates, so a duplicate
            // separated by a different candidate can still reach phase 2. This
            // pass changes nothing after a decoded window; it only collapses the
            // K identical starting hypotheses when every window was skipped or
            // there were no windows.
            beam.dedup_by(|a, b| a.correction_effect == b.correction_effect);
            for hyp in &beam {
                let residual_syn: Vec<u8> = syndrome
                    .iter()
                    .zip(&hyp.correction_effect)
                    .map(|(&s, &c)| s ^ c)
                    .collect();
                let phase2_obs = residual_dec.decode_to_observables(&residual_syn)?;
                predictions.push(hyp.obs_mask ^ phase2_obs);
            }
        } else {
            for hyp in &beam {
                predictions.push(hyp.obs_mask);
            }
        }

        // Majority vote across hypotheses (per observable bit).
        let half = predictions.len() / 2;
        let mut result = 0u64;
        for bit in 0..64u32 {
            let mask = 1u64 << bit;
            let count = predictions.iter().filter(|&&p| p & mask != 0).count();
            if count > half {
                result |= mask;
            }
        }
        Ok(pecos_decoder_core::obs_mask::ObsMask::from_u64(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{UfDecoder, UfDecoderConfig};
    use pecos_decoder_core::obs_mask::ObsMask;
    use std::cell::RefCell;
    use std::rc::Rc;

    // D4 is local detector 2 in the second window. Only the zero-XOR line touches it.
    const TWO_WINDOWS: &str = "error(0.1) D0 D1 L0
                               error(0.1) D2 D3
                               error(0.1) D2 D3 ^ D3 D4 L1 ^ D2 D4
                               detector(0,0,0) D0
                               detector(1,0,0) D1
                               detector(0,0,1) D2
                               detector(1,0,1) D3
                               detector(2,0,1) D4";

    fn two_window_config() -> BeamSearchConfig {
        BeamSearchConfig {
            window: BeamWindowConfig {
                step_size: 1,
                buffer_size: 0,
                commit_weight_max: 0.0,
                ..BeamWindowConfig::default()
            },
            ..BeamSearchConfig::default()
        }
    }

    type Residuals = Rc<RefCell<Vec<Vec<u8>>>>;

    struct RecordingDecoder(Residuals);

    impl ObservableDecoder for RecordingDecoder {
        fn decode_obs(&mut self, syndrome: &[u8]) -> Result<ObsMask, DecoderError> {
            self.0.borrow_mut().push(syndrome.to_vec());
            Ok(ObsMask::from_u64(2))
        }
    }

    fn recording_beam(
        dem: &str,
        config: BeamSearchConfig,
        residuals: &Residuals,
    ) -> BeamSearchWindowedDecoder<UfDecoder> {
        let phase2 = |_: &str| -> Result<Box<dyn ObservableDecoder>, DecoderError> {
            Ok(Box::new(RecordingDecoder(Rc::clone(residuals))))
        };
        BeamSearchWindowedDecoder::from_dem(
            dem,
            config,
            |text| UfDecoder::from_dem(text, UfDecoderConfig::windowed()),
            Some(phase2),
        )
        .unwrap()
    }

    #[test]
    fn beam_skips_only_the_window_with_an_unflippable_firing() {
        let residuals = Residuals::default();
        let mut decoder = recording_beam(TWO_WINDOWS, two_window_config(), &residuals);
        assert_eq!(decoder.num_windows(), 2);
        let mask = decoder.decode_to_observables(&[1, 1, 0, 1, 1]).unwrap();
        assert_eq!(*residuals.borrow(), [[0, 0, 0, 1, 1]]);
        assert_eq!(mask, 3);

        // With D4 quiet the same window commits D2-D3.
        decoder.decode_obs(&[0, 0, 1, 1, 0]).unwrap();
        assert_eq!(*residuals.borrow(), [[0, 0, 0, 1, 1], [0; 5]]);
    }

    #[test]
    fn beam_commits_after_skipping_the_first_window() {
        let dem = "error(0.1) D1 D2
                   error(0.1) D1 D2 ^ D2 D0 L1 ^ D1 D0
                   error(0.1) D3 D4 L0
                   detector(0,0,0) D0
                   detector(1,0,0) D1
                   detector(2,0,0) D2
                   detector(0,0,1) D3
                   detector(1,0,1) D4";
        let residuals = Residuals::default();
        let mut decoder = recording_beam(dem, two_window_config(), &residuals);
        assert_eq!(decoder.num_windows(), 2);
        let mask = decoder.decode_to_observables(&[1, 1, 0, 1, 1]).unwrap();
        assert_eq!(*residuals.borrow(), [[1, 1, 0, 0, 0]]);
        assert_eq!(mask, 3);
    }

    // The first window maps D2 and D3 to local detectors 0 and 1. Its matching
    // graph drops the zero-prior boundary edge, leaving an even-parity pair.
    const PARITY_WINDOWS: &str = "error(0.1) D2 D3
                                  error(0) D2 L1
                                  error(0.1) D0 D1 L0
                                  detector(0,0,0) D2
                                  detector(1,0,0) D3
                                  detector(0,0,1) D0
                                  detector(1,0,1) D1";
    const PARITY_SHOT: [u8; 4] = [1, 1, 2, 0];

    #[test]
    fn beam_skips_only_the_window_with_a_parity_violation() {
        let residuals = Residuals::default();
        let mut decoder = recording_beam(PARITY_WINDOWS, two_window_config(), &residuals);
        assert_eq!(decoder.num_windows(), 2);
        let mask = decoder.decode_to_observables(&PARITY_SHOT).unwrap();
        assert_eq!(*residuals.borrow(), [[0, 0, 1, 0]]);
        assert_eq!(mask, 3);
    }

    #[test]
    fn beam_without_phase2_reports_parity_in_global_indices() {
        let mut decoder = BeamSearchWindowedDecoder::from_dem(
            PARITY_WINDOWS,
            two_window_config(),
            |text| UfDecoder::from_dem(text, UfDecoderConfig::windowed()),
            None::<fn(&str) -> Result<Box<dyn ObservableDecoder>, DecoderError>>,
        )
        .unwrap();
        let error = decoder.decode_obs(&PARITY_SHOT).unwrap_err();
        assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
        assert!(error.to_string().contains("detector 2 is set"), "{error}");
        assert!(
            error.to_string().contains("must have even parity"),
            "{error}"
        );
    }

    #[test]
    fn beam_calls_phase2_once_when_all_windows_are_skipped() {
        let dem = "error(0.1) D0 L0
                   error(0.1) D2 L1
                   detector(0,0,0) D0
                   detector(1,0,0) D1
                   detector(0,0,1) D2
                   detector(1,0,1) D3";
        let residuals = Residuals::default();
        let mut decoder = recording_beam(dem, two_window_config(), &residuals);
        assert_eq!(decoder.num_windows(), 2);
        let syndrome = [0, 1, 0, 1];
        let mask = decoder.decode_to_observables(&syndrome).unwrap();
        assert_eq!(*residuals.borrow(), [syndrome]);
        assert_eq!(mask, 2);
    }

    #[test]
    fn beam_preserves_distinct_hypotheses_for_phase2_vote() {
        let dem = "error(0.1) D0 L0
                   error(0.1) D1 L1
                   detector(0,0,0) D0
                   detector(1,0,0) D1";
        // Both anchor weights are ln(9) = 2.197. With this seed the perturbed
        // weights (D0, D1) are (1.887, 2.514) for member 1 and (2.697, 1.381)
        // for member 2, so each moves a different edge above the commit
        // threshold. A change to the PecosRng stream changes these weights.
        let config = BeamSearchConfig {
            window: BeamWindowConfig {
                step_size: 1,
                commit_weight_max: 2.25,
                ..BeamWindowConfig::default()
            },
            beam_width: 3,
            perturbation_sigma: 0.25,
            seed: 50,
        };
        let residuals = Residuals::default();
        let mut decoder = recording_beam(dem, config, &residuals);
        assert_eq!(decoder.num_windows(), 1);
        let mask = decoder.decode_to_observables(&[1, 1]).unwrap();
        // In weight order the members commit D1, D0, then both. XOR with the
        // recording decoder's mask 2 gives votes 0, 3 and 1.
        assert_eq!(*residuals.borrow(), [[1, 0], [0, 1], [0, 0]], "mask {mask}");
        assert_eq!(mask, 1);
    }

    #[test]
    fn beam_without_phase2_rejects_global_detector() {
        let mut decoder = BeamSearchWindowedDecoder::from_dem(
            TWO_WINDOWS,
            two_window_config(),
            |text| UfDecoder::from_dem(text, UfDecoderConfig::windowed()),
            None::<fn(&str) -> Result<Box<dyn ObservableDecoder>, DecoderError>>,
        )
        .unwrap();
        assert_eq!(decoder.num_windows(), 2);
        let error = decoder.decode_obs(&[1, 1, 0, 1, 1]).unwrap_err();
        assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
        assert!(error.to_string().contains("detector 4 fired"), "{error}");
    }

    #[test]
    fn beam_rejects_zero_width() {
        let config = BeamSearchConfig {
            beam_width: 0,
            ..two_window_config()
        };
        let result = BeamSearchWindowedDecoder::from_dem(
            TWO_WINDOWS,
            config,
            |text| UfDecoder::from_dem(text, UfDecoderConfig::windowed()),
            None::<fn(&str) -> Result<Box<dyn ObservableDecoder>, DecoderError>>,
        );
        assert!(matches!(
            result,
            Err(DecoderError::InvalidConfiguration(message))
                if message.contains("beam_width")
                    && message.contains('0')
                    && message.contains("at least 1")
        ));
    }

    fn full_uf(text: &str) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
        Ok(Box::new(UfDecoder::from_dem(
            text,
            UfDecoderConfig::fast(),
        )?))
    }

    #[test]
    fn beam_negative_times_require_phase_two() {
        let dem = "error(0.1) D0 L0
                   error(0.1) D1
                   detector(0,0,-1) D0
                   detector(0,0,0) D1
                   detector(0,0,-1) D2";
        let factory = |text: &str| UfDecoder::from_dem(text, UfDecoderConfig::windowed());
        let mut decoder =
            BeamSearchWindowedDecoder::from_dem(dem, two_window_config(), factory, Some(full_uf))
                .unwrap();
        assert_eq!(decoder.decode_to_observables(&[1, 0, 0]).unwrap(), 1);
        assert!(matches!(
            decoder.decode_obs(&[0, 0, 1]),
            Err(DecoderError::InvalidSyndrome(_))
        ));

        // Also reject a negative detector absent from every mechanism.
        for (text, id) in [(dem, "D0"), ("error(0.1) D0\ndetector(0,0,-1) D1", "D1")] {
            let result = BeamSearchWindowedDecoder::from_dem(
                text,
                two_window_config(),
                factory,
                None::<fn(&str) -> Result<Box<dyn ObservableDecoder>, DecoderError>>,
            );
            let Err(DecoderError::InvalidConfiguration(message)) = result else {
                panic!("negative detector {id} must require phase 2");
            };
            for part in [id, "negative time -1", "phase 2", "non-negative"] {
                assert!(message.contains(part), "{message}");
            }
        }
    }

    #[test]
    fn beam_ignores_wholly_negative_span_with_phase_two() {
        let dem = "error(0.1) D0 D1 L0
                   error(0.1) D2
                   error(0.1) D3
                   detector(0,0,-2) D0
                   detector(0,0,-1) D1
                   detector(0,0,1) D3";
        let mut decoder = BeamSearchWindowedDecoder::from_dem(
            dem,
            two_window_config(),
            |text| UfDecoder::from_dem(text, UfDecoderConfig::windowed()),
            Some(full_uf),
        )
        .unwrap();
        assert_eq!(decoder.num_windows(), 2);
        assert_eq!(decoder.decode_to_observables(&[1, 1, 0, 0]).unwrap(), 1);
    }

    #[test]
    fn beam_rejects_nonfinite_detector_times() {
        let mut dem = StructuredDem::from_dem_str("error(0.1) D0\ndetector D1").unwrap();
        for time in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            dem.detector_coords[1] = Some(vec![0.0, 0.0, time]);
            let result = BeamSearchWindowedDecoder::<UfDecoder>::from_structured_dem(
                &dem,
                two_window_config(),
                |_| panic!("non-finite time {time} reached phase 1"),
                Some(|m: &StructuredDem| full_uf(&m.to_dem_string())),
            );
            assert!(
                matches!(result, Err(DecoderError::InvalidConfiguration(message))
                if message.contains("D1") && message.contains("finite"))
            );
        }
    }

    #[test]
    fn beam_buffer_names_hyperedge_decomposition() {
        let dem = "error(0.1) D0 D1 D2\ndetector(0,0,2) D2";
        let result = BeamSearchWindowedDecoder::from_dem(
            dem,
            two_window_config(),
            |text| UfDecoder::from_dem(text, UfDecoderConfig::windowed()),
            Some(full_uf),
        );
        let Err(DecoderError::InvalidConfiguration(message)) = result else {
            panic!("expected a buffer refusal");
        };
        for part in ["raise buffer to at least 2", "phase 1", "graphlike", "^"] {
            assert!(message.contains(part), "{message}");
        }
    }

    #[test]
    fn beamsearch_accepts_components_that_coincide_after_projection() {
        use std::fmt::Write;
        let mut dem = String::from("error(0.1) D5 D7 L0 ^ D5 D8\n");
        for d in 0..9 {
            writeln!(dem, "error(0.01) D{d}\ndetector(0,0,{d}) D{d}").unwrap();
        }
        let mut config = two_window_config();
        config.window.step_size = 3;
        config.window.buffer_size = 3;
        let mut first_window = true;
        let mut decoder = BeamSearchWindowedDecoder::from_dem(
            &dem,
            config,
            |text| {
                if first_window {
                    // [0, 6) keeps D5 from both components, and L0 from just one.
                    let window = StructuredDem::from_dem_str(text)?;
                    assert_eq!(window.num_detectors, 6);
                    let parts = &window.errors[0].components;
                    assert_eq!(parts.len(), 2);
                    assert!(parts.iter().all(|part| part.detectors == [5]));
                    assert_eq!(
                        parts
                            .iter()
                            .flat_map(|part| &part.observables)
                            .copied()
                            .collect::<Vec<_>>(),
                        [0]
                    );
                    first_window = false;
                }
                UfDecoder::from_dem(text, UfDecoderConfig::windowed())
            },
            Some(full_uf),
        )
        .unwrap();
        assert!(!first_window);
        let mut reference = full_uf(&dem).unwrap();
        for bits in 0_u16..512 {
            let syndrome: [u8; 9] = std::array::from_fn(|bit| u8::from(bits & (1 << bit) != 0));
            assert_eq!(
                decoder.decode_to_observables(&syndrome).unwrap(),
                reference.decode_to_observables(&syndrome).unwrap(),
                "syndrome {syndrome:?}"
            );
        }
    }

    #[test]
    fn beam_buffer_tracks_fractional_boundaries_and_extended_cores() {
        let build = |dem: &str, step_size, buffer_size, core_extend| {
            let config = BeamSearchConfig {
                window: BeamWindowConfig {
                    step_size,
                    buffer_size,
                    core_extend,
                    ..Default::default()
                },
                ..Default::default()
            };
            BeamSearchWindowedDecoder::from_dem(
                dem,
                config,
                |text| UfDecoder::from_dem(text, UfDecoderConfig::windowed()),
                None::<fn(&str) -> Result<Box<dyn ObservableDecoder>, DecoderError>>,
            )
        };
        let pair = "error(0.1) D0 D1\ndetector(0,0,1.75) D0\ndetector(0,0,4.5) D1";
        assert_eq!(build(pair, 5, 0, 2).unwrap().num_windows(), 1);
        // Step 3 also reaches the end, but a second window can cut off D0.
        assert_eq!(build(pair, 3, 3, 0).unwrap().num_windows(), 2);
        assert!(matches!(
            build(pair, 3, 0, 0),
            Err(DecoderError::InvalidConfiguration(_))
        ));
        let simultaneous = "error(0.1) D0 D1\nerror(0.1) D2\ndetector(0,0,1) D2";
        assert_eq!(build(simultaneous, 1, 0, 2).unwrap().num_windows(), 2);

        let fractional =
            "error(0.1) D0 D1\ndetector(0,0,1.75) D0\ndetector(0,0,4.5) D1\ndetector(0,0,5) D2";
        // Even a pair wholly inside one core needs a buffer covering its span.
        let aligned = "error(0.1) D0 D1\ndetector(0,0,2) D0\ndetector(0,0,3) D1";
        for (dem, step, span, rounded) in [(fractional, 3, 2.75, 3), (aligned, 2, 1.0, 1)] {
            for extend in [0, 2] {
                let minimum = rounded + extend;
                let error = build(dem, step, minimum - 1, extend).err().unwrap();
                let message = error.to_string();
                assert!(matches!(error, DecoderError::InvalidConfiguration(_)));
                assert!(
                    message.contains(&format!("component span {span}")),
                    "{message}"
                );
                assert!(
                    message.contains(&format!("core_extend {extend}")),
                    "{message}"
                );
                assert!(
                    message.contains(&format!("raise buffer to at least {minimum}")),
                    "{message}"
                );
                assert!(build(dem, step, minimum, extend).is_ok());
            }
        }
        // Measure each component separately, even when their joint effect cancels.
        let split = "error(0.1) D0 ^ D1\ndetector(0,0,1) D1";
        assert!(build(split, 1, 0, 0).is_ok());
        let cancelled = "error(0.1) D0 D1 ^ D0 ^ D1\ndetector(0,0,1) D1";
        assert!(matches!(
            build(cancelled, 1, 0, 0),
            Err(DecoderError::InvalidConfiguration(_))
        ));
        let with_phase_two = |text: &str, buffer_size| {
            let mut config = two_window_config();
            config.window.buffer_size = buffer_size;
            BeamSearchWindowedDecoder::from_dem(
                text,
                config,
                |window| UfDecoder::from_dem(window, UfDecoderConfig::windowed()),
                Some(full_uf),
            )
        };
        let negative = "error(0.1) D0 D1\ndetector(0,0,-0.5) D0";
        assert!(matches!(
            with_phase_two(negative, 10),
            Err(DecoderError::InvalidConfiguration(message))
                if message.contains("buffer 10") && message.contains("negative time -0.5")
        ));
        // A wholly negative component is never inside a window, so it cannot be cut.
        let separate = "error(0.1) D0\nerror(0.1) D1\ndetector(0,0,-1) D0\ndetector(0,0,0) D1";
        assert!(with_phase_two(separate, 0).is_ok());
    }

    #[test]
    fn beam_buffer_ignores_zero_priors() {
        let dem = "error(0) D0 D1
                   error(0.1) D0 L0
                   error(0.1) D1 L1
                   detector(0,0,1) D1";
        let residuals = Residuals::default();
        let mut decoder = recording_beam(dem, two_window_config(), &residuals);
        assert_eq!(decoder.decode_to_observables(&[1, 1]).unwrap(), 1);
        assert_eq!(*residuals.borrow(), [[0, 0]]);
    }

    #[test]
    fn beamsearch_requires_complete_committed_components() {
        // The split mechanism carries the only observable, so a wrong projection
        // of it shows up in the predictions rather than only in construction.
        let dem = "error(0.1) D0 D2 L0 ^ D0 D3\nerror(0.01) D0\nerror(0.01) D1\nerror(0.01) D2\nerror(0.01) D3\ndetector(0,0,0) D0\ndetector(0,0,1) D1\ndetector(0,0,2) D2\ndetector(0,0,3) D3";
        for buffer_size in [0, 1, 2, 3] {
            let config = BeamSearchConfig {
                window: BeamWindowConfig {
                    step_size: 1,
                    buffer_size,
                    ..BeamWindowConfig::default()
                },
                ..BeamSearchConfig::default()
            };
            let factory = |text: &str| UfDecoder::from_dem(text, UfDecoderConfig::windowed());
            let result = BeamSearchWindowedDecoder::from_dem(dem, config, factory, Some(full_uf));
            if buffer_size < 3 {
                assert!(
                    matches!(result, Err(DecoderError::InvalidConfiguration(message))
                    if message.contains("raise buffer to at least 3"))
                );
                continue;
            }
            let mut decoder = result.unwrap();
            let mut reference = UfDecoder::from_dem(dem, UfDecoderConfig::fast()).unwrap();
            for bits in 0_u8..16 {
                let syndrome: Vec<_> = (0..4).map(|bit| (bits >> bit) & 1).collect();
                let predicted = decoder.decode_to_observables(&syndrome).unwrap();
                assert_eq!(
                    predicted,
                    reference.decode_to_observables(&syndrome).unwrap(),
                    "syndrome {syndrome:?}"
                );
            }
        }
    }

    #[test]
    fn beamsearch_rejects_wrong_lengths() {
        let dem = "error(0.1) D0 D1 L0\nerror(0.1) D0\nerror(0.1) D1\nerror(0.1) D2\ndetector(0,0,0) D0\ndetector(0,0,1) D1\ndetector(0,0,2) D2";
        let config = BeamSearchConfig {
            window: BeamWindowConfig {
                step_size: 1,
                buffer_size: 1,
                ..BeamWindowConfig::default()
            },
            ..BeamSearchConfig::default()
        };
        let factory = |text: &str| UfDecoder::from_dem(text, UfDecoderConfig::windowed());
        let mut decoder =
            BeamSearchWindowedDecoder::from_dem(dem, config, factory, Some(full_uf)).unwrap();
        assert_eq!(decoder.num_detectors(), Some(3));
        for length in [0, 2, 4] {
            assert!(
                matches!(
                    decoder.decode_obs(&vec![0; length]),
                    Err(DecoderError::InvalidDimensions { expected: 3, actual }) if actual == length
                ),
                "length {length}"
            );
        }
        assert!(decoder.decode_obs(&[0, 0, 0]).is_ok());
    }

    #[test]
    fn beam_residual_and_constructor_contracts() {
        let dem =
            include_str!("../../../examples/surface_code_circuits/surface_code_d3_z_stim.dem");
        let model = StructuredDem::from_dem_str(dem).unwrap();
        let config = BeamSearchConfig {
            window: BeamWindowConfig {
                step_size: 3,
                buffer_size: 3,
                commit_weight_max: 2.5,
                ..BeamWindowConfig::default()
            },
            beam_width: 1,
            perturbation_sigma: 0.0,
            seed: 42,
        };
        let factory = |text: &str| UfDecoder::from_dem(text, UfDecoderConfig::windowed());
        let mut text =
            BeamSearchWindowedDecoder::from_dem(dem, config, factory, Some(full_uf)).unwrap();
        let mut direct = BeamSearchWindowedDecoder::from_structured_dem(
            &model,
            config,
            factory,
            Some(|m: &StructuredDem| full_uf(&m.to_dem_string())),
        )
        .unwrap();
        assert_eq!(text.num_windows(), direct.num_windows());
        let mut mono = full_uf(dem).unwrap();
        let mut syndrome = vec![0; model.num_detectors];
        for d in 0..model.num_detectors {
            syndrome[d] = 1;
            let expected = mono.decode_to_observables(&syndrome).unwrap();
            assert_eq!(text.decode_to_observables(&syndrome).unwrap(), expected);
            assert_eq!(direct.decode_to_observables(&syndrome).unwrap(), expected);
            syndrome[d] = 0;
        }
    }
}
