//! Single-shot CSS logical-class decoding with BP-guided frontier pruning.
//!
//! Implements the gated BP and bidirectional block-guided coset sweeps from
//! [Leverrier, *Guided Frontier*](https://arxiv.org/pdf/2612.15295).
//! Compile a full, flattened detector error model once and reuse the decoder.
//!
//! ```
//! use pecos_decoder_core::{ObservableDecoder, dem::SparseDem};
//! use pecos_guided_frontier::{GuidedFrontierDecoder, resolve_sectors};
//!
//! let dem = SparseDem::from_dem_str("error(0.03) D0 L99")?;
//! let helpers = resolve_sectors(&dem, None)?;
//! let mut decoder = GuidedFrontierDecoder::from_sparse_dem(&dem, &helpers)?;
//! assert!(decoder.decode_obs(&[1])?.get(99));
//! # Ok::<(), pecos_decoder_core::DecoderError>(())
//! ```
mod bp;
mod frontier;
mod helper_constraints;
mod label;
mod model;
mod sector;

use label::{Label, WideLabel};
use pecos_decoder_core::{DecoderError, ObservableDecoder, dem::SparseDem, obs_mask::ObsMask};
pub use sector::resolve_sectors;

use bp::{Bp, Mode, residual_damping};
use frontier::Frontier;
use helper_constraints::Constraints;
use model::Fault;
use model::{Projection, llr, probability};

/// Stage that produced the final single-shot prediction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Stage {
    FastBp = 1,
    Frontier = 2,
    Widened = 3,
    Unconditioned = 4,
    Nonconverged = 5,
}

/// Logical class selected by the decoder and the accepting stage. A missing
/// class denotes nonconvergence.
#[derive(Debug)]
pub struct Prediction {
    pub logical_mask: Option<ObsMask>,
    pub stage: Stage,
}

struct Engine<L> {
    model: Projection<L>,
    target_bp: Bp,
    helper_bp: Bp,
    constraints: Constraints,
    frontier: Frontier<L>,
    zero_helper: FastPriors,
    zero_gate: bool,
}

fn to_llrs(ps: &[f64]) -> Vec<f64> {
    ps.iter().map(|&p| llr(p)).collect()
}

struct FastPriors {
    llr: Vec<f64>,
    forced: Vec<(usize, bool)>,
}

impl FastPriors {
    fn new(priors: &[f64]) -> Self {
        // Only an exact endpoint imposes a hard constraint on the fault.
        #[allow(clippy::float_cmp)]
        let forced = priors
            .iter()
            .enumerate()
            .filter(|(_, p)| **p == 0.0 || **p == 1.0)
            .map(|(i, &p)| (i, p == 1.0))
            .collect();
        Self {
            llr: to_llrs(priors),
            forced,
        }
    }

    fn permits(&self, posterior: &[f64]) -> bool {
        self.forced
            .iter()
            .all(|&(i, bit)| (posterior[i] < 0.0) == bit)
    }
}

/// Use only the source checks' extrinsic evidence when returning to the target.
fn soft_return(base: &[f64], input: &[f64], post: &[f64], damping: f64) -> Vec<f64> {
    let cap = 1e5_f64.ln();
    base.iter()
        .zip(input)
        .zip(post)
        .map(|((&base, &input), &post)| {
            probability(base + damping * (post - input).clamp(-cap, cap))
        })
        .collect()
}

impl<L: Label> Engine<L> {
    /// Compile independent full-DEM fault mechanisms. A true entry marks a helper
    /// detector; all logical bit masks refer to the target sector.
    pub fn new(helper_detector: &[bool], faults: &[Fault<L>]) -> Result<Self, String> {
        let model = Projection::compile(helper_detector, faults)?;
        let a = &model.target;
        let b = &model.helper;
        let target_bp = Bp::new(&a.columns, a.detectors.len());
        let mut helper_bp = Bp::new(&b.columns, b.detectors.len());
        let frontier = Frontier::new(&a.columns, &a.logical, &a.priors, a.detectors.len());
        let constraints = Constraints::new(&b.columns, b.detectors.len());
        // The all-zero helper has the same conditioned priors for every target shot.
        let zero = vec![0; b.detectors.len()];
        helper_bp.run(&b.llr, &zero, Mode::Exchange);
        let mut marginal: Vec<_> = helper_bp
            .posterior()
            .iter()
            .map(|&l| probability(l))
            .collect();
        constraints.fix(&zero, &mut marginal);
        let zero_helper = FastPriors::new(&model.to_target.apply(&marginal));
        let zero_gate = zero_helper.llr.iter().all(|&l| l >= 1.5);
        Ok(Self {
            model,
            target_bp,
            helper_bp,
            constraints,
            frontier,
            zero_helper,
            zero_gate,
        })
    }

    /// Decode one complete history in original detector order. The model and BP
    /// buffers can be reused. Shot predictions are independent of call order.
    fn decode(&mut self, detectors: &[u8]) -> Result<Prediction, DecoderError> {
        if detectors.len() != self.model.baseline.len() {
            return Err(DecoderError::InvalidDimensions {
                expected: self.model.baseline.len(),
                actual: detectors.len(),
            });
        }
        if detectors.iter().any(|&d| d > 1) {
            return Err(DecoderError::InvalidSyndrome(
                "detector values must be binary".into(),
            ));
        }
        let model = &self.model;
        let offset = &model.logical_offset;
        let predict = |mask: Option<L>, stage| Prediction {
            logical_mask: mask.map(|mut m| {
                m.xor_assign(offset);
                m.as_obs_mask()
            }),
            stage,
        };
        if self.zero_gate && detectors == model.baseline {
            return Ok(predict(Some(L::default()), Stage::FastBp));
        }
        let project = |indices: &[usize]| {
            indices
                .iter()
                .map(|&i| detectors[i] ^ model.baseline[i])
                .collect::<Vec<_>>()
        };
        let sa = project(&model.target.detectors);
        let sb = project(&model.helper.detectors);
        if !self.constraints.feasible(&sb) {
            return Ok(predict(None, Stage::Nonconverged));
        }

        let a = &model.target;
        let b = &model.helper;
        let helper_weight: usize = sb.iter().map(|&v| v as usize).sum();
        let fast_priors;
        let fast = if helper_weight == 0 {
            &self.zero_helper
        } else {
            let converged = self.helper_bp.run(&b.llr, &sb, Mode::FastHelper);
            let damping = if converged {
                1.0
            } else {
                residual_damping(self.helper_bp.residual_weight(), helper_weight)
            };
            // Exact syndrome-determined helper columns retain their evidence
            // even if the iterative solver made little progress elsewhere.
            let mut marginal = soft_return(&b.llr, &b.llr, self.helper_bp.posterior(), damping);
            self.constraints.fix(&sb, &mut marginal);
            fast_priors = FastPriors::new(&model.to_target.apply(&marginal));
            &fast_priors
        };
        if self.target_bp.run(&fast.llr, &sa, Mode::FastTarget)
            && fast.permits(self.target_bp.posterior())
        {
            let mask = a
                .logical
                .iter()
                .zip(self.target_bp.posterior())
                .filter(|(_, l)| **l < 0.0)
                .fold(L::default(), |mut mask, (bit, _)| {
                    mask.xor_assign(bit);
                    mask
                });
            return Ok(predict(Some(mask), Stage::FastBp));
        }

        let mut helper_converged = true;
        let conditioned = if b.columns.is_empty() {
            a.priors.clone()
        } else {
            let mut marginal = if sa.iter().all(|&v| v == 0) {
                helper_converged = self.helper_bp.run(&b.llr, &sb, Mode::Exchange);
                self.helper_bp
                    .posterior()
                    .iter()
                    .map(|&l| probability(l))
                    .collect()
            } else {
                self.target_bp.run(&a.llr, &sa, Mode::Exchange);
                let qa: Vec<_> = self
                    .target_bp
                    .posterior()
                    .iter()
                    .map(|&l| probability(l))
                    .collect();
                let helper_input = to_llrs(&model.to_helper.apply(&qa));
                helper_converged = self.helper_bp.run(&helper_input, &sb, Mode::Exchange);
                soft_return(&b.llr, &helper_input, self.helper_bp.posterior(), 1.0)
            };
            self.constraints.fix(&sb, &mut marginal);
            model.to_target.apply(&marginal)
        };
        let mut shifted = sa.clone();
        let mut gauge = L::default();
        let mut priors = conditioned;
        for (j, p) in priors.iter_mut().enumerate() {
            if *p > 0.5 {
                *p = 1.0 - *p;
                for &row in &a.columns[j] {
                    shifted[row] ^= 1;
                }
                gauge.xor_assign(&a.logical[j]);
            }
        }
        let hard_constraints = priors.contains(&0.0);
        // An unconverged helper may spuriously complement the whole syndrome.
        if !helper_converged
            && !hard_constraints
            && shifted.iter().all(|&v| v == 0)
            && sa != shifted
        {
            shifted.clone_from(&sa);
            priors.clone_from(&a.priors);
            gauge = L::default();
        }
        let mut search = |syndrome: &[u8], priors: &[f64]| {
            self.target_bp.run(&to_llrs(priors), syndrome, Mode::Guide);
            let msgs = self.target_bp.messages();
            let (first, hit_cap) = self.frontier.decode(syndrome, priors, &msgs, 13.0, 8192);
            if let Some(mask) = first {
                return Some((mask, Stage::Frontier));
            }
            let wide = if hit_cap { 16384 } else { 8192 };
            self.frontier
                .decode(syndrome, priors, &msgs, 22.0, wide)
                .0
                .map(|mask| (mask, Stage::Widened))
        };
        if let Some((mut mask, stage)) = search(&shifted, &priors) {
            mask.xor_assign(&gauge);
            return Ok(predict(Some(mask), stage));
        }
        let conditioning_changed = gauge != L::default() || shifted != sa || priors != a.priors;
        if hard_constraints || !conditioning_changed {
            return Ok(predict(None, Stage::Nonconverged));
        }
        Ok(match search(&sa, &a.priors) {
            Some((mask, _)) => predict(Some(mask), Stage::Unconditioned),
            None => predict(None, Stage::Nonconverged),
        })
    }
}

/// A compiled decoder for one detector model. All mutable BP scratch space is
/// reused across independent calls. The narrow engine specializes logical-class
/// keys to a single u64 for common CSS memories.
pub struct GuidedFrontierDecoder {
    engine: PackedEngine,
    detectors: usize,
    helper_detectors: usize,
}

enum PackedEngine {
    Narrow(Engine<u64>),
    Wide(Engine<WideLabel>),
}

impl GuidedFrontierDecoder {
    /// Compile independent fault mechanisms, preserving the original detector
    /// order. Set a detector's flag to true when it belongs to the helper sector.
    ///
    /// # Errors
    /// Returns an error for an invalid probability, index or detector layout.
    pub fn from_sparse_dem(
        dem: &SparseDem,
        helper_detectors: &[bool],
    ) -> Result<Self, DecoderError> {
        if helper_detectors.len() != dem.num_detectors {
            return Err(DecoderError::InvalidConfiguration(format!(
                "expected {} detector sector flags, got {}",
                dem.num_detectors,
                helper_detectors.len()
            )));
        }
        let engine = if dem.num_observables <= 64 {
            PackedEngine::Narrow(compile(dem, helper_detectors)?)
        } else {
            PackedEngine::Wide(compile(dem, helper_detectors)?)
        };
        Ok(Self {
            engine,
            detectors: dem.num_detectors,
            helper_detectors: helper_detectors.iter().filter(|&&helper| helper).count(),
        })
    }

    /// Number of original detector indices assigned to the helper sector.
    #[must_use]
    pub fn num_helper_detectors(&self) -> usize {
        self.helper_detectors
    }

    /// Decode a single syndrome, reporting the accepting stage or nonconvergence.
    ///
    /// # Errors
    /// Returns an error for an invalid syndrome width or a nonbinary detector.
    pub fn decode_detailed(&mut self, syndrome: &[u8]) -> Result<Prediction, DecoderError> {
        match &mut self.engine {
            PackedEngine::Narrow(inner) => inner.decode(syndrome),
            PackedEngine::Wide(inner) => inner.decode(syndrome),
        }
    }
}

fn compile<L: Label>(dem: &SparseDem, helper: &[bool]) -> Result<Engine<L>, DecoderError> {
    let mut faults = Vec::with_capacity(dem.mechanisms.len());
    for (probability, detector_ids, observable_ids) in &dem.mechanisms {
        let mut logical_mask = L::default();
        for &id in observable_ids {
            let index = id as usize;
            if index >= dem.num_observables {
                return Err(DecoderError::InvalidConfiguration(format!(
                    "observable L{id} outside model"
                )));
            }
            logical_mask.toggle(index);
        }
        faults.push(Fault {
            probability: *probability,
            detectors: detector_ids.iter().map(|&id| id as usize).collect(),
            logical_mask,
        });
    }
    Engine::new(helper, &faults).map_err(DecoderError::InvalidConfiguration)
}

impl ObservableDecoder for GuidedFrontierDecoder {
    fn num_detectors(&self) -> Option<usize> {
        Some(self.detectors)
    }

    fn decode_batch_to_observables(
        &mut self,
        shots: &[u8],
        num_shots: usize,
        num_detectors: usize,
    ) -> Result<Vec<ObsMask>, DecoderError> {
        if num_detectors != self.detectors {
            return Err(DecoderError::InvalidDimensions {
                expected: self.detectors,
                actual: num_detectors,
            });
        }
        let len = num_shots.checked_mul(num_detectors).ok_or_else(|| {
            DecoderError::InvalidConfiguration("batch dimensions overflow".into())
        })?;
        if shots.len() != len {
            return Err(DecoderError::InvalidDimensions {
                expected: len,
                actual: shots.len(),
            });
        }
        (0..num_shots)
            .map(|n| self.decode_obs(&shots[n * num_detectors..(n + 1) * num_detectors]))
            .collect()
    }

    fn decode_to_observables(&mut self, syndrome: &[u8]) -> Result<u64, DecoderError> {
        if matches!(self.engine, PackedEngine::Wide(_)) {
            return Err(DecoderError::InvalidConfiguration(
                "decoder has more than 64 observables; use decode_obs() for the wide mask".into(),
            ));
        }
        Ok(self
            .decode_obs(syndrome)?
            .words()
            .first()
            .copied()
            .unwrap_or(0))
    }

    fn decode_obs(&mut self, syndrome: &[u8]) -> Result<ObsMask, DecoderError> {
        self.decode_detailed(syndrome)?.logical_mask.ok_or_else(|| {
            DecoderError::DecodingFailed("Guided Frontier found no consistent logical class".into())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn f(p: f64, d: &[usize], logical: u64) -> Fault<u64> {
        Fault {
            probability: p,
            detectors: d.to_vec(),
            logical_mask: logical,
        }
    }

    #[test]
    fn wide_frontier_preserves_gauge_and_distinct_cosets() {
        // The two D0 columns have different logical actions. L99 must
        // distinguish their frontier states even after a deterministic shift.
        let dem =
            SparseDem::from_dem_str("error(1) D1 L65\nerror(0.10) D0 L1\nerror(0.11) D0 L1 L99")
                .unwrap();
        let mut decoder = GuidedFrontierDecoder::from_sparse_dem(&dem, &[false, false]).unwrap();
        let result = decoder.decode_detailed(&[1, 1]).unwrap();
        assert_eq!(result.stage, Stage::Frontier);
        assert_eq!(
            result
                .logical_mask
                .unwrap()
                .iter_set_bits()
                .collect::<Vec<_>>(),
            vec![1, 65, 99]
        );
        assert!(matches!(
            decoder.decode_to_observables(&[0, 0]),
            Err(DecoderError::InvalidConfiguration(_))
        ));
        let fast = decoder.decode_detailed(&[0, 1]).unwrap();
        assert_eq!(fast.stage, Stage::FastBp);
        assert_eq!(
            fast.logical_mask
                .unwrap()
                .iter_set_bits()
                .collect::<Vec<_>>(),
            vec![65]
        );
    }

    #[test]
    fn wide_cross_sector_decisions_and_batch_input_validation() {
        let dem =
            SparseDem::from_dem_str("error(0.05) D0\nerror(0.01) D0 D1 L99\ndetector D2").unwrap();
        let mut decoder =
            GuidedFrontierDecoder::from_sparse_dem(&dem, &[false, true, true]).unwrap();
        assert_eq!(decoder.num_detectors(), Some(3));
        assert_eq!(decoder.num_helper_detectors(), 2);
        let batch = decoder
            .decode_batch_to_observables(&[1, 1, 0, 1, 0, 0], 2, 3)
            .unwrap();
        assert!(batch[0].get(99) && batch[1].is_zero());
        assert!(matches!(
            decoder.decode_obs(&[0, 0, 1]),
            Err(DecoderError::DecodingFailed(_))
        ));
        assert!(matches!(
            decoder.decode_obs(&[2, 0, 0]),
            Err(DecoderError::InvalidSyndrome(_))
        ));
        assert!(matches!(
            decoder.decode_obs(&[0, 0]),
            Err(DecoderError::InvalidDimensions { .. })
        ));
        assert!(decoder.decode_batch_to_observables(&[0; 4], 2, 3).is_err());
    }

    #[test]
    fn wide_duplicate_logical_ids_cancel() {
        let dem = SparseDem {
            num_detectors: 1,
            num_observables: 100,
            detector_coords: std::collections::BTreeMap::new(),
            mechanisms: vec![(0.05, vec![0], vec![99, 63, 99])],
        };
        let mut decoder = GuidedFrontierDecoder::from_sparse_dem(&dem, &[false]).unwrap();
        assert_eq!(
            decoder
                .decode_obs(&[1])
                .unwrap()
                .iter_set_bits()
                .collect::<Vec<_>>(),
            vec![63]
        );
    }

    #[test]
    fn rejects_invalid_detector_layouts_and_out_of_range_logical_ids() {
        let mut dem = SparseDem::from_dem_str("error(0.25) D0 L0").unwrap();
        assert!(GuidedFrontierDecoder::from_sparse_dem(&dem, &[]).is_err());
        dem.mechanisms[0].2 = vec![64];
        assert!(GuidedFrontierDecoder::from_sparse_dem(&dem, &[false]).is_err());
        dem.mechanisms[0].2.clear();
        dem.mechanisms[0].0 = f64::NAN;
        assert!(GuidedFrontierDecoder::from_sparse_dem(&dem, &[false]).is_err());
    }

    #[test]
    fn retries_respect_forced_cross_sector_faults() {
        let faults = [f(0.01, &[0, 1], 1)];
        let mut decoder = Engine::new(&[false, true], &faults).unwrap();
        for history in [[0, 1], [1, 0]] {
            assert_eq!(decoder.decode(&history).unwrap().stage, Stage::Nonconverged);
        }
        assert_eq!(
            decoder.decode(&[1, 1]).unwrap().logical_mask,
            Some(1.into())
        );
    }

    #[test]
    fn helper_can_reverse_the_target_logical_decision() {
        let faults = [f(0.05, &[0], 0), f(0.01, &[0, 1], 1)];
        let mut decoder = Engine::new(&[false, true], &faults).unwrap();
        for (s, l) in [
            ([1, 0], 0),
            ([1, 1], 1),
            ([0, 1], 1),
            ([0, 0], 0),
            ([1, 0], 0),
        ] {
            assert_eq!(decoder.decode(&s).unwrap().logical_mask, Some(l.into()));
        }
    }

    #[test]
    fn ambiguous_fast_path_runs_the_coset_sweep() {
        let faults = [f(0.1, &[0], 0), f(0.11, &[0], 1)];
        let mut decoder = Engine::new(&[false], &faults).unwrap();
        let result = decoder.decode(&[1]).unwrap();
        assert_eq!(result.stage, Stage::Frontier);
        assert_eq!(result.logical_mask, Some(1.into()));
    }

    #[test]
    fn model_gauge_and_nonconvergence_are_observable() {
        let faults = [f(1.0, &[0, 1], 16), f(0.03, &[0], 1)];
        let mut decoder = Engine::new(&[false, true], &faults).unwrap();
        assert_eq!(
            decoder.decode(&[1, 1]).unwrap().logical_mask,
            Some(16.into())
        );
        assert_eq!(
            decoder.decode(&[0, 1]).unwrap().logical_mask,
            Some(17.into())
        );
        assert_eq!(decoder.decode(&[1, 0]).unwrap().stage, Stage::Nonconverged);
        assert!(decoder.decode(&[2, 0]).is_err());
    }
}
