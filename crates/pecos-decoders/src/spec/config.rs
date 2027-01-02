//! Feature-independent decoder configuration data.

use super::DecoderSpec;
use pecos_decoder_core::graphlike_projection::IrreduciblePolicy;

/// `PyMatching` construction options.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PyMatchingConfig {
    /// Policy for raw faults that cannot be projected into graphlike components.
    pub irreducible: IrreduciblePolicy,
    /// Enable correlated matching.
    pub correlated: bool,
    /// Replace every edge probability when set.
    pub error_probability: Option<f64>,
}

/// Tesseract configuration preset.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TesseractPreset {
    /// Upstream defaults.
    #[default]
    Default,
    /// Runtime-oriented defaults used by the legacy string factory.
    Fast,
    /// Accuracy-oriented defaults.
    Accurate,
}

/// Tesseract construction options.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TesseractConfig {
    pub preset: TesseractPreset,
    pub det_beam: Option<u16>,
    pub beam_climbing: Option<bool>,
    pub verbose: Option<bool>,
    pub no_revisit_dets: Option<bool>,
    pub pqlimit: Option<usize>,
    pub det_penalty: Option<f64>,
    pub merge_errors: Option<bool>,
}

/// Rule for ranking beam states when truncating a trellis layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TesseractTrellisRankingMode {
    /// Keep the states carrying the most probability mass (upstream default).
    #[default]
    MassOnly,
    /// Discount each state's mass by a detector-cost estimate of the mass
    /// still needed to clear its remaining active detectors.
    FutureDetcostRanked,
    /// Like [`FutureDetcostRanked`](Self::FutureDetcostRanked), but the
    /// estimate only counts detectors that are active in the state.
    FutureActiveDetcostRanked,
}

/// Configuration for Tesseract's trellis-mode decoder. Defaults are
/// upstream's `TesseractTrellisConfig` defaults.
///
/// This mirrors `pecos_tesseract::TesseractTrellisConfig` field for field
/// because the spec layer must compile without the `tesseract` feature;
/// `build::trellis_engine_config` and its test keep the two in step.
#[derive(Debug, Clone, PartialEq)]
pub struct TesseractTrellisConfig {
    /// Maximum number of partial-syndrome states kept per trellis layer.
    pub beam_width: usize,
    /// After the `beam_width` cut, keep only the highest-scoring states
    /// whose cumulative mass reaches `1 - beam_eps` of the layer's total
    /// mass; zero keeps every state up to `beam_width`. Must be in `[0, 1)`.
    pub beam_eps: f64,
    /// Scale applied to the future detector-cost estimate in the ranked
    /// modes; ignored under [`TesseractTrellisRankingMode::MassOnly`].
    pub future_detcost_scale: f64,
    /// Print per-shot beam statistics to stdout.
    pub verbose: bool,
    /// Merge error mechanisms with identical detector and observable
    /// symptoms before decoding.
    pub merge_errors: bool,
    /// Beam ranking rule.
    pub ranking_mode: TesseractTrellisRankingMode,
}

impl Default for TesseractTrellisConfig {
    fn default() -> Self {
        Self {
            beam_width: 1024,
            beam_eps: 0.0,
            future_detcost_scale: 2.0,
            verbose: false,
            merge_errors: true,
            ranking_mode: TesseractTrellisRankingMode::MassOnly,
        }
    }
}

/// K-MWPM construction options.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KMwpmConfig {
    /// Policy for raw faults that cannot be projected into graphlike components.
    pub irreducible: IrreduciblePolicy,
    pub k: usize,
}

impl Default for KMwpmConfig {
    fn default() -> Self {
        Self {
            k: 10,
            irreducible: IrreduciblePolicy::default(),
        }
    }
}

/// Fusion Blossom solver selection.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FusionBlossomSolverType {
    /// Select serial or parallel from the DEM shape.
    #[default]
    Auto,
    Legacy,
    Serial,
    Parallel,
}

/// Fusion Blossom construction options.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FusionBlossomConfig {
    /// Policy for raw faults that cannot be projected into graphlike components.
    pub irreducible: IrreduciblePolicy,
    pub correlated: bool,
    pub solver_type: FusionBlossomSolverType,
}

/// BP update schedule.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BpSchedule {
    Serial,
    #[default]
    Parallel,
    SerialRelative,
}

impl BpSchedule {
    pub(crate) fn uses_random_serial_order(self) -> bool {
        matches!(self, Self::Serial | Self::SerialRelative)
    }
}

/// BP+OSD construction options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BpOsdConfig {
    /// Uniform probability per original DEM error line, before duplicate merging.
    /// A group of k identical symptoms receives the k-fold independent XOR of
    /// this rate. `None` keeps each line's DEM probability; duplicates are XOR-merged the same way.
    /// Endpoint mechanisms are reduced exactly after merging; an empty reduced
    /// model is invalid. Fired dead detectors return `InvalidSyndrome`.
    pub error_rate: Option<f64>,
    pub max_iter: usize,
    pub bp_schedule: BpSchedule,
    pub ms_scaling_factor: Option<f64>,
    pub osd_order: usize,
    pub random_schedule_seed: Option<i32>,
}

impl Default for BpOsdConfig {
    fn default() -> Self {
        Self {
            error_rate: None,
            max_iter: 100,
            bp_schedule: BpSchedule::Parallel,
            ms_scaling_factor: None,
            osd_order: 0,
            random_schedule_seed: None,
        }
    }
}

/// BP+LSD construction options, mirroring the paper settings in
/// `pecos_ldpc_decoders::bp_lsd_defaults` without requiring the optional backend.
/// The `spec_and_raw_builder_use_shared_paper_defaults` test keeps them equal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BpLsdConfig {
    /// Uniform probability per original DEM error line, before duplicate merging.
    /// A group of k identical symptoms receives the k-fold independent XOR of
    /// this rate. `None` keeps each line's DEM probability; duplicates are XOR-merged the same way.
    /// Endpoint mechanisms are reduced exactly after merging; an empty reduced
    /// model is invalid. Fired dead detectors return `InvalidSyndrome`.
    pub error_rate: Option<f64>,
    pub max_iter: usize,
    pub bp_schedule: BpSchedule,
    /// `None` selects product-sum; `Some` selects minimum-sum with this factor.
    pub ms_scaling_factor: Option<f64>,
    /// 0 = LSD-0, no reprocessing; > 0 = combination-sweep (OSD-CS) reprocessing of that order.
    pub lsd_order: usize,
    /// Bits grown per step; zero grows all candidate bits.
    pub bits_per_step: usize,
    pub random_schedule_seed: Option<i32>,
}

impl Default for BpLsdConfig {
    fn default() -> Self {
        Self {
            error_rate: None,
            max_iter: 30,
            bp_schedule: BpSchedule::Parallel,
            ms_scaling_factor: Some(0.625),
            lsd_order: 0,
            bits_per_step: 1,
            random_schedule_seed: None,
        }
    }
}

/// Assignment of detector IDs to the target and complementary sectors.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum GuidedFrontierSectors {
    /// Infer the split from full DEM mechanisms, using a single sector when ambiguous.
    #[default]
    Auto,
    /// Use every detector as a target check.
    AllTarget,
    /// Use exactly these complementary detector IDs. All other IDs are target checks.
    HelperIds(Vec<usize>),
}

/// Guided Frontier construction options. Search budgets follow the published defaults.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct GuidedFrontierConfig {
    pub sectors: GuidedFrontierSectors,
}

/// Relay BP stopping rule.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RelayStoppingCriterion {
    PreIter,
    All,
    #[default]
    FirstConvergence,
    NConvergences(usize),
}

/// Relay BP construction options.
///
/// The gamma0 default mirrors `pecos_relay_bp::DEFAULT_GAMMA0` without requiring
/// the optional backend; a test keeps the two equal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelayBpConfig {
    /// Uniform probability per original DEM error line, before duplicate merging.
    /// A group of k identical symptoms receives the k-fold independent XOR of
    /// this rate. `None` keeps each line's DEM probability; duplicates are XOR-merged the same way.
    /// Endpoint mechanisms are reduced exactly after merging; an empty reduced
    /// model is invalid. Fired dead detectors return `InvalidSyndrome`.
    pub error_rate: Option<f64>,
    pub alpha: Option<f64>,
    pub alpha_iteration_scaling_factor: f64,
    pub gamma0: Option<f64>,
    pub pre_iter: usize,
    pub num_sets: usize,
    pub set_max_iter: usize,
    pub gamma_dist_interval: (f64, f64),
    pub stopping_criterion: RelayStoppingCriterion,
    pub seed: u64,
}

impl Default for RelayBpConfig {
    fn default() -> Self {
        Self {
            error_rate: None,
            alpha: None,
            alpha_iteration_scaling_factor: 1.0,
            gamma0: Some(0.35),
            pre_iter: 80,
            num_sets: 300,
            set_max_iter: 60,
            gamma_dist_interval: (-0.24, 0.66),
            stopping_criterion: RelayStoppingCriterion::FirstConvergence,
            seed: 0,
        }
    }
}

/// Standalone min-sum BP construction options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinSumBpConfig {
    /// Uniform probability per original DEM error line, before duplicate merging.
    /// A group of k identical symptoms receives the k-fold independent XOR of
    /// this rate. `None` keeps each line's DEM probability; duplicates are XOR-merged the same way.
    /// Endpoint mechanisms are reduced exactly after merging; an empty reduced
    /// model is invalid. Fired dead detectors return `InvalidSyndrome`.
    pub error_rate: Option<f64>,
    pub max_iter: usize,
    pub alpha: Option<f64>,
}

impl Default for MinSumBpConfig {
    fn default() -> Self {
        Self {
            error_rate: None,
            max_iter: 200,
            alpha: None,
        }
    }
}

/// A-star matching-graph construction options.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AStarConfig {
    /// Policy for raw faults that cannot be projected into graphlike components.
    pub irreducible: IrreduciblePolicy,
}

/// PECOS Union-Find construction options.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PecosUfConfig {
    pub preset: PecosUfPreset,
    /// Policy for raw faults that cannot be projected into graphlike components.
    pub irreducible: IrreduciblePolicy,
}

/// PECOS Union-Find preset.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PecosUfPreset {
    #[default]
    Fast,
    Balanced,
    Accurate,
    Bp,
    BpSerial,
}

/// Belief-matching construction mode.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BeliefMatchingMode {
    #[default]
    Standard,
    Correlated,
    MatchingGraphBp,
    Hybrid,
}

/// Belief-matching construction options.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BeliefMatchingConfig {
    /// Policy for raw faults that cannot be projected into graphlike components.
    pub irreducible: IrreduciblePolicy,
    pub mode: BeliefMatchingMode,
    /// Full DEM carried only by the legacy `belief_matching_hybrid:<DEM>` grammar.
    /// `build` still requires a `HybridDem`; the Python adapter combines this
    /// fragment with its separately supplied decomposed DEM.
    pub embedded_full_dem: Option<String>,
}

/// Whole-component window construction options. Inner, buffer, and step are required.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowedConfig {
    /// Required commit step in rounds, at least 1.
    pub step_size: usize,
    pub buffer_size: usize,
    pub inner: Box<DecoderSpec>,
}

/// MWPF solver selection.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MwpfSolverType {
    UnionFind,
    SingleHair,
    BpHybrid,
    #[default]
    JointSingleHair,
}

/// MWPF construction options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MwpfConfig {
    pub solver_type: MwpfSolverType,
    pub cluster_node_limit: usize,
    pub timeout: Option<f64>,
    pub only_solve_primal_once: bool,
}

impl Default for MwpfConfig {
    fn default() -> Self {
        Self {
            solver_type: MwpfSolverType::JointSingleHair,
            cluster_node_limit: 50,
            timeout: None,
            only_solve_primal_once: false,
        }
    }
}

/// Perturbed-weight ensemble construction options.
/// A recursively shared inner policy projects once before perturbing probabilities.
/// For an inner ensemble mixing graph and non-graph decoders or different policies,
/// each graph member projects its own perturbed model; copies may choose different decompositions.
#[derive(Clone, Debug, PartialEq)]
pub struct PerturbedConfig {
    pub k: usize,
    pub sigma: f64,
    pub seed: u64,
    pub inner: Box<DecoderSpec>,
}

impl Default for PerturbedConfig {
    fn default() -> Self {
        Self {
            k: 15,
            sigma: 0.7,
            seed: 42,
            inner: Box::new(DecoderSpec::PyMatching(PyMatchingConfig {
                irreducible: IrreduciblePolicy::default(),
                correlated: true,
                error_probability: None,
            })),
        }
    }
}

/// Fast correlated Fusion Blossom perturbation options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerturbedFusionBlossomConfig {
    /// Policy for raw faults that cannot be projected into graphlike components.
    pub irreducible: IrreduciblePolicy,
    pub k: usize,
    pub sigma: f64,
    pub seed: u64,
}

impl Default for PerturbedFusionBlossomConfig {
    fn default() -> Self {
        Self {
            irreducible: IrreduciblePolicy::default(),
            k: 5,
            sigma: 0.5,
            seed: 42,
        }
    }
}

/// Beam-search windowed decoder construction options.
/// Phase 1 refuses raw hyperedges in its windows. A graph decoder in phase 2
/// projects the full residual model under Refuse. Drop is rejected because this
/// composition has no shared projection report. Phase 2 may instead use a
/// hypergraph-capable decoder, selected through `phase2` in
/// this typed config (Python: `pecos_rslib.decoders.beamsearch(phase2=...)`);
/// the beamsearch string grammar has no `phase2` key.
#[derive(Clone, Debug, PartialEq)]
pub struct BeamSearchConfig {
    /// Number of beam hypotheses. Must be at least 1.
    pub beam_width: usize,
    pub perturbation_sigma: f64,
    pub seed: u64,
    pub step_size: usize,
    pub buffer_size: usize,
    pub commit_weight_max: f64,
    pub phase2: Box<DecoderSpec>,
}

impl Default for BeamSearchConfig {
    fn default() -> Self {
        Self {
            beam_width: 5,
            perturbation_sigma: 0.5,
            seed: 42,
            step_size: 0,
            buffer_size: 0,
            commit_weight_max: 0.0,
            phase2: Box::new(DecoderSpec::PyMatching(PyMatchingConfig {
                irreducible: IrreduciblePolicy::default(),
                correlated: true,
                error_probability: None,
            })),
        }
    }
}

/// Voting ensemble construction options.
/// When every member recursively resolves to the same graph projection policy,
/// the ensemble shares one projection. Mixed graph/non-graph members or differing
/// policies project individually in each graph member and have no shared report.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EnsembleConfig {
    pub members: Vec<DecoderSpec>,
}

#[cfg(all(test, feature = "ldpc"))]
mod bp_lsd_tests {
    use super::BpLsdConfig;
    use pecos_ldpc_decoders::{BpLsdBuilder, SparseMatrix, bp_lsd_defaults as defaults};

    #[test]
    fn spec_and_raw_builder_use_shared_paper_defaults() {
        let pcm = SparseMatrix::from_coo(2, 3, vec![0, 0, 1, 1], vec![0, 1, 1, 2]).unwrap();
        let raw = BpLsdBuilder::new(&pcm).error_rate(0.1).build().unwrap();
        let spec = BpLsdConfig::default();
        assert_eq!(raw.max_iter(), defaults::MAX_ITER);
        assert_eq!(spec.max_iter, defaults::MAX_ITER);
        assert_eq!(raw.bp_method(), defaults::BP_METHOD);
        assert_eq!(raw.bp_schedule(), defaults::BP_SCHEDULE);
        assert_eq!(
            super::super::build::ldpc_bp_schedule(spec.bp_schedule),
            defaults::BP_SCHEDULE
        );
        assert_eq!(spec.error_rate, None);
        assert_eq!(spec.random_schedule_seed, None);
        assert_eq!(
            raw.ms_scaling_factor().to_bits(),
            defaults::MS_SCALING_FACTOR.to_bits()
        );
        assert_eq!(
            spec.ms_scaling_factor.map(f64::to_bits),
            Some(defaults::MS_SCALING_FACTOR.to_bits())
        );
        assert_eq!(raw.lsd_method(), defaults::LSD_METHOD);
        assert_eq!(raw.lsd_order(), defaults::LSD_ORDER);
        assert_eq!(spec.lsd_order, defaults::LSD_ORDER);
        assert_eq!(raw.bits_per_step(), defaults::BITS_PER_STEP);
        assert_eq!(spec.bits_per_step, defaults::BITS_PER_STEP);
    }
}

#[cfg(all(test, feature = "relay-bp"))]
mod relay_bp_tests {
    #[test]
    fn spec_and_raw_relay_use_shared_gamma0_default() {
        let spec = super::RelayBpConfig::default();
        assert_eq!(spec.gamma0, Some(pecos_relay_bp::DEFAULT_GAMMA0));
        assert_eq!(spec.gamma0, pecos_relay_bp::RelayConfig::default().gamma0);
    }
}
