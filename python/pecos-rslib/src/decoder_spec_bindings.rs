//! Python value-object bindings for typed decoder specifications.

use pecos_decoder_core::graphlike_projection::IrreduciblePolicy;
use pecos_decoders::spec::{
    AStarConfig, BeamSearchConfig, BeliefMatchingConfig, BeliefMatchingMode, BpLsdConfig,
    BpOsdConfig, BpSchedule, EnsembleConfig, FusionBlossomConfig, FusionBlossomSolverType,
    GuidedFrontierConfig, GuidedFrontierSectors, KMwpmConfig, MinSumBpConfig, MwpfConfig,
    MwpfSolverType, PecosUfConfig, PecosUfPreset, PerturbedConfig, PerturbedFusionBlossomConfig,
    PyMatchingConfig, RelayBpConfig, RelayStoppingCriterion, TesseractConfig, TesseractPreset,
    TesseractTrellisConfig, TesseractTrellisRankingMode, WindowedConfig,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule, PyTuple};

/// Immutable Python wrapper around a feature-independent decoder specification.
#[pyclass(
    name = "DecoderSpec",
    module = "pecos_rslib.decoders",
    frozen,
    from_py_object
)]
#[derive(Clone)]
pub struct PyDecoderSpec {
    pub(crate) inner: pecos_decoders::DecoderSpec,
}

impl PyDecoderSpec {
    fn new(inner: pecos_decoders::DecoderSpec) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyDecoderSpec {
    /// Parse a legacy decoder type string into a typed specification.
    #[staticmethod]
    fn parse(type_string: &str) -> PyResult<Self> {
        pecos_decoders::DecoderSpec::parse(type_string)
            .map(Self::new)
            .map_err(crate::fault_tolerance_bindings::decoder_parse_error_to_py)
    }

    /// Stable decoder-family identifier used by decoder-facing integrations.
    #[getter]
    fn family(&self) -> &'static str {
        spec_family_name(&self.inner)
    }

    #[getter]
    fn history_dependent(&self) -> bool {
        self.inner.execution_traits().history_dependent
    }

    #[getter]
    fn wall_clock_dependent(&self) -> bool {
        self.inner.execution_traits().wall_clock_dependent
    }

    fn __repr__(&self) -> String {
        spec_repr(&self.inner)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        Ok((self.inner == other.inner)
            .into_pyobject(py)?
            .to_owned()
            .into_any()
            .unbind())
    }

    fn __hash__(&self) -> u64 {
        // Deliberately coarse: hashing only the family keeps the
        // equal-implies-equal-hash invariant trivially true (float knobs make a
        // finer structural hash subtle, e.g. -0.0 == 0.0 with distinct bits).
        // Same-family specs collide and fall back to __eq__, which is fine for
        // the small spec collections this type is keyed in.
        use std::hash::{Hash, Hasher};
        let mut hasher = std::hash::DefaultHasher::new();
        spec_family_name(&self.inner).hash(&mut hasher);
        hasher.finish()
    }
}

fn invalid_choice(parameter: &str, value: &str, accepted: &str) -> PyErr {
    PyValueError::new_err(format!(
        "{parameter} has invalid value {value:?}; accepted values: {accepted}"
    ))
}

fn finite(parameter: &str, value: f64) -> PyResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(PyValueError::new_err(format!(
            "{parameter} must be finite; accepted values are finite numbers"
        )))
    }
}

fn non_negative(parameter: &str, value: f64) -> PyResult<f64> {
    let value = finite(parameter, value)?;
    if value >= 0.0 {
        Ok(value)
    } else {
        Err(PyValueError::new_err(format!(
            "{parameter} must be non-negative; accepted values are finite numbers >= 0"
        )))
    }
}

fn positive(parameter: &str, value: f64) -> PyResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(PyValueError::new_err(format!(
            "{parameter} must be finite and > 0, got {value}"
        )))
    }
}

fn optional_non_negative(parameter: &str, value: Option<f64>) -> PyResult<Option<f64>> {
    value
        .map(|value| non_negative(parameter, value))
        .transpose()
}

fn probability(parameter: &str, value: f64) -> PyResult<f64> {
    let value = finite(parameter, value)?;
    if (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(PyValueError::new_err(format!(
            "{parameter} must be a probability; accepted values are finite numbers in [0, 1]"
        )))
    }
}

fn optional_probability(parameter: &str, value: Option<f64>) -> PyResult<Option<f64>> {
    value.map(|value| probability(parameter, value)).transpose()
}

fn usize_value(parameter: &str, value: i64, allow_zero: bool) -> PyResult<usize> {
    let valid = if allow_zero { value >= 0 } else { value > 0 };
    if !valid {
        let accepted = if allow_zero {
            "non-negative integers"
        } else {
            "positive integers"
        };
        return Err(PyValueError::new_err(format!(
            "{parameter} has invalid value {value}; accepted values: {accepted}"
        )));
    }
    usize::try_from(value).map_err(|_| {
        PyValueError::new_err(format!(
            "{parameter} has invalid value {value}; accepted values: integers representable as usize"
        ))
    })
}

fn optional_i32(parameter: &str, value: Option<i64>) -> PyResult<Option<i32>> {
    value
        .map(|value| {
            i32::try_from(value).map_err(|_| {
                PyValueError::new_err(format!(
                    "{parameter} has invalid value {value}; accepted values: 32-bit signed integers"
                ))
            })
        })
        .transpose()
}

fn tesseract_preset(value: &str) -> PyResult<TesseractPreset> {
    match value {
        "default" => Ok(TesseractPreset::Default),
        "fast" => Ok(TesseractPreset::Fast),
        "accurate" => Ok(TesseractPreset::Accurate),
        value => Err(invalid_choice(
            "preset",
            value,
            "'default', 'fast', 'accurate'",
        )),
    }
}

fn bp_schedule(value: &str) -> PyResult<BpSchedule> {
    match value {
        "serial" => Ok(BpSchedule::Serial),
        "parallel" => Ok(BpSchedule::Parallel),
        "serial_relative" => Ok(BpSchedule::SerialRelative),
        value => Err(invalid_choice(
            "bp_schedule",
            value,
            "'serial', 'parallel', 'serial_relative'",
        )),
    }
}

fn fusion_solver(value: &str) -> PyResult<FusionBlossomSolverType> {
    match value {
        "auto" => Ok(FusionBlossomSolverType::Auto),
        "legacy" => Ok(FusionBlossomSolverType::Legacy),
        "serial" => Ok(FusionBlossomSolverType::Serial),
        "parallel" => Ok(FusionBlossomSolverType::Parallel),
        value => Err(invalid_choice(
            "solver",
            value,
            "'auto', 'legacy', 'serial', 'parallel'",
        )),
    }
}

fn pecos_uf_preset(value: &str) -> PyResult<PecosUfPreset> {
    match value {
        "fast" => Ok(PecosUfPreset::Fast),
        "balanced" => Ok(PecosUfPreset::Balanced),
        "accurate" => Ok(PecosUfPreset::Accurate),
        "bp" => Ok(PecosUfPreset::Bp),
        "bp_serial" => Ok(PecosUfPreset::BpSerial),
        value => Err(invalid_choice(
            "preset",
            value,
            "'fast', 'balanced', 'accurate', 'bp', 'bp_serial'",
        )),
    }
}

fn belief_matching_mode(value: &str) -> PyResult<BeliefMatchingMode> {
    match value {
        "standard" => Ok(BeliefMatchingMode::Standard),
        "correlated" => Ok(BeliefMatchingMode::Correlated),
        "matching_graph_bp" => Ok(BeliefMatchingMode::MatchingGraphBp),
        value => Err(invalid_choice(
            "mode",
            value,
            "'standard', 'correlated', 'matching_graph_bp'",
        )),
    }
}

fn mwpf_solver(value: &str) -> PyResult<MwpfSolverType> {
    match value {
        "union_find" => Ok(MwpfSolverType::UnionFind),
        "single_hair" => Ok(MwpfSolverType::SingleHair),
        "bp_hybrid" => Ok(MwpfSolverType::BpHybrid),
        "joint_single_hair" => Ok(MwpfSolverType::JointSingleHair),
        value => Err(invalid_choice(
            "solver",
            value,
            "'union_find', 'single_hair', 'bp_hybrid', 'joint_single_hair'",
        )),
    }
}

#[derive(FromPyObject)]
enum PyRelayStoppingCriterion {
    // Listed first so a Python bool is caught here and rejected instead of
    // being read as the int subclass it is (True would mean NConvergences(1)).
    Bool(bool),
    Name(String),
    Count(i64),
}

impl Default for PyRelayStoppingCriterion {
    fn default() -> Self {
        Self::Name("first_convergence".to_string())
    }
}

fn parse_stopping_criterion(value: PyRelayStoppingCriterion) -> PyResult<RelayStoppingCriterion> {
    match value {
        PyRelayStoppingCriterion::Bool(value) => Err(invalid_choice(
            "stopping_criterion",
            if value { "True" } else { "False" },
            "'pre_iter', 'all', 'first_convergence', or a positive integer",
        )),
        PyRelayStoppingCriterion::Name(value) => match value.as_str() {
            "pre_iter" => Ok(RelayStoppingCriterion::PreIter),
            "all" => Ok(RelayStoppingCriterion::All),
            "first_convergence" => Ok(RelayStoppingCriterion::FirstConvergence),
            _ => Err(invalid_choice(
                "stopping_criterion",
                &value,
                "'pre_iter', 'all', 'first_convergence', or a positive integer",
            )),
        },
        PyRelayStoppingCriterion::Count(value) => Ok(RelayStoppingCriterion::NConvergences(
            usize_value("stopping_criterion", value, false)?,
        )),
    }
}

fn cloned_or_default(
    value: Option<PyRef<'_, PyDecoderSpec>>,
    default: &pecos_decoders::DecoderSpec,
) -> pecos_decoders::DecoderSpec {
    value.map_or_else(|| default.clone(), |value| value.inner.clone())
}

#[pyfunction]
#[pyo3(signature = (*, correlated, error_probability=None, irreducible="refuse"))]
fn pymatching(
    correlated: bool,
    error_probability: Option<f64>,
    irreducible: &str,
) -> PyResult<PyDecoderSpec> {
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::PyMatching(
        PyMatchingConfig {
            irreducible: irreducible_policy(irreducible)?,
            correlated,
            error_probability: optional_probability("error_probability", error_probability)?,
        },
    )))
}

#[pyfunction]
#[pyo3(signature = (*, preset="default", det_beam=None, beam_climbing=None, verbose=None, no_revisit_dets=None, pqlimit=None, det_penalty=None, merge_errors=None))]
fn tesseract(
    preset: &str,
    det_beam: Option<i64>,
    beam_climbing: Option<bool>,
    verbose: Option<bool>,
    no_revisit_dets: Option<bool>,
    pqlimit: Option<i64>,
    det_penalty: Option<f64>,
    merge_errors: Option<bool>,
) -> PyResult<PyDecoderSpec> {
    let det_beam = det_beam
        .map(|value| usize_value("det_beam", value, false))
        .transpose()?
        .map(|value| {
            u16::try_from(value).map_err(|_| {
                PyValueError::new_err(
                    "det_beam is too large; accepted values are positive 16-bit integers",
                )
            })
        })
        .transpose()?;
    let pqlimit = pqlimit
        .map(|value| usize_value("pqlimit", value, false))
        .transpose()?;
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::Tesseract(
        TesseractConfig {
            preset: tesseract_preset(preset)?,
            merge_errors,
            det_beam,
            beam_climbing,
            verbose,
            no_revisit_dets,
            pqlimit,
            det_penalty: optional_non_negative("det_penalty", det_penalty)?,
        },
    )))
}

#[pyfunction]
#[pyo3(signature = (*, beam_width=None, beam_eps=None, future_detcost_scale=None, verbose=None, merge_errors=None, ranking_mode=None))]
fn tesseract_trellis(
    beam_width: Option<i64>,
    beam_eps: Option<f64>,
    future_detcost_scale: Option<f64>,
    verbose: Option<bool>,
    merge_errors: Option<bool>,
    ranking_mode: Option<&str>,
) -> PyResult<PyDecoderSpec> {
    let defaults = TesseractTrellisConfig::default();
    Ok(PyDecoderSpec::new(
        pecos_decoders::DecoderSpec::TesseractTrellis(TesseractTrellisConfig {
            beam_width: beam_width
                .map(|value| usize_value("beam_width", value, false))
                .transpose()?
                .unwrap_or(defaults.beam_width),
            beam_eps: match optional_non_negative("beam_eps", beam_eps)? {
                Some(value) if value >= 1.0 => {
                    return Err(PyValueError::new_err(
                        "beam_eps must be in [0, 1); at 1 or above the beam keeps a single state",
                    ));
                }
                Some(value) => value,
                None => defaults.beam_eps,
            },
            future_detcost_scale: optional_non_negative(
                "future_detcost_scale",
                future_detcost_scale,
            )?
            .unwrap_or(defaults.future_detcost_scale),
            verbose: verbose.unwrap_or(defaults.verbose),
            merge_errors: merge_errors.unwrap_or(defaults.merge_errors),
            ranking_mode: match ranking_mode {
                None => defaults.ranking_mode,
                Some("mass") => TesseractTrellisRankingMode::MassOnly,
                Some("future_detcost") => TesseractTrellisRankingMode::FutureDetcostRanked,
                Some("future_active_detcost") => {
                    TesseractTrellisRankingMode::FutureActiveDetcostRanked
                }
                Some(value) => {
                    return Err(invalid_choice(
                        "ranking_mode",
                        value,
                        "'mass', 'future_detcost', 'future_active_detcost'",
                    ));
                }
            },
        }),
    ))
}

/// Configure Guided Frontier. Omit `helper_detectors` to infer the sectors or
/// pass an empty list to use every detector as a target check.
#[pyfunction]
#[pyo3(signature = (*, helper_detectors=None))]
fn guided_frontier_rust(helper_detectors: Option<Vec<usize>>) -> PyDecoderSpec {
    let sectors = match helper_detectors {
        None => GuidedFrontierSectors::Auto,
        Some(ids) if ids.is_empty() => GuidedFrontierSectors::AllTarget,
        Some(ids) => GuidedFrontierSectors::HelperIds(ids),
    };
    PyDecoderSpec::new(pecos_decoders::DecoderSpec::GuidedFrontier(
        GuidedFrontierConfig { sectors },
    ))
}

#[pyfunction]
#[pyo3(signature = (*, error_rate=None, max_iter=100, bp_schedule="parallel", ms_scaling_factor=None, osd_order=0, random_schedule_seed=None))]
fn bp_osd(
    error_rate: Option<f64>,
    max_iter: i64,
    bp_schedule: &str,
    ms_scaling_factor: Option<f64>,
    osd_order: i64,
    random_schedule_seed: Option<i64>,
) -> PyResult<PyDecoderSpec> {
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::BpOsd(
        BpOsdConfig {
            error_rate: optional_probability("error_rate", error_rate)?,
            max_iter: usize_value("max_iter", max_iter, false)?,
            bp_schedule: self::bp_schedule(bp_schedule)?,
            ms_scaling_factor: optional_non_negative("ms_scaling_factor", ms_scaling_factor)?,
            osd_order: usize_value("osd_order", osd_order, true)?,
            random_schedule_seed: optional_i32("random_schedule_seed", random_schedule_seed)?,
        },
    )))
}

/// BP+LSD paper defaults. None scaling selects product-sum unless bp_method is set.
/// Explicit minimum-sum with None uses 0.625; product-sum ignores scaling.
/// `lsd_order`: 0 = LSD-0, no reprocessing; > 0 = combination-sweep (OSD-CS) reprocessing of that order.
#[pyfunction]
#[pyo3(signature = (*, error_rate=None, max_iter=None, bp_schedule=None, ms_scaling_factor=Some(pecos_decoders::bp_lsd_defaults::MS_SCALING_FACTOR), lsd_order=None, bits_per_step=None, random_schedule_seed=None, bp_method=None))]
#[pyo3(
    text_signature = "(*, error_rate=None, max_iter=None, bp_schedule=None, ms_scaling_factor=0.625, lsd_order=None, bits_per_step=None, random_schedule_seed=None, bp_method=None)"
)]
fn bp_lsd(
    error_rate: Option<f64>,
    max_iter: Option<i64>,
    bp_schedule: Option<&str>,
    #[pyo3(from_py_with = crate::decoder_bindings::optional_bp_lsd_factor)]
    ms_scaling_factor: Option<f64>,
    lsd_order: Option<&Bound<'_, PyAny>>,
    bits_per_step: Option<&Bound<'_, PyAny>>,
    random_schedule_seed: Option<i64>,
    bp_method: Option<&str>,
) -> PyResult<PyDecoderSpec> {
    use pecos_decoders::bp_lsd_defaults as defaults;
    let factor = crate::decoder_bindings::resolve_bp_lsd_scaling(
        bp_method
            .map(crate::decoder_bindings::parse_bp_method)
            .transpose()?,
        ms_scaling_factor,
    );
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::BpLsd(
        BpLsdConfig {
            error_rate: optional_probability("error_rate", error_rate)?,
            max_iter: max_iter
                .map(|value| usize_value("max_iter", value, false))
                .transpose()?
                .unwrap_or(defaults::MAX_ITER),
            bp_schedule: bp_schedule.map(self::bp_schedule).transpose()?.unwrap_or(
                match defaults::BP_SCHEDULE {
                    pecos_decoders::BpSchedule::Parallel => BpSchedule::Parallel,
                    pecos_decoders::BpSchedule::Serial => BpSchedule::Serial,
                    pecos_decoders::BpSchedule::SerialRelative => BpSchedule::SerialRelative,
                },
            ),
            ms_scaling_factor: factor,
            lsd_order: lsd_order
                .map(|value| crate::decoder_bindings::non_negative_integer(value, "lsd_order"))
                .transpose()?
                .unwrap_or(defaults::LSD_ORDER),
            bits_per_step: bits_per_step
                .map(|value| crate::decoder_bindings::non_negative_integer(value, "bits_per_step"))
                .transpose()?
                .unwrap_or(defaults::BITS_PER_STEP),
            random_schedule_seed: optional_i32("random_schedule_seed", random_schedule_seed)?,
        },
    )))
}

#[pyfunction]
#[pyo3(signature = (*, correlated=false, solver="auto", irreducible="refuse"))]
fn fusion_blossom(correlated: bool, solver: &str, irreducible: &str) -> PyResult<PyDecoderSpec> {
    Ok(PyDecoderSpec::new(
        pecos_decoders::DecoderSpec::FusionBlossom(FusionBlossomConfig {
            irreducible: irreducible_policy(irreducible)?,
            correlated,
            solver_type: fusion_solver(solver)?,
        }),
    ))
}

/// Construct Relay-BP. Leg-zero memory defaults to 0.35; pass None to disable it.
#[pyfunction]
#[pyo3(
    signature = (*, error_rate=None, alpha=None, alpha_iteration_scaling_factor=1.0, gamma0=Some(pecos_decoders::RELAY_BP_DEFAULT_GAMMA0), pre_iter=80, num_sets=300, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stopping_criterion=PyRelayStoppingCriterion::default(), seed=0),
    text_signature = "(*, error_rate=None, alpha=None, alpha_iteration_scaling_factor=1.0, gamma0=0.35, pre_iter=80, num_sets=300, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stopping_criterion='first_convergence', seed=0)"
)]
fn relay_bp(
    error_rate: Option<f64>,
    alpha: Option<f64>,
    alpha_iteration_scaling_factor: f64,
    gamma0: Option<f64>,
    pre_iter: i64,
    num_sets: i64,
    set_max_iter: i64,
    gamma_dist_interval: (f64, f64),
    stopping_criterion: PyRelayStoppingCriterion,
    seed: u64,
) -> PyResult<PyDecoderSpec> {
    let gamma_min = finite("gamma_dist_interval", gamma_dist_interval.0)?;
    let gamma_max = finite("gamma_dist_interval", gamma_dist_interval.1)?;
    if gamma_min > gamma_max {
        return Err(PyValueError::new_err(format!(
            "gamma_dist_interval has invalid value {gamma_dist_interval:?}; accepted values: (minimum, maximum) with minimum <= maximum"
        )));
    }
    let stopping_criterion = parse_stopping_criterion(stopping_criterion)?;
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::RelayBp(
        RelayBpConfig {
            error_rate: optional_probability("error_rate", error_rate)?,
            alpha: optional_non_negative("alpha", alpha)?,
            alpha_iteration_scaling_factor: positive(
                "alpha_iteration_scaling_factor",
                alpha_iteration_scaling_factor,
            )?,
            gamma0: gamma0.map(|value| finite("gamma0", value)).transpose()?,
            pre_iter: usize_value("pre_iter", pre_iter, true)?,
            num_sets: usize_value("num_sets", num_sets, false)?,
            set_max_iter: usize_value("set_max_iter", set_max_iter, false)?,
            gamma_dist_interval: (gamma_min, gamma_max),
            stopping_criterion,
            seed,
        },
    )))
}

#[pyfunction]
#[pyo3(signature = (*, error_rate=None, max_iter=200, alpha=None))]
fn min_sum_bp(
    error_rate: Option<f64>,
    max_iter: i64,
    alpha: Option<f64>,
) -> PyResult<PyDecoderSpec> {
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::MinSumBp(
        MinSumBpConfig {
            error_rate: optional_probability("error_rate", error_rate)?,
            max_iter: usize_value("max_iter", max_iter, false)?,
            alpha: optional_non_negative("alpha", alpha)?,
        },
    )))
}

#[pyfunction]
#[pyo3(signature = (*, preset="fast", irreducible="refuse"))]
fn pecos_uf(preset: &str, irreducible: &str) -> PyResult<PyDecoderSpec> {
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::PecosUf(
        PecosUfConfig {
            preset: pecos_uf_preset(preset)?,
            irreducible: irreducible_policy(irreducible)?,
        },
    )))
}

#[pyfunction]
#[pyo3(signature = (*, mode="standard", irreducible="refuse"))]
fn belief_matching(mode: &str, irreducible: &str) -> PyResult<PyDecoderSpec> {
    let mode = belief_matching_mode(mode)?;
    let irreducible = irreducible_policy(irreducible)?;
    if mode == BeliefMatchingMode::Hybrid && irreducible != IrreduciblePolicy::Refuse {
        return Err(PyValueError::new_err(
            "belief_matching_hybrid does not support an irreducible policy",
        ));
    }
    Ok(PyDecoderSpec::new(
        pecos_decoders::DecoderSpec::BeliefMatching(BeliefMatchingConfig {
            irreducible,
            mode,
            embedded_full_dem: None,
        }),
    ))
}

/// Whole-component streaming decoder; inner, buffer, and step are required.
///
/// Step must be at least 1. The buffer relates to code distance: a buffer of
/// at least d is a sufficient worst-case condition for preserving fault distance
/// (Bombin et al., https://arxiv.org/abs/2303.04846); smaller buffers are often
/// enough in practice. Step is a latency and throughput choice: step=d with
/// buffer=d favors throughput; step=1 with a small window favors latency.
/// Real-time decoding requires one window to take less than step rounds of
/// syndrome extraction (Skoric et al., https://arxiv.org/abs/2209.08552).
#[pyfunction]
#[pyo3(signature = (*, inner, buffer, step))]
fn windowed(inner: PyRef<'_, PyDecoderSpec>, buffer: i64, step: i64) -> PyResult<PyDecoderSpec> {
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::Windowed(
        WindowedConfig {
            step_size: usize_value("step", step, false)?,
            buffer_size: usize_value("buffer", buffer, true)?,
            inner: Box::new(inner.inner.clone()),
        },
    )))
}

#[pyfunction]
#[pyo3(signature = (*, solver="joint_single_hair", cluster_node_limit=50, timeout=None, only_solve_primal_once=false))]
fn mwpf(
    solver: &str,
    cluster_node_limit: i64,
    timeout: Option<f64>,
    only_solve_primal_once: bool,
) -> PyResult<PyDecoderSpec> {
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::Mwpf(
        MwpfConfig {
            solver_type: mwpf_solver(solver)?,
            cluster_node_limit: usize_value("cluster_node_limit", cluster_node_limit, false)?,
            timeout: optional_non_negative("timeout", timeout)?,
            only_solve_primal_once,
        },
    )))
}

#[pyfunction]
#[pyo3(signature = (*, inner=None, k=15, sigma=0.7, seed=42))]
fn perturbed(
    inner: Option<PyRef<'_, PyDecoderSpec>>,
    k: i64,
    sigma: f64,
    seed: u64,
) -> PyResult<PyDecoderSpec> {
    let defaults = PerturbedConfig::default();
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::Perturbed(
        PerturbedConfig {
            k: usize_value("k", k, false)?,
            sigma: non_negative("sigma", sigma)?,
            seed,
            inner: Box::new(cloned_or_default(inner, &defaults.inner)),
        },
    )))
}

#[pyfunction]
#[pyo3(signature = (*, beam_width=5, sigma=0.5, seed=42, step=0, buffer=0, commit_weight_max=0.0, phase2=None))]
fn beamsearch(
    beam_width: i64,
    sigma: f64,
    seed: u64,
    step: i64,
    buffer: i64,
    commit_weight_max: f64,
    phase2: Option<PyRef<'_, PyDecoderSpec>>,
) -> PyResult<PyDecoderSpec> {
    let defaults = BeamSearchConfig::default();
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::BeamSearch(
        BeamSearchConfig {
            beam_width: usize_value("beam_width", beam_width, false)?,
            perturbation_sigma: non_negative("sigma", sigma)?,
            seed,
            step_size: usize_value("step", step, true)?,
            buffer_size: usize_value("buffer", buffer, true)?,
            commit_weight_max: non_negative("commit_weight_max", commit_weight_max)?,
            phase2: Box::new(cloned_or_default(phase2, &defaults.phase2)),
        },
    )))
}

#[pyfunction]
#[pyo3(signature = (*members))]
fn ensemble(members: &Bound<'_, PyTuple>) -> PyResult<PyDecoderSpec> {
    if members.is_empty() {
        return Err(PyValueError::new_err(
            "members requires at least one DecoderSpec; accepted values: one or more DecoderSpec objects",
        ));
    }
    let members = members
        .iter()
        .map(|member| {
            member
                .extract::<PyRef<'_, PyDecoderSpec>>()
                .map_err(|error| PyTypeError::new_err(error.to_string()))
                .map(|member| member.inner.clone())
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::Ensemble(
        EnsembleConfig { members },
    )))
}

#[pyfunction]
#[pyo3(signature = (*, k=10, irreducible="refuse"))]
fn k_mwpm(k: i64, irreducible: &str) -> PyResult<PyDecoderSpec> {
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::KMwpm(
        KMwpmConfig {
            irreducible: irreducible_policy(irreducible)?,
            k: usize_value("k", k, false)?,
        },
    )))
}

#[pyfunction]
#[pyo3(signature = (*, irreducible="refuse"))]
fn astar(irreducible: &str) -> PyResult<PyDecoderSpec> {
    Ok(PyDecoderSpec::new(pecos_decoders::DecoderSpec::AStar(
        AStarConfig {
            irreducible: irreducible_policy(irreducible)?,
        },
    )))
}

#[pyfunction]
fn astar_full() -> PyDecoderSpec {
    PyDecoderSpec::new(pecos_decoders::DecoderSpec::AStarFull)
}

#[pyfunction]
fn union_find() -> PyDecoderSpec {
    PyDecoderSpec::new(pecos_decoders::DecoderSpec::UnionFind)
}

#[pyfunction]
fn belief_find() -> PyDecoderSpec {
    PyDecoderSpec::new(pecos_decoders::DecoderSpec::BeliefFind)
}

#[pyfunction]
#[pyo3(signature = (*, k=5, sigma=0.5, seed=42, irreducible="refuse"))]
fn perturbed_fb_corr(k: i64, sigma: f64, seed: u64, irreducible: &str) -> PyResult<PyDecoderSpec> {
    Ok(PyDecoderSpec::new(
        pecos_decoders::DecoderSpec::PerturbedFusionBlossomCorrelated(
            PerturbedFusionBlossomConfig {
                irreducible: irreducible_policy(irreducible)?,
                k: usize_value("k", k, false)?,
                sigma: non_negative("sigma", sigma)?,
                seed,
            },
        ),
    ))
}

fn irreducible_policy(value: &str) -> PyResult<IrreduciblePolicy> {
    match value {
        "refuse" => Ok(IrreduciblePolicy::Refuse),
        "drop" => Ok(IrreduciblePolicy::Drop),
        _ => Err(PyValueError::new_err(format!(
            "irreducible must be refuse|drop, got '{value}'"
        ))),
    }
}

fn push_irreducible(args: &mut Vec<String>, policy: IrreduciblePolicy) {
    if policy != IrreduciblePolicy::Refuse {
        args.push("irreducible=\"drop\"".into());
    }
}

fn py_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

fn push_option<T: std::fmt::Debug>(args: &mut Vec<String>, name: &str, value: Option<T>) {
    if let Some(value) = value {
        args.push(format!("{name}={value:?}"));
    }
}

fn finish_repr(family: &str, args: Vec<String>) -> String {
    // The repr names the real factory callable in pecos.decoders; there is no
    // DecoderSpec.<family> constructor.
    format!("{family}({})", args.join(", "))
}

/// Family name of a spec, used for the deliberately coarse `__hash__`.
fn spec_family_name(spec: &pecos_decoders::DecoderSpec) -> &'static str {
    match spec {
        pecos_decoders::DecoderSpec::PyMatching(_) => "pymatching",
        pecos_decoders::DecoderSpec::Tesseract(_) => "tesseract",
        pecos_decoders::DecoderSpec::TesseractTrellis(_) => "tesseract_trellis",
        pecos_decoders::DecoderSpec::KMwpm(_) => "k_mwpm",
        pecos_decoders::DecoderSpec::AStar(_) => "astar",
        pecos_decoders::DecoderSpec::AStarFull => "astar_full",
        pecos_decoders::DecoderSpec::FusionBlossom(_) => "fusion_blossom",
        pecos_decoders::DecoderSpec::PerturbedFusionBlossomCorrelated(_) => "perturbed_fb_corr",
        pecos_decoders::DecoderSpec::BpOsd(_) => "bp_osd",
        pecos_decoders::DecoderSpec::BpLsd(_) => "bp_lsd",
        pecos_decoders::DecoderSpec::BeliefFind => "belief_find",
        pecos_decoders::DecoderSpec::UnionFind => "union_find",
        pecos_decoders::DecoderSpec::GuidedFrontier(_) => "guided-frontier-rust",
        pecos_decoders::DecoderSpec::RelayBp(_) => "relay_bp",
        pecos_decoders::DecoderSpec::MinSumBp(_) => "min_sum_bp",
        pecos_decoders::DecoderSpec::PecosUf(_) => "pecos_uf",
        pecos_decoders::DecoderSpec::BeliefMatching(_) => "belief_matching",
        pecos_decoders::DecoderSpec::Windowed(_) => "windowed",
        pecos_decoders::DecoderSpec::Mwpf(_) => "mwpf",
        pecos_decoders::DecoderSpec::Perturbed(_) => "perturbed",
        pecos_decoders::DecoderSpec::BeamSearch(_) => "beamsearch",
        pecos_decoders::DecoderSpec::Ensemble(_) => "ensemble",
    }
}

fn spec_repr(spec: &pecos_decoders::DecoderSpec) -> String {
    match spec {
        pecos_decoders::DecoderSpec::PyMatching(config) => {
            // `correlated` is a required argument, so the repr always shows it.
            let mut args = vec![format!("correlated={}", py_bool(config.correlated))];
            push_option(&mut args, "error_probability", config.error_probability);
            push_irreducible(&mut args, config.irreducible);
            finish_repr("pymatching", args)
        }
        pecos_decoders::DecoderSpec::TesseractTrellis(config) => {
            let defaults = TesseractTrellisConfig::default();
            let mut args = Vec::new();
            if config.beam_width != defaults.beam_width {
                args.push(format!("beam_width={}", config.beam_width));
            }
            if config.beam_eps.partial_cmp(&defaults.beam_eps) != Some(std::cmp::Ordering::Equal) {
                args.push(format!("beam_eps={}", config.beam_eps));
            }
            if config
                .future_detcost_scale
                .partial_cmp(&defaults.future_detcost_scale)
                != Some(std::cmp::Ordering::Equal)
            {
                args.push(format!(
                    "future_detcost_scale={}",
                    config.future_detcost_scale
                ));
            }
            if config.verbose != defaults.verbose {
                args.push(format!("verbose={}", py_bool(config.verbose)));
            }
            if config.merge_errors != defaults.merge_errors {
                args.push(format!("merge_errors={}", py_bool(config.merge_errors)));
            }
            if config.ranking_mode != defaults.ranking_mode {
                let name = match config.ranking_mode {
                    TesseractTrellisRankingMode::MassOnly => "mass",
                    TesseractTrellisRankingMode::FutureDetcostRanked => "future_detcost",
                    TesseractTrellisRankingMode::FutureActiveDetcostRanked => {
                        "future_active_detcost"
                    }
                };
                args.push(format!("ranking_mode={name:?}"));
            }
            finish_repr("tesseract_trellis", args)
        }
        pecos_decoders::DecoderSpec::Tesseract(config) => {
            let mut args = Vec::new();
            if config.preset != TesseractPreset::Default {
                args.push(format!("preset={:?}", tesseract_preset_name(config.preset)));
            }
            if let Some(value) = config.merge_errors {
                args.push(format!("merge_errors={}", py_bool(value)));
            }
            push_option(&mut args, "det_beam", config.det_beam);
            if let Some(value) = config.beam_climbing {
                args.push(format!("beam_climbing={}", py_bool(value)));
            }
            if let Some(value) = config.verbose {
                args.push(format!("verbose={}", py_bool(value)));
            }
            if let Some(value) = config.no_revisit_dets {
                args.push(format!("no_revisit_dets={}", py_bool(value)));
            }
            push_option(&mut args, "pqlimit", config.pqlimit);
            push_option(&mut args, "det_penalty", config.det_penalty);
            finish_repr("tesseract", args)
        }
        pecos_decoders::DecoderSpec::KMwpm(config) => {
            let mut args = (config.k != KMwpmConfig::default().k)
                .then(|| format!("k={}", config.k))
                .into_iter()
                .collect();
            push_irreducible(&mut args, config.irreducible);
            finish_repr("k_mwpm", args)
        }
        pecos_decoders::DecoderSpec::AStar(config) => {
            let mut args = Vec::new();
            push_irreducible(&mut args, config.irreducible);
            finish_repr("astar", args)
        }
        pecos_decoders::DecoderSpec::AStarFull => finish_repr("astar_full", Vec::new()),
        pecos_decoders::DecoderSpec::FusionBlossom(config) => {
            let mut args = Vec::new();
            if config.correlated {
                args.push("correlated=True".to_string());
            }
            if config.solver_type != FusionBlossomSolverType::Auto {
                args.push(format!(
                    "solver={:?}",
                    fusion_solver_name(config.solver_type)
                ));
            }
            push_irreducible(&mut args, config.irreducible);
            finish_repr("fusion_blossom", args)
        }
        pecos_decoders::DecoderSpec::PerturbedFusionBlossomCorrelated(config) => {
            let default = PerturbedFusionBlossomConfig::default();
            let mut args = Vec::new();
            if config.k != default.k {
                args.push(format!("k={}", config.k));
            }
            if config.sigma.to_bits() != default.sigma.to_bits() {
                args.push(format!("sigma={:?}", config.sigma));
            }
            if config.seed != default.seed {
                args.push(format!("seed={}", config.seed));
            }
            push_irreducible(&mut args, config.irreducible);
            finish_repr("perturbed_fb_corr", args)
        }
        pecos_decoders::DecoderSpec::BpOsd(config) => bp_osd_repr(config),
        pecos_decoders::DecoderSpec::BpLsd(config) => bp_lsd_repr(config),
        pecos_decoders::DecoderSpec::BeliefFind => finish_repr("belief_find", Vec::new()),
        pecos_decoders::DecoderSpec::UnionFind => finish_repr("union_find", Vec::new()),
        pecos_decoders::DecoderSpec::GuidedFrontier(config) => match &config.sectors {
            GuidedFrontierSectors::Auto => "guided_frontier_rust()".to_owned(),
            GuidedFrontierSectors::AllTarget => {
                "guided_frontier_rust(helper_detectors=[])".to_owned()
            }
            GuidedFrontierSectors::HelperIds(ids) => {
                format!("guided_frontier_rust(helper_detectors={ids:?})")
            }
        },
        pecos_decoders::DecoderSpec::RelayBp(config) => relay_bp_repr(config),
        pecos_decoders::DecoderSpec::MinSumBp(config) => {
            let default = MinSumBpConfig::default();
            let mut args = Vec::new();
            push_option(&mut args, "error_rate", config.error_rate);
            if config.max_iter != default.max_iter {
                args.push(format!("max_iter={}", config.max_iter));
            }
            push_option(&mut args, "alpha", config.alpha);
            finish_repr("min_sum_bp", args)
        }
        pecos_decoders::DecoderSpec::PecosUf(config) => {
            let mut args = (config.preset != PecosUfPreset::Fast)
                .then(|| format!("preset={:?}", pecos_uf_preset_name(config.preset)))
                .into_iter()
                .collect();
            push_irreducible(&mut args, config.irreducible);
            finish_repr("pecos_uf", args)
        }
        pecos_decoders::DecoderSpec::BeliefMatching(config) => {
            let mut args = Vec::new();
            if config.mode != BeliefMatchingMode::Standard {
                args.push(format!("mode={:?}", belief_matching_mode_name(config.mode)));
            }
            if let Some(full_dem) = &config.embedded_full_dem {
                // The embedded DEM can be megabytes; never inline it in a repr.
                args.push(format!("embedded_full_dem=<{} bytes>", full_dem.len()));
            }
            push_irreducible(&mut args, config.irreducible);
            finish_repr("belief_matching", args)
        }
        pecos_decoders::DecoderSpec::Windowed(config) => windowed_repr(config),
        pecos_decoders::DecoderSpec::Mwpf(config) => mwpf_repr(config),
        pecos_decoders::DecoderSpec::Perturbed(config) => perturbed_repr(config),
        pecos_decoders::DecoderSpec::BeamSearch(config) => beamsearch_repr(config),
        pecos_decoders::DecoderSpec::Ensemble(config) => {
            finish_repr("ensemble", config.members.iter().map(spec_repr).collect())
        }
    }
}

fn bp_osd_repr(config: &BpOsdConfig) -> String {
    let default = BpOsdConfig::default();
    let mut args = Vec::new();
    push_option(&mut args, "error_rate", config.error_rate);
    if config.max_iter != default.max_iter {
        args.push(format!("max_iter={}", config.max_iter));
    }
    if config.bp_schedule != default.bp_schedule {
        args.push(format!(
            "bp_schedule={:?}",
            bp_schedule_name(config.bp_schedule)
        ));
    }
    push_option(&mut args, "ms_scaling_factor", config.ms_scaling_factor);
    if config.osd_order != default.osd_order {
        args.push(format!("osd_order={}", config.osd_order));
    }
    push_option(
        &mut args,
        "random_schedule_seed",
        config.random_schedule_seed,
    );
    finish_repr("bp_osd", args)
}

fn bp_lsd_repr(config: &BpLsdConfig) -> String {
    let default = BpLsdConfig::default();
    let mut args = Vec::new();
    push_option(&mut args, "error_rate", config.error_rate);
    if config.max_iter != default.max_iter {
        args.push(format!("max_iter={}", config.max_iter));
    }
    if config.bp_schedule != default.bp_schedule {
        args.push(format!(
            "bp_schedule={:?}",
            bp_schedule_name(config.bp_schedule)
        ));
    }
    if config.ms_scaling_factor != default.ms_scaling_factor {
        match config.ms_scaling_factor {
            Some(value) => args.push(format!("ms_scaling_factor={value:?}")),
            None => args.push("ms_scaling_factor=None".to_string()),
        }
    }
    if config.lsd_order != default.lsd_order {
        args.push(format!("lsd_order={}", config.lsd_order));
    }
    if config.bits_per_step != default.bits_per_step {
        args.push(format!("bits_per_step={}", config.bits_per_step));
    }
    push_option(
        &mut args,
        "random_schedule_seed",
        config.random_schedule_seed,
    );
    finish_repr("bp_lsd", args)
}

fn relay_bp_repr(config: &RelayBpConfig) -> String {
    let default = RelayBpConfig::default();
    let mut args = Vec::new();
    push_option(&mut args, "error_rate", config.error_rate);
    push_option(&mut args, "alpha", config.alpha);
    if config.alpha_iteration_scaling_factor.to_bits()
        != default.alpha_iteration_scaling_factor.to_bits()
    {
        args.push(format!(
            "alpha_iteration_scaling_factor={:?}",
            config.alpha_iteration_scaling_factor
        ));
    }
    if config.gamma0 != default.gamma0 {
        args.push(format!("gamma0={:?}", config.gamma0));
    }
    if config.pre_iter != default.pre_iter {
        args.push(format!("pre_iter={}", config.pre_iter));
    }
    if config.num_sets != default.num_sets {
        args.push(format!("num_sets={}", config.num_sets));
    }
    if config.set_max_iter != default.set_max_iter {
        args.push(format!("set_max_iter={}", config.set_max_iter));
    }
    if config.gamma_dist_interval != default.gamma_dist_interval {
        args.push(format!(
            "gamma_dist_interval={:?}",
            config.gamma_dist_interval
        ));
    }
    if config.stopping_criterion != default.stopping_criterion {
        args.push(format!(
            "stopping_criterion={}",
            stopping_repr(config.stopping_criterion)
        ));
    }
    if config.seed != default.seed {
        args.push(format!("seed={}", config.seed));
    }
    finish_repr("relay_bp", args)
}

fn windowed_repr(config: &WindowedConfig) -> String {
    let args = vec![
        format!("inner={}", spec_repr(&config.inner)),
        format!("buffer={}", config.buffer_size),
        format!("step={}", config.step_size),
    ];
    finish_repr("windowed", args)
}

fn mwpf_repr(config: &MwpfConfig) -> String {
    let default = MwpfConfig::default();
    let mut args = Vec::new();
    if config.solver_type != default.solver_type {
        args.push(format!("solver={:?}", mwpf_solver_name(config.solver_type)));
    }
    if config.cluster_node_limit != default.cluster_node_limit {
        args.push(format!("cluster_node_limit={}", config.cluster_node_limit));
    }
    push_option(&mut args, "timeout", config.timeout);
    if config.only_solve_primal_once {
        args.push("only_solve_primal_once=True".to_string());
    }
    finish_repr("mwpf", args)
}

fn perturbed_repr(config: &PerturbedConfig) -> String {
    let default = PerturbedConfig::default();
    let mut args = Vec::new();
    if config.inner != default.inner {
        args.push(format!("inner={}", spec_repr(&config.inner)));
    }
    if config.k != default.k {
        args.push(format!("k={}", config.k));
    }
    if config.sigma.to_bits() != default.sigma.to_bits() {
        args.push(format!("sigma={:?}", config.sigma));
    }
    if config.seed != default.seed {
        args.push(format!("seed={}", config.seed));
    }
    finish_repr("perturbed", args)
}

fn beamsearch_repr(config: &BeamSearchConfig) -> String {
    let default = BeamSearchConfig::default();
    let mut args = Vec::new();
    if config.beam_width != default.beam_width {
        args.push(format!("beam_width={}", config.beam_width));
    }
    if config.perturbation_sigma.to_bits() != default.perturbation_sigma.to_bits() {
        args.push(format!("sigma={:?}", config.perturbation_sigma));
    }
    if config.seed != default.seed {
        args.push(format!("seed={}", config.seed));
    }
    if config.step_size != default.step_size {
        args.push(format!("step={}", config.step_size));
    }
    if config.buffer_size != default.buffer_size {
        args.push(format!("buffer={}", config.buffer_size));
    }
    if config.commit_weight_max.to_bits() != default.commit_weight_max.to_bits() {
        args.push(format!("commit_weight_max={:?}", config.commit_weight_max));
    }
    if config.phase2 != default.phase2 {
        args.push(format!("phase2={}", spec_repr(&config.phase2)));
    }
    finish_repr("beamsearch", args)
}

fn tesseract_preset_name(value: TesseractPreset) -> &'static str {
    match value {
        TesseractPreset::Default => "default",
        TesseractPreset::Fast => "fast",
        TesseractPreset::Accurate => "accurate",
    }
}
fn bp_schedule_name(value: BpSchedule) -> &'static str {
    match value {
        BpSchedule::Serial => "serial",
        BpSchedule::Parallel => "parallel",
        BpSchedule::SerialRelative => "serial_relative",
    }
}
fn fusion_solver_name(value: FusionBlossomSolverType) -> &'static str {
    match value {
        FusionBlossomSolverType::Auto => "auto",
        FusionBlossomSolverType::Legacy => "legacy",
        FusionBlossomSolverType::Serial => "serial",
        FusionBlossomSolverType::Parallel => "parallel",
    }
}
fn pecos_uf_preset_name(value: PecosUfPreset) -> &'static str {
    match value {
        PecosUfPreset::Fast => "fast",
        PecosUfPreset::Balanced => "balanced",
        PecosUfPreset::Accurate => "accurate",
        PecosUfPreset::Bp => "bp",
        PecosUfPreset::BpSerial => "bp_serial",
    }
}
fn belief_matching_mode_name(value: BeliefMatchingMode) -> &'static str {
    match value {
        BeliefMatchingMode::Standard => "standard",
        BeliefMatchingMode::Correlated => "correlated",
        BeliefMatchingMode::MatchingGraphBp => "matching_graph_bp",
        BeliefMatchingMode::Hybrid => "hybrid",
    }
}
fn mwpf_solver_name(value: MwpfSolverType) -> &'static str {
    match value {
        MwpfSolverType::UnionFind => "union_find",
        MwpfSolverType::SingleHair => "single_hair",
        MwpfSolverType::BpHybrid => "bp_hybrid",
        MwpfSolverType::JointSingleHair => "joint_single_hair",
    }
}
fn stopping_repr(value: RelayStoppingCriterion) -> String {
    match value {
        RelayStoppingCriterion::PreIter => "'pre_iter'".to_string(),
        RelayStoppingCriterion::All => "'all'".to_string(),
        RelayStoppingCriterion::FirstConvergence => "'first_convergence'".to_string(),
        RelayStoppingCriterion::NConvergences(value) => value.to_string(),
    }
}

/// Register typed decoder-spec factories on `pecos_rslib.decoders`.
pub fn register_decoder_specs(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDecoderSpec>()?;
    module.add_function(wrap_pyfunction!(pymatching, module)?)?;
    module.add_function(wrap_pyfunction!(tesseract, module)?)?;
    module.add_function(wrap_pyfunction!(tesseract_trellis, module)?)?;
    module.add_function(wrap_pyfunction!(bp_osd, module)?)?;
    module.add_function(wrap_pyfunction!(bp_lsd, module)?)?;
    module.add_function(wrap_pyfunction!(fusion_blossom, module)?)?;
    module.add_function(wrap_pyfunction!(guided_frontier_rust, module)?)?;
    module.add_function(wrap_pyfunction!(relay_bp, module)?)?;
    module.add_function(wrap_pyfunction!(min_sum_bp, module)?)?;
    module.add_function(wrap_pyfunction!(pecos_uf, module)?)?;
    module.add_function(wrap_pyfunction!(belief_matching, module)?)?;
    module.add_function(wrap_pyfunction!(windowed, module)?)?;
    module.add_function(wrap_pyfunction!(mwpf, module)?)?;
    module.add_function(wrap_pyfunction!(perturbed, module)?)?;
    module.add_function(wrap_pyfunction!(beamsearch, module)?)?;
    module.add_function(wrap_pyfunction!(ensemble, module)?)?;
    module.add_function(wrap_pyfunction!(k_mwpm, module)?)?;
    module.add_function(wrap_pyfunction!(astar, module)?)?;
    module.add_function(wrap_pyfunction!(astar_full, module)?)?;
    module.add_function(wrap_pyfunction!(union_find, module)?)?;
    module.add_function(wrap_pyfunction!(belief_find, module)?)?;
    module.add_function(wrap_pyfunction!(perturbed_fb_corr, module)?)?;
    Ok(())
}

#[cfg(test)]
mod bp_lsd_tests {
    use super::*;

    #[test]
    fn bp_lsd_factory_resolves_none_and_method_aliases() {
        Python::initialize();
        Python::attach(|py| {
            let factory = wrap_pyfunction!(bp_lsd, py).unwrap();
            for (method, factor, expected) in [
                (None, None, Some(0.625_f64)),
                (None, Some(None), None),
                (None, Some(Some(0.5)), Some(0.5)),
                (Some("ps"), Some(Some(0.5)), None),
                (Some("ms"), Some(None), Some(0.625)),
                (Some("product_sum"), None, None),
                (Some("minimum_sum"), Some(None), Some(0.625)),
            ] {
                let kwargs = pyo3::types::PyDict::new(py);
                if let Some(method) = method {
                    kwargs.set_item("bp_method", method).unwrap();
                }
                if let Some(factor) = factor {
                    kwargs.set_item("ms_scaling_factor", factor).unwrap();
                }
                let spec = factory.call((), Some(&kwargs)).unwrap();
                let spec = spec.extract::<PyRef<'_, PyDecoderSpec>>().unwrap();
                let pecos_decoders::DecoderSpec::BpLsd(config) = &spec.inner else {
                    panic!("expected BP+LSD spec");
                };
                assert_eq!(
                    config.ms_scaling_factor.map(f64::to_bits),
                    expected.map(f64::to_bits)
                );
            }
        });
    }

    #[test]
    fn bp_lsd_factory_preserves_growth_options() {
        Python::initialize();
        Python::attach(|py| {
            let factory = wrap_pyfunction!(bp_lsd, py).unwrap();
            for order in [0, 2] {
                for bits in [0, 2] {
                    let kwargs = pyo3::types::PyDict::new(py);
                    kwargs.set_item("lsd_order", order).unwrap();
                    kwargs.set_item("bits_per_step", bits).unwrap();
                    let spec = factory.call((), Some(&kwargs)).unwrap();
                    let spec = spec.extract::<PyRef<'_, PyDecoderSpec>>().unwrap();
                    let pecos_decoders::DecoderSpec::BpLsd(config) = &spec.inner else {
                        panic!("expected BP+LSD spec");
                    };
                    // The native half is checked by bp_lsd_spec_growth_options_reach_inner_decoder.
                    assert_eq!(config.lsd_order, order);
                    assert_eq!(config.bits_per_step, bits);
                }
            }
        });
    }
}
