//! Optional experimental decoder factories and native workers for batch decoding.
use crate::bp_trellis_bindings::{TrellisOrderArgument, parse_ordering, resolve_escalation};
use crate::frontier_bindings::{ColumnOrderArgument, parse_column_order, parse_metric_mode};
use crate::frontier_bindings::{parse_fallback, parse_no_path_action};
use pecos_decoder_core::{DecoderError, ObservableDecoder};
use pecos_frontier::recovery::{
    ConfiguredFrontierDecoder, FallbackPolicy, FrontierRecoveryDecoder, NoPathAction,
    RecoveryOptions,
};
use pecos_frontier::{FrontierConfig, SparseDem, TrellisOrdering};
use pecos_trellis::bp_trellis::BpTrellisConfig;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::sync::Mutex;

// Version-2 provider wire format; only plain Python values cross extensions.
type ProviderOutcome = (Option<Vec<u64>>, bool, Option<bool>, Vec<f64>);

pub(crate) fn decoder_error_to_py(error: &DecoderError) -> PyErr {
    decoder_error_with_message(error, error.to_string())
}

pub(crate) fn indexed_decoder_error_to_py(shot_index: usize, error: &DecoderError) -> PyErr {
    decoder_error_with_message(error, format!("shot {shot_index}: {error}"))
}

/// Validate a Python `workers` argument the way `SampleBatch.decode` does.
pub(crate) fn validate_batch_workers(workers: i64) -> PyResult<usize> {
    if workers < 1 {
        return Err(PyValueError::new_err("workers must be at least 1"));
    }
    usize::try_from(workers)
        .map_err(|_| PyValueError::new_err("workers is too large for this platform"))
}

pub(crate) fn report_no_path(on_no_path: &str) -> PyResult<bool> {
    match on_no_path {
        "raise" => Ok(false),
        "report" => Ok(true),
        other => Err(PyValueError::new_err(format!(
            "on_no_path must be 'raise' or 'report', got '{other}'"
        ))),
    }
}

/// Classify a decoder error as caller input (`ValueError`) or an internal failure
/// (`RuntimeError`).
///
/// This mirrors `decoder_error` in `pecos-rslib`'s `errors.rs`, which this crate
/// cannot depend on; keep the two variant lists in step.
fn decoder_error_with_message(error: &DecoderError, message: String) -> PyErr {
    match error {
        DecoderError::Shot { source, .. } => decoder_error_with_message(source, message),
        DecoderError::BackendUnavailable { .. }
        | DecoderError::InvalidDimensions { .. }
        | DecoderError::InvalidDemSyntax(_)
        | DecoderError::InvalidConfiguration(_)
        | DecoderError::InvalidGraph(_)
        | DecoderError::MatrixError(_)
        | DecoderError::BatchSizeMismatch { .. }
        | DecoderError::InvalidSyndrome(_)
        | DecoderError::InvalidNodeIndex { .. }
        | DecoderError::InvalidEdge(_) => PyValueError::new_err(message),
        DecoderError::InternalError(_)
        | DecoderError::DecodingFailed(_)
        | DecoderError::FfiError(_)
        | DecoderError::ConvergenceFailure { .. }
        | DecoderError::NotImplemented(_)
        | DecoderError::IoError(_)
        | DecoderError::Other(_) => PyRuntimeError::new_err(message),
    }
}

#[derive(Clone, Debug, PartialEq)]
enum ExperimentalSpec {
    Frontier(
        FrontierConfig,
        TrellisOrdering,
        RecoveryOptions,
        Option<FallbackPolicy>,
    ),
    BpTrellis(BpTrellisConfig),
}
impl ExperimentalSpec {
    /// Recovery-configured Frontier uses provider protocol v2; everything else v1.
    fn is_recovery_configured(&self) -> bool {
        matches!(self, Self::Frontier(_, _, options, fallback)
            if *options != RecoveryOptions::default() || fallback.is_some())
    }
}

#[pyclass(
    name = "ExperimentalDecoderSpec",
    module = "pecos_rslib_exp",
    frozen,
    from_py_object
)]
#[derive(Clone)]
struct PyExperimentalDecoderSpec {
    inner: ExperimentalSpec,
}
impl PyExperimentalDecoderSpec {
    fn new(inner: ExperimentalSpec) -> Self {
        Self { inner }
    }
    fn prepare(&self, py: Python<'_>, dem: &str) -> PyResult<PyPreparedFrontierDecoder> {
        if !self.inner.is_recovery_configured() {
            return Err(PyTypeError::new_err(format!(
                "_pecos_prepare_decoder requires a recovery-configured frontier(...) specification, got {}",
                self.__repr__()
            )));
        }
        let ExperimentalSpec::Frontier(c, ordering, options, fallback) = &self.inner else {
            unreachable!("recovery-configured specifications are Frontier specifications");
        };
        py.detach(|| {
            let dem = SparseDem::from_dem_str(dem)?;
            let mut config = c.clone();
            config.column_order = ordering.resolve(&dem)?;
            Ok::<_, DecoderError>(PyPreparedFrontierDecoder {
                prototype: FrontierRecoveryDecoder::from_sparse_dem(&dem, config, *fallback)?
                    .with_options(*options)?,
                num_detectors: dem.num_detectors,
                num_observables: dem.num_observables,
            })
        })
        .map_err(|error| decoder_error_to_py(&error))
    }
}
#[pymethods]
impl PyExperimentalDecoderSpec {
    #[getter]
    fn family(&self) -> &'static str {
        match self.inner {
            ExperimentalSpec::Frontier(..) => "frontier",
            ExperimentalSpec::BpTrellis(_) => "bp_trellis",
        }
    }
    #[getter]
    fn history_dependent(&self) -> bool {
        false
    }
    #[getter]
    fn wall_clock_dependent(&self) -> bool {
        false
    }
    #[getter(_pecos_decoder_api_version)]
    fn pecos_decoder_api_version(&self) -> u32 {
        if self.inner.is_recovery_configured() {
            2
        } else {
            1
        }
    }
    fn __repr__(&self) -> String {
        match &self.inner {
            ExperimentalSpec::Frontier(c, ordering, options, fallback) => {
                frontier_repr(c, ordering, *options, *fallback)
            }
            ExperimentalSpec::BpTrellis(c) => bp_trellis_repr(c),
        }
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
    // Hashing only the family ensures equal specs have equal hashes, including
    // float options such as -0.0 and 0.0. Collisions within a family use __eq__,
    // which is sufficient for the small collections of decoder specs.
    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::hash::DefaultHasher::new();
        self.family().hash(&mut hasher);
        hasher.finish()
    }
    /// Internal v2 protocol: prepare shared recovery models once per decode call.
    #[pyo3(name = "_pecos_prepare_decoder")]
    fn pecos_prepare_decoder(
        &self,
        py: Python<'_>,
        dem: &str,
    ) -> PyResult<PyPreparedFrontierDecoder> {
        self.prepare(py, dem)
    }
    /// Internal batch protocol: construct an independent native worker.
    #[pyo3(name = "_pecos_build_decoder")]
    fn pecos_build_decoder(&self, py: Python<'_>, dem: &str) -> PyResult<PyExperimentalWorker> {
        // One construction path for recovery workers: the v2 preparation.
        if self.inner.is_recovery_configured() {
            return Ok(self.prepare(py, dem)?.build_worker(py));
        }
        py.detach(|| {
            // The engine and the reported dimensions come from the same parse.
            let dem = SparseDem::from_dem_str(dem)?;
            let inner: Box<dyn ObservableDecoder + Send> = match &self.inner {
                ExperimentalSpec::Frontier(c, ordering, ..) => {
                    let mut config = c.clone();
                    config.column_order = ordering.resolve(&dem)?;
                    Box::new(pecos_frontier::FrontierDecoder::from_sparse_dem(
                        &dem, config,
                    )?)
                }
                ExperimentalSpec::BpTrellis(c) => Box::new(
                    pecos_trellis::bp_trellis::BpTrellisDecoder::from_sparse_dem(&dem, c.clone())?,
                ),
            };
            Ok::<_, DecoderError>(PyExperimentalWorker {
                inner: Mutex::new(inner),
                num_detectors: dem.num_detectors,
                num_observables: dem.num_observables,
            })
        })
        .map_err(|error| decoder_error_to_py(&error))
    }
}

#[pyclass(name = "PreparedFrontierDecoder", module = "pecos_rslib_exp", frozen)]
struct PyPreparedFrontierDecoder {
    prototype: ConfiguredFrontierDecoder,
    num_detectors: usize,
    num_observables: usize,
}
impl PyPreparedFrontierDecoder {
    fn build_worker(&self, py: Python<'_>) -> PyExperimentalWorker {
        py.detach(|| PyExperimentalWorker {
            inner: Mutex::new(Box::new(self.prototype.fresh_worker())),
            num_detectors: self.num_detectors,
            num_observables: self.num_observables,
        })
    }
}
#[pymethods]
impl PyPreparedFrontierDecoder {
    /// Internal v2 protocol: a worker sharing the prepared models with fresh scratch.
    #[pyo3(name = "_pecos_build_decoder")]
    fn pecos_build_decoder(&self, py: Python<'_>) -> PyExperimentalWorker {
        self.build_worker(py)
    }
}

#[pyclass(name = "ExperimentalDecoderWorker", module = "pecos_rslib_exp")]
struct PyExperimentalWorker {
    inner: Mutex<Box<dyn ObservableDecoder + Send>>,
    #[pyo3(get)]
    num_detectors: usize,
    #[pyo3(get)]
    num_observables: usize,
}
#[pymethods]
impl PyExperimentalWorker {
    /// Internal v2 outcome: words or None, fallback flag, consistency, deltas.
    #[pyo3(name = "_pecos_decode_outcome")]
    fn pecos_decode_outcome(&self, py: Python<'_>, syndrome: Vec<u8>) -> PyResult<ProviderOutcome> {
        py.detach(|| {
            let mut decoder = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("decoder lock poisoned"))?;
            let outcome = decoder
                .decode_outcome(&syndrome)
                .map_err(|error| decoder_error_to_py(&error))?;
            Ok((
                outcome.prediction.map(|mask| mask.words().to_vec()),
                outcome.fallback_used,
                outcome.syndrome_consistent,
                outcome.deltas_tried,
            ))
        })
    }
    /// Decode without the GIL and return little-endian observable words.
    #[pyo3(name = "_pecos_decode_obs")]
    fn pecos_decode_obs(&self, py: Python<'_>, syndrome: Vec<u8>) -> PyResult<Vec<u64>> {
        py.detach(|| {
            let mut decoder = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("decoder lock poisoned"))?;
            decoder
                .decode_obs(&syndrome)
                .map(|mask| mask.words().to_vec())
                .map_err(|error| decoder_error_to_py(&error))
        })
    }
}

fn finish_repr(family: &str, args: Vec<String>) -> String {
    format!("{family}({})", args.join(", "))
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyExperimentalDecoderSpec>()?;
    module.add_class::<PyExperimentalWorker>()?;
    module.add_class::<PyPreparedFrontierDecoder>()?;
    module.add_function(wrap_pyfunction!(frontier, module)?)?;
    module.add_function(wrap_pyfunction!(bp_trellis, module)?)?;
    Ok(())
}

/// Native Rust Frontier decoder for raw DEMs, including hyperedges.
/// Batch decoding supports independent Rust workers. Pruning can make predictions
/// approximate; use pecos_rslib_exp.FrontierDecoder for per-shot confidence data.
#[pyfunction]
#[pyo3(signature = (*, k=64, delta=50.0, score_alpha=0.8, bp_score_iterations=0, column_order=ColumnOrderArgument::default(), merge_indistinguishable=false, metric_mode="logsumexp_float", int_metric_scale=1024, delta_max=None, on_no_path="raise", fallback=None),
    text_signature = "(*, k=64, delta=50.0, score_alpha=0.8, bp_score_iterations=0, column_order='deadline_reorder', merge_indistinguishable=False, metric_mode='logsumexp_float', int_metric_scale=1024, delta_max=None, on_no_path='raise', fallback=None)")]
fn frontier(
    k: usize,
    delta: f64,
    score_alpha: f64,
    bp_score_iterations: usize,
    column_order: ColumnOrderArgument,
    merge_indistinguishable: bool,
    metric_mode: &str,
    int_metric_scale: i32,
    delta_max: Option<f64>,
    on_no_path: &str,
    fallback: Option<&str>,
) -> PyResult<PyExperimentalDecoderSpec> {
    let config = FrontierConfig {
        dropped_mass: false,
        incremental_score: false,
        k,
        delta,
        score_alpha,
        column_order: None,
        merge_indistinguishable,
        bp_score_iterations,
        metric_mode: parse_metric_mode(metric_mode)?,
        int_metric_scale,
    };
    config
        .validate()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let fallback = parse_fallback(fallback)?;
    let options = RecoveryOptions {
        delta_max,
        on_no_path: parse_no_path_action(on_no_path)?,
    };
    options
        .validate(delta, fallback)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(PyExperimentalDecoderSpec::new(ExperimentalSpec::Frontier(
        config,
        parse_column_order(column_order)?,
        options,
        fallback,
    )))
}

fn frontier_repr(
    config: &FrontierConfig,
    ordering: &TrellisOrdering,
    options: RecoveryOptions,
    fallback: Option<FallbackPolicy>,
) -> String {
    let default = FrontierConfig::default();
    let mut args = Vec::new();
    if config.k != default.k {
        args.push(format!("k={}", config.k));
    }
    if config.delta.to_bits() != default.delta.to_bits() {
        args.push(if config.delta.is_infinite() {
            "delta=float('inf')".to_owned()
        } else {
            format!("delta={:?}", config.delta)
        });
    }
    if config.score_alpha.to_bits() != default.score_alpha.to_bits() {
        args.push(format!("score_alpha={:?}", config.score_alpha));
    }
    if config.bp_score_iterations != default.bp_score_iterations {
        args.push(format!(
            "bp_score_iterations={}",
            config.bp_score_iterations
        ));
    }
    match ordering {
        TrellisOrdering::Deadline => {}
        TrellisOrdering::TimeOrder => args.push("column_order='time_order'".to_owned()),
        TrellisOrdering::BackwardDeadline => {
            args.push("column_order='backward_deadline_reorder'".to_owned());
        }
        TrellisOrdering::Explicit(order) => args.push(format!("column_order={order:?}")),
    }
    if config.merge_indistinguishable != default.merge_indistinguishable {
        args.push("merge_indistinguishable=True".to_owned());
    }
    if config.metric_mode != default.metric_mode {
        args.push("metric_mode='maxlog_int'".to_owned());
    }
    if config.int_metric_scale != default.int_metric_scale {
        args.push(format!("int_metric_scale={}", config.int_metric_scale));
    }
    if let Some(max) = options.delta_max {
        args.push(format!("delta_max={max:?}"));
    }
    match options.on_no_path {
        NoPathAction::Raise => {}
        NoPathAction::Report => args.push("on_no_path='report'".into()),
        NoPathAction::Fallback => args.push("on_no_path='fallback'".into()),
    }
    match fallback {
        None => {}
        Some(FallbackPolicy::Zero) => args.push("fallback='zero'".into()),
        Some(FallbackPolicy::FeasibleThenZero) => args.push("fallback='feasible_then_zero'".into()),
    }
    finish_repr("frontier", args)
}

/// Native Rust BP-guided trellis decoder for raw DEMs, including hyperedges.
/// Batch decoding supports independent Rust workers sharing one model. Optional
/// rungs reuse the shot preparation after a no-path with drops. This route stays strict. Use
/// pecos_rslib_exp.BpTrellisDecoder for per-shot confidence and retry telemetry.
#[pyfunction]
#[pyo3(signature = (*, k=8, delta=100.0, score_alpha=0.8, bp_score_iterations=5, merge_indistinguishable=true, ordering=TrellisOrderArgument::default(), escalation_ks=None, escalation=None),
    text_signature = "(*, k=8, delta=100.0, score_alpha=0.8, bp_score_iterations=5, merge_indistinguishable=True, ordering='deadline', escalation_ks=None, escalation=None)")]
fn bp_trellis(
    k: usize,
    delta: f64,
    score_alpha: f64,
    bp_score_iterations: usize,
    merge_indistinguishable: bool,
    ordering: TrellisOrderArgument,
    escalation_ks: Option<Vec<usize>>,
    escalation: Option<Vec<(usize, f64)>>,
) -> PyResult<PyExperimentalDecoderSpec> {
    let config = BpTrellisConfig {
        dropped_mass: false,
        incremental_score: false,
        k,
        delta,
        score_alpha,
        bp_score_iterations,
        merge_indistinguishable,
        ordering: parse_ordering(ordering)?,
        escalation: resolve_escalation(escalation_ks, escalation, delta)?,
    };
    config
        .validate()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(PyExperimentalDecoderSpec::new(ExperimentalSpec::BpTrellis(
        config,
    )))
}

fn bp_trellis_repr(config: &BpTrellisConfig) -> String {
    let default = BpTrellisConfig::default();
    let mut args = Vec::new();
    if config.k != default.k {
        args.push(format!("k={}", config.k));
    }
    if config.delta.to_bits() != default.delta.to_bits() {
        args.push(if config.delta.is_infinite() {
            "delta=float('inf')".to_owned()
        } else {
            format!("delta={:?}", config.delta)
        });
    }
    if config.score_alpha.to_bits() != default.score_alpha.to_bits() {
        args.push(format!("score_alpha={:?}", config.score_alpha));
    }
    if config.bp_score_iterations != default.bp_score_iterations {
        args.push(format!(
            "bp_score_iterations={}",
            config.bp_score_iterations
        ));
    }
    if config.merge_indistinguishable != default.merge_indistinguishable {
        args.push("merge_indistinguishable=False".to_owned());
    }
    match &config.ordering {
        TrellisOrdering::Deadline => {}
        TrellisOrdering::TimeOrder => args.push("ordering='time_order'".to_owned()),
        TrellisOrdering::BackwardDeadline => args.push("ordering='backward_deadline'".to_owned()),
        TrellisOrdering::Explicit(order) => args.push(format!("ordering={order:?}")),
    }
    if !config.escalation.is_empty() {
        if config
            .escalation
            .iter()
            .all(|rung| rung.delta.partial_cmp(&config.delta) == Some(std::cmp::Ordering::Equal))
        {
            let ks: Vec<_> = config.escalation.iter().map(|rung| rung.k).collect();
            args.push(format!("escalation_ks={ks:?}"));
        } else {
            let rungs = config
                .escalation
                .iter()
                .map(|rung| {
                    let delta = if rung.delta.is_infinite() {
                        "float('inf')".into()
                    } else {
                        format!("{:?}", rung.delta)
                    };
                    format!("({}, {delta})", rung.k)
                })
                .collect::<Vec<_>>()
                .join(", ");
            args.push(format!("escalation=[{rungs}]"));
        }
    }
    finish_repr("bp_trellis", args)
}
