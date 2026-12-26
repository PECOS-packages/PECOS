// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
// except in compliance with the License. You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the
// License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
// express or implied. See the License for the specific language governing permissions and
// limitations under the License.

// Experimental PyO3 binding signatures are constrained by Python-callable APIs
// and generated method wrappers. Python docstrings also contain Python snippets
// that Clippy's Rust-doc Markdown lint misclassifies. Keep this list limited to
// binding/docs shape lints.
#![allow(
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::needless_pass_by_value,
    clippy::too_many_arguments,
    clippy::unnecessary_wraps,
    clippy::unused_self
)]

//! Python bindings for experimental PECOS components.
//!
//! Exposes `StabMps` (stabilizer + MPS hybrid), `Mast` (magic state
//! injection), and `StabMpsCompile` (compile-only tractability analysis)
//! from `pecos-simulators`, plus the Frontier and BP-trellis decoders,
//! via `PyO3`.

mod bp_trellis_bindings;
mod coherent_idle_channel;
mod compile_bindings;
mod decoder_specs;
mod eeg_bindings;
mod frontier_bindings;
mod mast_bindings;
mod sim_neo_bindings;
mod stab_mps_bindings;
pub mod stabmps_builder;

use pecos_core::Angle64;
use pecos_simulators::stab_tn::stab_mps::{MeasurementMode, StabMpsStats};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySet, PyTuple};
use std::cell::OnceCell;

pub(crate) fn stab_mps_stats_to_dict(py: Python<'_>, stats: &StabMpsStats) -> PyResult<Py<PyDict>> {
    let result = PyDict::new(py);
    result.set_item("total_nonclifford", stats.total_nonclifford)?;
    result.set_item("single_site", stats.single_site)?;
    result.set_item("multi_disent", stats.multi_disent)?;
    result.set_item("deferred_disent_bypass", stats.deferred_disent_bypass)?;
    result.set_item("numerical_redetect", stats.numerical_redetect)?;
    result.set_item("multi_std", stats.multi_std)?;
    result.set_item("multi_std_add", stats.multi_std_add)?;
    result.set_item("multi_std_cascade", stats.multi_std_cascade)?;
    result.set_item(
        "signed_eigenstate_candidates",
        stats.signed_eigenstate_candidates,
    )?;
    result.set_item("stabilizer", stats.stabilizer)?;
    result.set_item("ofd_in_span", stats.ofd_in_span)?;
    result.set_item("ofd_new_dim", stats.ofd_new_dim)?;
    result.set_item("ofd_in_span_std", stats.ofd_in_span_std)?;
    result.set_item("ofd_in_span_single", stats.ofd_in_span_single)?;
    result.set_item("ofd_in_span_disent", stats.ofd_in_span_disent)?;
    Ok(result.unbind())
}

pub(crate) fn parse_measurement_mode(value: &str) -> PyResult<MeasurementMode> {
    match value {
        "exact" => Ok(MeasurementMode::Exact),
        "pragmatic" => Ok(MeasurementMode::Pragmatic),
        "lazy" => Ok(MeasurementMode::Lazy),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "measurement must be one of: 'exact', 'pragmatic', 'lazy'",
        )),
    }
}

/// One validated `run_gate` operand, as native qubit indices.
#[derive(Clone, Copy)]
pub(crate) enum GateTarget {
    Single(usize),
    Pair(usize, usize),
}

/// A validated `run_gate` location: its target and whether the caller wrote a
/// single qubit as a 1-tuple, so the result key keeps the caller's shape.
#[derive(Clone, Copy)]
pub(crate) struct ValidatedLocation {
    pub(crate) target: GateTarget,
    one_tuple: bool,
}

impl ValidatedLocation {
    fn single(qubit: usize, one_tuple: bool) -> Self {
        Self {
            target: GateTarget::Single(qubit),
            one_tuple,
        }
    }
}

/// Validate every `run_gate` location before any gate is applied.
///
/// Normalizes each location (an integer or 1-tuple is a single qubit, a
/// 2-tuple is a pair), checks bounds with `check_qubit` and pair distinctness,
/// and rejects sets that mix singles with pairs or use a qubit in more than one
/// location. Returns native targets; nothing after validation touches the
/// caller's set or location objects again.
pub(crate) fn validate_gate_locations(
    symbol: &str,
    locations: &Bound<'_, PyAny>,
    check_qubit: impl Fn(isize) -> PyResult<usize>,
) -> PyResult<Vec<ValidatedLocation>> {
    let locations = locations.cast::<PySet>()?;
    // Snapshot the members before converting any of them: a conversion can run
    // caller code (`__index__`) that mutates the set. For an exact `set`, taking
    // the snapshot runs no caller code; a subclass's `__iter__` may run, and any
    // error it raises propagates (PyO3's own set iterator would panic instead).
    let locations = locations
        .try_iter()?
        .collect::<PyResult<Vec<Bound<'_, PyAny>>>>()?;
    let mut validated = Vec::with_capacity(locations.len());
    let mut qubits = Vec::with_capacity(2 * locations.len());
    for location in &locations {
        let location = if let Ok(tuple) = location.cast::<PyTuple>() {
            match tuple.len() {
                1 => {
                    let qubit = check_qubit(tuple.get_item(0)?.extract()?)?;
                    qubits.push(qubit);
                    ValidatedLocation::single(qubit, true)
                }
                2 => {
                    let first = check_qubit(tuple.get_item(0)?.extract()?)?;
                    let second = check_qubit(tuple.get_item(1)?.extract()?)?;
                    if first == second {
                        return Err(PyValueError::new_err(
                            "Two-qubit gate requires distinct qubit locations",
                        ));
                    }
                    qubits.extend([first, second]);
                    ValidatedLocation {
                        target: GateTarget::Pair(first, second),
                        one_tuple: false,
                    }
                }
                _ => return Err(PyValueError::new_err("Gate location must be 1 or 2 qubits")),
            }
        } else {
            let qubit = check_qubit(location.extract()?)?;
            qubits.push(qubit);
            ValidatedLocation::single(qubit, false)
        };
        validated.push(location);
    }

    let pairs = validated
        .iter()
        .filter(|location| matches!(location.target, GateTarget::Pair(..)))
        .count();
    if pairs != 0 && pairs != validated.len() {
        return Err(PyValueError::new_err(format!(
            "{symbol} locations mix 1-qubit and 2-qubit entries"
        )));
    }
    let dups = pecos_core::duplicate_qubits(qubits);
    if !dups.is_empty() {
        return Err(PyValueError::new_err(format!(
            "{symbol} requires distinct qubits; duplicated qubits: {dups:?}"
        )));
    }
    Ok(validated)
}

/// Apply `apply` to every validated target in order, then build the result dict.
///
/// Each value is keyed by a native copy of its location in the caller's shape
/// (an int, a 1-tuple, or a pair of ints). These keys hash and compare equal to
/// the caller's locations without calling their `__hash__` or `__eq__`, so after
/// the first mutation only `apply` itself can fail.
pub(crate) fn apply_all(
    py: Python<'_>,
    locations: &[ValidatedLocation],
    mut apply: impl FnMut(GateTarget) -> PyResult<Option<u8>>,
) -> PyResult<Py<PyDict>> {
    let values = locations
        .iter()
        .map(|location| apply(location.target))
        .collect::<PyResult<Vec<_>>>()?;
    let output = PyDict::new(py);
    for (location, value) in locations.iter().zip(values) {
        let Some(value) = value else { continue };
        match (location.target, location.one_tuple) {
            (GateTarget::Single(qubit), true) => output.set_item((qubit,), value)?,
            (GateTarget::Single(qubit), false) => output.set_item(qubit, value)?,
            (GateTarget::Pair(a, b), _) => output.set_item((a, b), value)?,
        }
    }
    Ok(output.unbind())
}

/// Caller parameters of one gate call, each read from Python at most once.
///
/// Every location in a batch dispatches the same symbol through the same arm,
/// and each arm reads its parameters before it mutates the simulator. The first
/// location therefore converts (or rejects) the angle before any mutation, and
/// later locations reuse the native value, so a caller `__float__` cannot fail
/// or change its answer partway through a batch.
pub(crate) struct GateParams<'a, 'py> {
    params: Option<&'a Bound<'py, PyDict>>,
    angle: OnceCell<Angle64>,
}

impl<'a, 'py> GateParams<'a, 'py> {
    pub(crate) fn new(params: Option<&'a Bound<'py, PyDict>>) -> Self {
        Self {
            params,
            angle: OnceCell::new(),
        }
    }

    /// The `"angle"` parameter, in radians.
    pub(crate) fn angle(&self, gate_name: &str) -> PyResult<Angle64> {
        if let Some(&angle) = self.angle.get() {
            return Ok(angle);
        }
        let angle = extract_angle(self.params, gate_name)?;
        Ok(*self.angle.get_or_init(|| angle))
    }
}

fn extract_angle(params: Option<&Bound<'_, PyDict>>, gate_name: &str) -> PyResult<Angle64> {
    let params = params.ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "{gate_name} requires params with 'angle'"
        ))
    })?;
    let py_any = params.get_item("angle")?.ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "{gate_name} requires an 'angle' parameter"
        ))
    })?;
    let radians: f64 = py_any.extract().map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Expected a float 'angle' parameter for {gate_name}"
        ))
    })?;
    Angle64::try_from_radians(radians)
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
}

#[pymodule]
fn pecos_rslib_exp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The Python distribution version from pyproject.toml, injected by build.rs. The crate
    // version (CARGO_PKG_VERSION) is a different number -- it rides the Rust workspace train.
    m.add("__version__", env!("PECOS_PYTHON_VERSION"))?;

    decoder_specs::register(m)?;
    m.add_class::<bp_trellis_bindings::PyBpTrellisDecoder>()?;
    m.add_class::<bp_trellis_bindings::PyBpTrellisResult>()?;
    m.add_class::<bp_trellis_bindings::PyBpTrellisNoPath>()?;
    m.add_class::<bp_trellis_bindings::PyBpTrellisObservableFlips>()?;
    m.add_class::<frontier_bindings::PyFrontierDecoder>()?;
    m.add_class::<frontier_bindings::PyFrontierCommitteeDecoder>()?;
    m.add_class::<frontier_bindings::PyFrontierResult>()?;
    m.add_class::<frontier_bindings::PyFrontierNoPath>()?;
    m.add_class::<frontier_bindings::PyFrontierFallback>()?;
    m.add_class::<frontier_bindings::PyFrontierCommitteeResult>()?;
    m.add_class::<frontier_bindings::PyFrontierObservableFlips>()?;
    m.add_class::<stab_mps_bindings::PyStabMps>()?;
    m.add_class::<mast_bindings::PyMast>()?;
    m.add_class::<compile_bindings::PyStabMpsCompile>()?;
    m.add_class::<sim_neo_bindings::PySimNeoBuilder>()?;
    m.add_class::<sim_neo_bindings::PyStabMpsBuilder>()?;
    m.add_class::<sim_neo_bindings::PyNoiseModelBuilder>()?;
    m.add_function(wrap_pyfunction!(sim_neo_bindings::py_sim_neo, m)?)?;
    m.add_function(wrap_pyfunction!(
        sim_neo_bindings::neo_fallback_native_gates,
        m
    )?)?;
    m.add_class::<sim_neo_bindings::PyMonteCarloBuilder>()?;
    m.add_function(wrap_pyfunction!(sim_neo_bindings::monte_carlo, m)?)?;
    m.add_class::<sim_neo_bindings::PyPathEnumerationBuilder>()?;
    m.add_function(wrap_pyfunction!(sim_neo_bindings::path_enumeration, m)?)?;
    m.add_class::<sim_neo_bindings::PySubsetSimulationBuilder>()?;
    m.add_class::<sim_neo_bindings::PySubsetResult>()?;
    m.add_function(wrap_pyfunction!(sim_neo_bindings::subset_simulation, m)?)?;
    m.add_function(wrap_pyfunction!(sim_neo_bindings::stab_mps, m)?)?;
    m.add_function(wrap_pyfunction!(sim_neo_bindings::depolarizing, m)?)?;
    m.add_class::<sim_neo_bindings::PyStateVecBuilder>()?;
    m.add_class::<sim_neo_bindings::PyStabilizerBuilder>()?;
    m.add_function(wrap_pyfunction!(sim_neo_bindings::statevec, m)?)?;
    m.add_function(wrap_pyfunction!(sim_neo_bindings::stabilizer, m)?)?;
    m.add_class::<sim_neo_bindings::PyMeasSamplingBuilder>()?;
    m.add_class::<sim_neo_bindings::PyRawMeasurementResult>()?;
    m.add_function(wrap_pyfunction!(sim_neo_bindings::meas_sampling, m)?)?;
    m.add_class::<sim_neo_bindings::PyFaultCatalog>()?;
    m.add_class::<sim_neo_bindings::PyFaultCountPmf>()?;
    m.add_class::<sim_neo_bindings::PyStratifiedEstimate>()?;
    m.add_class::<sim_neo_bindings::PyFaultLocation>()?;
    m.add_class::<sim_neo_bindings::PyFaultAlternative>()?;
    m.add_class::<sim_neo_bindings::PyFaultConfiguration>()?;
    m.add_class::<sim_neo_bindings::PyFaultConfigurationIter>()?;
    m.add_function(wrap_pyfunction!(sim_neo_bindings::fault_catalog, m)?)?;
    // DEM generation functions
    m.add_function(wrap_pyfunction!(eeg_bindings::exact_detection_rates, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::exact_pairwise_rates, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::coherent_dem_exact, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::coherent_dem_decomposed, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::exact_correlation_table, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::correlation_matching_dem, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::noise_characterization, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::compress_noise, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::perturbative_dem, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::perturbative_dem_events, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::eeg_summary, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::eeg_event_diagnostics, m)?)?;
    m.add_function(wrap_pyfunction!(eeg_bindings::eeg_per_detector, m)?)?;
    Ok(())
}
