// Copyright 2025 The PECOS Developers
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

// PyO3 requires specific signatures for Python bindings that conflict with these lints:
// - Dunder methods like __eq__, __hash__ must take &self (not self)
// - Python arguments must be owned types (Vec<T>, not &[T])
// - Py<Self> is the standard pattern for methods that need to return the same object
#![allow(clippy::trivially_copy_pass_by_ref)]
#![allow(clippy::needless_pass_by_value)]

//! Python bindings for quantum circuit representation.
//!
//! This module provides Python bindings for `DagCircuit`, `Gate`, `GateType`, and `QubitId`
//! from the pecos-quantum crate, along with result-tag resolution.

use crate::dtypes::AngleParam;
use crate::gate_registry_bindings::PyGateRegistry;
use pecos_core::circuit_diagram::{AngleUnit, DiagramRenderer, DiagramStyle};
use pecos_core::{Angle64, ChannelExpr, GateQubits, GateSignature, Pauli, TimeUnits};
use pecos_qec::fault_tolerance::circuit_definitions::{
    definitions_from_tick_circuit, tick_circuit_measurement_emission,
};
use pecos_qec::fault_tolerance::propagator::{
    GateNoiseKind, gate_noise_kind, is_supported_noop_or_metadata_gate,
};
use pecos_quantum::{
    Attribute, DagCircuit, DagWireError, Gate, GateType, PHYSICAL_DURATION_META_KEY, QubitId, Tick,
    TickCircuit, TickGateError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList};
use std::collections::BTreeSet;

type PyMixedPauliTerm = (f64, Vec<(String, usize)>);

fn diagram_style(
    color: bool,
    angle_unit: &str,
    show_measurement_ids: bool,
) -> PyResult<DiagramStyle> {
    let angle_unit = match angle_unit {
        "radians" => AngleUnit::Radians,
        "turns" => AngleUnit::Turns,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "angle_unit must be 'radians' or 'turns'",
            ));
        }
    };
    Ok(DiagramStyle::builder()
        .color(color)
        .angle_unit(angle_unit)
        .show_measurement_ids(show_measurement_ids)
        .build())
}

fn diagram_range(
    start: Option<isize>,
    stop: Option<isize>,
    len: usize,
) -> PyResult<Option<std::ops::Range<usize>>> {
    if start.is_none() && stop.is_none() {
        return Ok(None);
    }
    let bound = |value: Option<isize>, default: usize| -> PyResult<usize> {
        value.map_or(Ok(default), |value| {
            usize::try_from(value).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err("diagram range bounds must be non-negative")
            })
        })
    };
    Ok(Some(bound(start, 0)?..bound(stop, len)?))
}

fn render_diagram(renderer: &DiagramRenderer<'_>, format: &str) -> PyResult<String> {
    match format {
        "ascii" => Ok(renderer.ascii()),
        "unicode" => Ok(renderer.unicode()),
        "svg" => Ok(renderer.svg()),
        "tikz" => Ok(renderer.tikz()),
        "dot" => Ok(renderer.dot()),
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "format must be 'ascii', 'unicode', 'svg', 'tikz', or 'dot'",
        )),
    }
}

fn inspection_to_py(
    py: Python<'_>,
    snapshot: &pecos_quantum::CircuitInspection,
    include_html: bool,
) -> PyResult<Py<PyDict>> {
    let result = PyDict::new(py);
    result.set_item("format", "pecos_circuit_inspection_v1")?;
    result.set_item("svg", snapshot.svg())?;
    if include_html {
        result.set_item("html", snapshot.to_html())?;
    }
    let operations = PyList::empty(py);
    for operation in snapshot.operations() {
        let record = PyDict::new(py);
        record.set_item("id", &operation.id)?;
        let source = PyDict::new(py);
        match operation.source {
            pecos_quantum::InspectionSource::TickBatch { tick, batch } => {
                source.set_item("kind", "tick_batch")?;
                source.set_item("tick", tick)?;
                source.set_item("batch", batch)?;
            }
            pecos_quantum::InspectionSource::DagNode { node } => {
                source.set_item("kind", "dag_node")?;
                source.set_item("node", node)?;
            }
        }
        record.set_item("source", source)?;
        let gate = &operation.gate;
        record.set_item("gate_type", gate.gate_type.to_string())?;
        record.set_item(
            "qubits",
            gate.qubits.iter().map(|q| q.0).collect::<Vec<_>>(),
        )?;
        record.set_item(
            "measurement_ids",
            gate.meas_ids
                .iter()
                .map(|id| id.index())
                .collect::<Vec<_>>(),
        )?;
        record.set_item(
            "angles_radians",
            gate.angles
                .iter()
                .map(pecos_core::Angle::to_radians)
                .collect::<Vec<_>>(),
        )?;
        // Decimal strings preserve the fixed-point u64 values in browser JSON.
        record.set_item(
            "angle_turn_fractions",
            gate.angles
                .iter()
                .map(|angle| angle.fraction().to_string())
                .collect::<Vec<_>>(),
        )?;
        record.set_item("params", gate.params.to_vec())?;
        record.set_item("has_channel_payload", gate.channel.is_some())?;
        let metadata = PyDict::new(py);
        for (key, value) in &operation.metadata {
            metadata.set_item(key, attribute_to_py(py, value))?;
        }
        record.set_item("metadata", metadata)?;
        operations.append(record)?;
    }
    result.set_item("operations", operations)?;
    Ok(result.unbind())
}

fn pauli_string_terms(pauli: &pecos_core::PauliString) -> Vec<(String, usize)> {
    pauli
        .paulis()
        .iter()
        .map(|(p, q)| {
            let label = match p {
                Pauli::I => "I",
                Pauli::X => "X",
                Pauli::Y => "Y",
                Pauli::Z => "Z",
            };
            (label.to_string(), q.index())
        })
        .collect()
}

fn mixed_pauli_terms(channel: &ChannelExpr) -> PyResult<Vec<PyMixedPauliTerm>> {
    match channel {
        ChannelExpr::Unitary(unitary) => {
            let pauli = unitary.clone().try_to_pauli_string().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "channel unitary is not representable as a Pauli operator",
                )
            })?;
            Ok(vec![(1.0, pauli_string_terms(&pauli))])
        }
        ChannelExpr::MixedUnitary(ops) => ops
            .iter()
            .map(|(prob, unitary)| {
                let pauli = unitary.clone().try_to_pauli_string().ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "mixed-unitary channel contains a non-Pauli unitary",
                    )
                })?;
                Ok((*prob, pauli_string_terms(&pauli)))
            })
            .collect(),
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "channel is not a Pauli mixed-unitary channel",
        )),
    }
}

fn validate_probability(name: &str, p: f64) -> PyResult<()> {
    if (0.0..=1.0).contains(&p) {
        Ok(())
    } else {
        Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must be in [0, 1], got {p}"
        )))
    }
}

/// Convert a Rust Attribute to a Python object.
fn attribute_to_py(py: Python<'_>, attr: &Attribute) -> Py<PyAny> {
    match attr {
        Attribute::Float(f) => f
            .into_pyobject(py)
            .expect("f64 to Python conversion failed")
            .into_any()
            .unbind(),
        Attribute::Int(i) => i
            .into_pyobject(py)
            .expect("i64 to Python conversion failed")
            .into_any()
            .unbind(),
        Attribute::String(s) => s
            .into_pyobject(py)
            .expect("String to Python conversion failed")
            .into_any()
            .unbind(),
        Attribute::Bool(b) => b
            .into_pyobject(py)
            .expect("bool to Python conversion failed")
            .to_owned()
            .into_any()
            .unbind(),
        Attribute::IntList(list) => list
            .into_pyobject(py)
            .expect("Vec<i64> to Python conversion failed")
            .into_any()
            .unbind(),
        Attribute::StringList(list) => list
            .into_pyobject(py)
            .expect("Vec<String> to Python conversion failed")
            .into_any()
            .unbind(),
        Attribute::Json(value) => {
            // Convert serde_json::Value to Python via JSON string
            let json_str = serde_json::to_string(value).unwrap_or_default();
            // Use Python's json.loads to parse it
            py.import("json")
                .and_then(|json_mod| json_mod.call_method1("loads", (json_str,)))
                .map_or_else(|_| py.None(), pyo3::Bound::unbind)
        }
    }
}

/// Convert a Python object to a Rust Attribute.
fn py_to_attribute(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Attribute> {
    // Try each type in order of specificity
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(Attribute::Bool(b));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(Attribute::Int(i));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(Attribute::Float(f));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(Attribute::String(s));
    }
    // Check for list types
    if obj.is_instance_of::<PyList>() {
        // Try to extract as list of ints
        if let Ok(int_list) = obj.extract::<Vec<i64>>() {
            return Ok(Attribute::IntList(int_list));
        }
        // Try to extract as list of strings
        if let Ok(str_list) = obj.extract::<Vec<String>>() {
            return Ok(Attribute::StringList(str_list));
        }
    }
    // Fall back to JSON for dicts and other complex types
    if obj.is_instance_of::<PyDict>() || obj.is_instance_of::<PyList>() {
        let json_mod = py.import("json")?;
        let json_str: String = json_mod.call_method1("dumps", (obj,))?.extract()?;
        let value: serde_json::Value = serde_json::from_str(&json_str).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Invalid JSON: {e}"))
        })?;
        return Ok(Attribute::Json(value));
    }

    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
        "Cannot convert {} to Attribute",
        obj.get_type().name()?
    )))
}

/// Convert a `BTreeMap` of attributes to a Python dict.
fn attrs_to_py_dict(
    py: Python<'_>,
    attrs: &std::collections::BTreeMap<String, Attribute>,
) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    for (key, value) in attrs {
        dict.set_item(key, attribute_to_py(py, value))?;
    }
    Ok(dict.into())
}

/// Convert a Python dict to a `BTreeMap` of attributes.
fn py_dict_to_attrs(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
) -> PyResult<std::collections::BTreeMap<String, Attribute>> {
    let mut attrs = std::collections::BTreeMap::new();
    for (key, value) in dict.iter() {
        let key_str: String = key.extract()?;
        let attr = py_to_attribute(py, &value)?;
        attrs.insert(key_str, attr);
    }
    Ok(attrs)
}

/// Python wrapper for `QubitId`.
#[pyclass(name = "QubitId", module = "pecos_rslib.quantum", from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyQubitId {
    inner: QubitId,
}

#[pymethods]
impl PyQubitId {
    /// Create a new `QubitId` from an integer.
    #[new]
    fn new(id: usize) -> Self {
        Self {
            inner: QubitId::from(id),
        }
    }

    /// Get the integer value of this qubit ID.
    fn __int__(&self) -> usize {
        usize::from(self.inner)
    }

    fn __repr__(&self) -> String {
        format!("QubitId({})", usize::from(self.inner))
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.inner.hash(&mut hasher);
        hasher.finish()
    }
}

impl From<QubitId> for PyQubitId {
    fn from(inner: QubitId) -> Self {
        Self { inner }
    }
}

impl From<PyQubitId> for QubitId {
    fn from(py_qubit: PyQubitId) -> Self {
        py_qubit.inner
    }
}

/// Python wrapper for `GateType`.
#[pyclass(name = "GateType", module = "pecos_rslib.quantum", from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyGateType {
    inner: GateType,
}

#[pymethods]
impl PyGateType {
    /// Whether this gate produces non-collapsing loss/leakage detection outcomes.
    fn is_detection(&self) -> bool {
        self.inner.is_detection()
    }

    /// Get the name of this gate type.
    #[getter]
    fn name(&self) -> String {
        format!("{}", self.inner)
    }

    fn __repr__(&self) -> String {
        format!("GateType.{}", self.inner)
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    // Common gate types as class attributes
    #[classattr]
    #[pyo3(name = "H")]
    fn h() -> Self {
        Self { inner: GateType::H }
    }

    #[classattr]
    #[pyo3(name = "X")]
    fn x() -> Self {
        Self { inner: GateType::X }
    }

    #[classattr]
    #[pyo3(name = "Y")]
    fn y() -> Self {
        Self { inner: GateType::Y }
    }

    #[classattr]
    #[pyo3(name = "Z")]
    fn z() -> Self {
        Self { inner: GateType::Z }
    }

    #[classattr]
    #[pyo3(name = "S")]
    fn s() -> Self {
        Self {
            inner: GateType::SZ,
        }
    }

    #[classattr]
    #[pyo3(name = "Sdg")]
    fn sdg() -> Self {
        Self {
            inner: GateType::SZdg,
        }
    }

    #[classattr]
    #[pyo3(name = "SX")]
    fn sx() -> Self {
        Self {
            inner: GateType::SX,
        }
    }

    #[classattr]
    #[pyo3(name = "SXdg")]
    fn sxdg() -> Self {
        Self {
            inner: GateType::SXdg,
        }
    }

    #[classattr]
    #[pyo3(name = "SY")]
    fn sy() -> Self {
        Self {
            inner: GateType::SY,
        }
    }

    #[classattr]
    #[pyo3(name = "SYdg")]
    fn sydg() -> Self {
        Self {
            inner: GateType::SYdg,
        }
    }

    #[classattr]
    #[pyo3(name = "T")]
    fn t() -> Self {
        Self { inner: GateType::T }
    }

    #[classattr]
    #[pyo3(name = "Tdg")]
    fn tdg() -> Self {
        Self {
            inner: GateType::Tdg,
        }
    }

    #[classattr]
    #[pyo3(name = "I")]
    fn i() -> Self {
        Self { inner: GateType::I }
    }

    #[classattr]
    #[pyo3(name = "CX")]
    fn cx() -> Self {
        Self {
            inner: GateType::CX,
        }
    }

    #[classattr]
    #[pyo3(name = "CY")]
    fn cy() -> Self {
        Self {
            inner: GateType::CY,
        }
    }

    #[classattr]
    #[pyo3(name = "CZ")]
    fn cz() -> Self {
        Self {
            inner: GateType::CZ,
        }
    }

    #[classattr]
    #[pyo3(name = "RX")]
    fn rx() -> Self {
        Self {
            inner: GateType::RX,
        }
    }

    #[classattr]
    #[pyo3(name = "RY")]
    fn ry() -> Self {
        Self {
            inner: GateType::RY,
        }
    }

    #[classattr]
    #[pyo3(name = "RZ")]
    fn rz() -> Self {
        Self {
            inner: GateType::RZ,
        }
    }

    #[classattr]
    #[pyo3(name = "RXX")]
    fn rxx() -> Self {
        Self {
            inner: GateType::RXX,
        }
    }

    #[classattr]
    #[pyo3(name = "RYY")]
    fn ryy() -> Self {
        Self {
            inner: GateType::RYY,
        }
    }

    #[classattr]
    #[pyo3(name = "RZZ")]
    fn rzz_attr() -> Self {
        Self {
            inner: GateType::RZZ,
        }
    }

    #[classattr]
    #[pyo3(name = "RXYXY2Q")]
    fn rxyxy2q_attr() -> Self {
        Self {
            inner: GateType::RXYXY2Q,
        }
    }

    #[classattr]
    #[pyo3(name = "RXY1Q")]
    fn rxy1q() -> Self {
        Self {
            inner: GateType::RXY1Q,
        }
    }

    #[classattr]
    #[pyo3(name = "U")]
    fn u() -> Self {
        Self { inner: GateType::U }
    }

    #[classattr]
    #[pyo3(name = "F")]
    fn f() -> Self {
        Self { inner: GateType::F }
    }

    #[classattr]
    #[pyo3(name = "Fdg")]
    fn fdg() -> Self {
        Self {
            inner: GateType::Fdg,
        }
    }

    #[classattr]
    #[pyo3(name = "SXX")]
    fn sxx() -> Self {
        Self {
            inner: GateType::SXX,
        }
    }

    #[classattr]
    #[pyo3(name = "SXXdg")]
    fn sxxdg() -> Self {
        Self {
            inner: GateType::SXXdg,
        }
    }

    #[classattr]
    #[pyo3(name = "SYY")]
    fn syy() -> Self {
        Self {
            inner: GateType::SYY,
        }
    }

    #[classattr]
    #[pyo3(name = "SYYdg")]
    fn syydg() -> Self {
        Self {
            inner: GateType::SYYdg,
        }
    }

    #[classattr]
    #[pyo3(name = "SZZ")]
    fn szz() -> Self {
        Self {
            inner: GateType::SZZ,
        }
    }

    #[classattr]
    #[pyo3(name = "SZZdg")]
    fn szzdg() -> Self {
        Self {
            inner: GateType::SZZdg,
        }
    }

    #[classattr]
    #[pyo3(name = "SWAP")]
    fn swap() -> Self {
        Self {
            inner: GateType::SWAP,
        }
    }

    #[classattr]
    #[pyo3(name = "CH")]
    fn ch() -> Self {
        Self {
            inner: GateType::CH,
        }
    }

    #[classattr]
    #[pyo3(name = "CCX")]
    fn ccx() -> Self {
        Self {
            inner: GateType::CCX,
        }
    }

    #[classattr]
    #[pyo3(name = "MeasureX")]
    fn mx() -> Self {
        Self {
            inner: GateType::MX,
        }
    }

    #[classattr]
    #[pyo3(name = "Measure")]
    fn mz() -> Self {
        Self {
            inner: GateType::MZ,
        }
    }

    #[classattr]
    #[pyo3(name = "MeasureZ")]
    fn measure_z() -> Self {
        Self::mz()
    }

    #[classattr]
    #[pyo3(name = "MeasureFree")]
    fn mz_free() -> Self {
        Self {
            inner: GateType::MeasureFree,
        }
    }

    #[classattr]
    #[pyo3(name = "PrepX")]
    fn px() -> Self {
        Self {
            inner: GateType::PX,
        }
    }

    #[classattr]
    #[pyo3(name = "Prep")]
    fn pz() -> Self {
        Self {
            inner: GateType::PZ,
        }
    }

    #[classattr]
    #[pyo3(name = "QAlloc")]
    fn qalloc() -> Self {
        Self {
            inner: GateType::QAlloc,
        }
    }

    #[classattr]
    #[pyo3(name = "QFree")]
    fn qfree() -> Self {
        Self {
            inner: GateType::QFree,
        }
    }

    #[classattr]
    #[pyo3(name = "TrackedPauliMeta")]
    fn tracked_pauli_meta() -> Self {
        Self {
            inner: GateType::TrackedPauliMeta,
        }
    }

    #[classattr]
    #[pyo3(name = "MeasCrosstalkGlobalPayload")]
    fn meas_crosstalk_global_payload() -> Self {
        Self {
            inner: GateType::MeasCrosstalkGlobalPayload,
        }
    }

    #[classattr]
    #[pyo3(name = "MeasCrosstalkLocalPayload")]
    fn meas_crosstalk_local_payload() -> Self {
        Self {
            inner: GateType::MeasCrosstalkLocalPayload,
        }
    }

    #[classattr]
    #[pyo3(name = "Custom")]
    fn custom() -> Self {
        Self {
            inner: GateType::Custom,
        }
    }
}

/// Whether a gate is transparent to Pauli propagation.
#[pyfunction(name = "is_supported_noop_or_metadata_gate")]
fn py_is_supported_noop_or_metadata_gate(gate_type: PyGateType) -> bool {
    is_supported_noop_or_metadata_gate(gate_type.inner)
}

impl From<GateType> for PyGateType {
    fn from(inner: GateType) -> Self {
        Self { inner }
    }
}

impl From<PyGateType> for GateType {
    fn from(py_gate: PyGateType) -> Self {
        py_gate.inner
    }
}

/// Python wrapper for `Gate`.
#[pyclass(name = "Gate", module = "pecos_rslib.quantum", from_py_object)]
#[derive(Clone)]
pub struct PyGate {
    inner: Gate,
}

#[pymethods]
impl PyGate {
    /// Create a new gate.
    ///
    /// # Arguments
    ///
    /// * `gate_type` - The type of gate
    /// * `params` - Gate parameters (angles, etc.)
    /// * `qubits` - Qubit IDs the gate acts on
    #[new]
    #[pyo3(signature = (gate_type, params=None, qubits=None))]
    fn new(
        gate_type: PyGateType,
        params: Option<Vec<f64>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let params = params.unwrap_or_default();
        let qubits: Vec<QubitId> = qubits
            .unwrap_or_default()
            .into_iter()
            .map(QubitId::from)
            .collect();
        // For Python API, params are passed as radians for rotation gates
        // Split them into angles and other params based on gate type
        let angle_count = gate_type.inner.angle_arity();
        let angles: Vec<Angle64> = params
            .iter()
            .take(angle_count)
            .map(|&r| Angle64::try_from_radians(r))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        let other_params: Vec<f64> = params.into_iter().skip(angle_count).collect();
        let inner = Gate::try_new(gate_type.inner, angles, other_params, qubits)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
        Ok(Self { inner })
    }

    /// Get the gate type.
    #[getter]
    fn gate_type(&self) -> PyGateType {
        PyGateType {
            inner: self.inner.gate_type,
        }
    }

    /// Get the non-angle parameters (e.g., duration for Idle gate).
    #[getter]
    fn params(&self) -> Vec<f64> {
        self.inner.params.to_vec()
    }

    /// Get the rotation angles in radians.
    #[getter]
    fn angles(&self) -> Vec<f64> {
        self.inner
            .angles
            .iter()
            .map(pecos_core::Angle::to_radians)
            .collect()
    }

    /// Get the qubits this gate acts on.
    #[getter]
    fn qubits(&self) -> Vec<usize> {
        self.inner.qubits.iter().map(|q| usize::from(*q)).collect()
    }

    /// Measurement result identities (one per qubit for measurement gates, empty otherwise).
    #[getter]
    fn meas_ids(&self) -> Vec<usize> {
        self.inner.meas_ids.iter().map(|mr| mr.index()).collect()
    }

    /// Check if this is a single-qubit gate.
    fn is_single_qubit(&self) -> bool {
        self.inner.is_single_qubit()
    }

    /// Check if this is a two-qubit gate.
    fn is_two_qubit(&self) -> bool {
        self.inner.is_two_qubit()
    }

    /// Check if this gate carries a channel payload.
    fn is_channel(&self) -> bool {
        self.inner.is_channel()
    }

    /// Return a Pauli mixed-unitary channel payload as `(probability, terms)`.
    ///
    /// Each term is a list of `(pauli, qubit)` pairs. Identity terms are
    /// represented by an empty list. Non-Pauli channels raise `ValueError`.
    fn channel_mixed_pauli_terms(&self) -> PyResult<Vec<PyMixedPauliTerm>> {
        let channel = self.inner.channel_expr().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("gate does not carry a channel payload")
        })?;
        mixed_pauli_terms(channel)
    }

    // Factory methods for common gates

    /// Create a Hadamard gate.
    #[staticmethod]
    fn h(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::h(&qubits),
        }
    }

    /// Create an X gate.
    #[staticmethod]
    fn x(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::x(&qubits),
        }
    }

    /// Create a Y gate.
    #[staticmethod]
    fn y(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::y(&qubits),
        }
    }

    /// Create a Z gate.
    #[staticmethod]
    fn z(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::z(&qubits),
        }
    }

    /// Create an Identity gate.
    #[staticmethod]
    fn i(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::i(&qubits),
        }
    }

    /// Create an SX gate (sqrt-X).
    #[staticmethod]
    fn sx(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::sx(&qubits),
        }
    }

    /// Create an `SXdg` gate (sqrt-X dagger).
    #[staticmethod]
    fn sxdg(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::sxdg(&qubits),
        }
    }

    /// Create an SY gate (sqrt-Y).
    #[staticmethod]
    fn sy(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::sy(&qubits),
        }
    }

    /// Create an `SYdg` gate (sqrt-Y dagger).
    #[staticmethod]
    fn sydg(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::sydg(&qubits),
        }
    }

    /// Create a CX (CNOT) gate.
    #[staticmethod]
    fn cx(pairs: Vec<(usize, usize)>) -> Self {
        Self {
            inner: Gate::cx(&pairs),
        }
    }

    /// Create a CY gate.
    #[staticmethod]
    fn cy(pairs: Vec<(usize, usize)>) -> Self {
        Self {
            inner: Gate::cy(&pairs),
        }
    }

    /// Create a CZ gate.
    #[staticmethod]
    fn cz(pairs: Vec<(usize, usize)>) -> Self {
        Self {
            inner: Gate::cz(&pairs),
        }
    }

    /// Create an RX gate.
    #[staticmethod]
    fn rx(angle: AngleParam, qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::rx(angle.0, &qubits),
        }
    }

    /// Create an RY gate.
    #[staticmethod]
    fn ry(angle: AngleParam, qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::ry(angle.0, &qubits),
        }
    }

    /// Create an RZ gate.
    #[staticmethod]
    fn rz(angle: AngleParam, qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::rz(angle.0, &qubits),
        }
    }

    /// Create an RXX gate.
    #[staticmethod]
    fn rxx(angle: AngleParam, pairs: Vec<(usize, usize)>) -> Self {
        Self {
            inner: Gate::rxx(angle.0, &pairs),
        }
    }

    /// Create an RYY gate.
    #[staticmethod]
    fn ryy(angle: AngleParam, pairs: Vec<(usize, usize)>) -> Self {
        Self {
            inner: Gate::ryy(angle.0, &pairs),
        }
    }

    /// Create an RZZ gate.
    #[staticmethod]
    #[pyo3(name = "rzz")]
    fn rzz_gate(angle: AngleParam, pairs: Vec<(usize, usize)>) -> Self {
        Self {
            inner: Gate::rzz(angle.0, &pairs),
        }
    }

    /// Create an RXYXY2Q gate.
    #[staticmethod]
    fn rxyxy2q(theta: AngleParam, phi: AngleParam, pairs: Vec<(usize, usize)>) -> Self {
        Self {
            inner: Gate::rxyxy2q(theta.0, phi.0, &pairs),
        }
    }

    /// Create an RXY1Q gate.
    #[staticmethod]
    fn rxy1q(theta: AngleParam, phi: AngleParam, qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::rxy1q(theta.0, phi.0, &qubits),
        }
    }

    /// Create a U gate.
    #[staticmethod]
    #[pyo3(name = "u")]
    fn u_gate(theta: AngleParam, phi: AngleParam, lam: AngleParam, qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::u(theta.0, phi.0, lam.0, &qubits),
        }
    }

    /// Create a Measure gate.
    #[staticmethod]
    fn mx(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::mx(&qubits),
        }
    }

    /// Create a Measure gate.
    #[staticmethod]
    fn mz(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::mz(&qubits),
        }
    }

    /// Create a `QAlloc` gate.
    #[staticmethod]
    fn qalloc(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::qalloc(&qubits),
        }
    }

    /// Create a `QFree` gate.
    #[staticmethod]
    fn qfree(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::qfree(&qubits),
        }
    }

    /// Create a `MeasureFree` gate.
    #[staticmethod]
    fn mz_free(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::mz_free(&qubits),
        }
    }

    /// Create a PZ (preparation/reset) gate.
    #[staticmethod]
    fn px(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::px(&qubits),
        }
    }

    /// Create a PZ (preparation/reset) gate.
    #[staticmethod]
    fn pz(qubits: Vec<usize>) -> Self {
        Self {
            inner: Gate::pz(&qubits),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Gate({}, params={:?}, qubits={:?})",
            self.inner.gate_type,
            self.inner.params,
            self.inner
                .qubits
                .iter()
                .map(|q| usize::from(*q))
                .collect::<Vec<_>>()
        )
    }
}

impl From<Gate> for PyGate {
    fn from(inner: Gate) -> Self {
        Self { inner }
    }
}

impl From<PyGate> for Gate {
    fn from(py_gate: PyGate) -> Self {
        py_gate.inner
    }
}

// Exception for cycle errors
pyo3::create_exception!(
    pecos_rslib,
    DagCircuitWouldCycleError,
    pyo3::exceptions::PyException
);

/// Resolve `(node, qubit)` measurement refs from `mz()` against the circuit.
///
/// Plain ints are rejected: a bare int is ambiguous between a node index and
/// a measurement id, and silently reinterpreting it is how annotations end up
/// referencing the wrong measurement. The tuple is resolved against the gate
/// it names, so a stale or foreign ref raises instead of resolving to nonsense.
fn extract_dag_meas_refs(
    circuit: &DagCircuit,
    list: &Bound<'_, pyo3::types::PyList>,
) -> PyResult<Vec<pecos_quantum::MeasRef>> {
    list.iter()
        .map(|item| {
            let (node, qubit): (usize, usize) = item.extract().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(
                    "measurements must be (node, qubit) tuples from mz(); plain ints are \
                     not accepted because a bare index does not identify a measurement",
                )
            })?;
            let refs = circuit.meas_refs(node).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "measurement ref (node={node}, qubit={qubit}) does not name a \
                     measurement gate in this circuit; pass refs returned by mz()"
                ))
            })?;
            refs.into_iter()
                .find(|r| r.qubit.index() == qubit)
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "measurement gate at node {node} does not measure qubit {qubit}; \
                         pass refs returned by mz()"
                    ))
                })
        })
        .collect()
}

/// Python wrapper for `DagCircuit`.
///
/// A directed acyclic graph representation of a quantum circuit where nodes are gates
/// and edges are qubit wires flowing between gates.
#[pyclass(name = "DagCircuit", module = "pecos_rslib.quantum", from_py_object)]
#[derive(Clone)]
pub struct PyDagCircuit {
    pub(crate) inner: DagCircuit,
}

#[pymethods]
impl PyDagCircuit {
    /// Create a new empty circuit.
    #[new]
    fn new() -> Self {
        Self {
            inner: DagCircuit::new(),
        }
    }

    /// Create a new circuit with pre-allocated capacity.
    #[staticmethod]
    fn with_capacity(gates: usize, wires: usize) -> Self {
        Self {
            inner: DagCircuit::with_capacity(gates, wires),
        }
    }

    /// Add an unwired gate, leaving append heads and the metadata target unchanged.
    ///
    /// Returns the node index of the newly added gate.
    fn add_gate(&mut self, gate: PyGate) -> PyResult<usize> {
        self.inner
            .try_add_gate(gate.inner)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
    }

    /// Remove a gate from the circuit.
    ///
    /// Bridges its incoming and outgoing qubit wires and repairs append state.
    /// Returns the removed gate if it existed.
    fn remove_gate(&mut self, node: usize) -> Option<PyGate> {
        self.inner.remove_gate(node).map(PyGate::from)
    }

    /// Get the gate at a node.
    fn gate(&self, node: usize) -> Option<PyGate> {
        self.inner.gate(node).cloned().map(PyGate::from)
    }

    /// Returns the number of gates in the circuit.
    fn gate_count(&self) -> usize {
        self.inner.gate_count()
    }

    /// Returns all node indices in the circuit.
    fn nodes(&self) -> Vec<usize> {
        self.inner.nodes()
    }

    /// Connect two gates with a qubit wire.
    ///
    /// Creates an edge from `from_node` to `to_node` representing the given qubit
    /// flowing between the gates.
    ///
    /// Returns the edge ID of the new wire.
    ///
    /// Raises `DagCircuitWouldCycleError` for cycles, `ValueError` for duplicate
    /// wires or missing gates. Gate removal already bridges incident wires.
    fn connect(&mut self, from_node: usize, to_node: usize, qubit: usize) -> PyResult<usize> {
        self.inner
            .connect(from_node, to_node, QubitId::from(qubit))
            .map_err(|error| match error {
                DagWireError::WouldCycle(_) => {
                    PyErr::new::<DagCircuitWouldCycleError, _>(error.to_string())
                }
                _ => pyo3::exceptions::PyValueError::new_err(error.to_string()),
            })
    }

    /// Connect two gates on all shared qubits.
    ///
    /// Returns a list of (qubit, `edge_id`) pairs for each connection made.
    fn connect_all(&mut self, from_node: usize, to_node: usize) -> PyResult<Vec<(usize, usize)>> {
        self.inner
            .connect_all(from_node, to_node)
            .map(|connections| {
                connections
                    .into_iter()
                    .map(|(q, e)| (usize::from(q), e))
                    .collect()
            })
            .map_err(|error| match error {
                DagWireError::WouldCycle(_) => {
                    PyErr::new::<DagCircuitWouldCycleError, _>(error.to_string())
                }
                _ => pyo3::exceptions::PyValueError::new_err(error.to_string()),
            })
    }

    /// Remove a wire by its edge ID.
    ///
    /// This manual edit leaves append heads unchanged. Later gate removal
    /// follows the remaining incoming wires, even if the chain is disconnected.
    /// Returns the qubit that was carried by this wire.
    fn remove_wire(&mut self, edge_id: usize) -> Option<usize> {
        self.inner.remove_wire(edge_id).map(usize::from)
    }

    /// Returns the number of wires in the circuit.
    fn wire_count(&self) -> usize {
        self.inner.wire_count()
    }

    /// Returns the qubit carried by a wire.
    fn wire_qubit(&self, edge_id: usize) -> Option<usize> {
        self.inner.wire_qubit(edge_id).map(usize::from)
    }

    /// Returns all wires as (from, to, qubit) tuples.
    fn wires(&self) -> Vec<(usize, usize, usize)> {
        self.inner
            .wires()
            .into_iter()
            .map(|(f, t, q)| (f, t, usize::from(q)))
            .collect()
    }

    /// Returns incoming wires to a gate as (`edge_id`, qubit) pairs.
    fn incoming_wires(&self, node: usize) -> Vec<(usize, usize)> {
        self.inner
            .incoming_wires(node)
            .into_iter()
            .map(|(e, q)| (e, usize::from(q)))
            .collect()
    }

    /// Returns outgoing wires from a gate as (`edge_id`, qubit) pairs.
    fn outgoing_wires(&self, node: usize) -> Vec<(usize, usize)> {
        self.inner
            .outgoing_wires(node)
            .into_iter()
            .map(|(e, q)| (e, usize::from(q)))
            .collect()
    }

    /// Returns the predecessor gate for a specific qubit input.
    fn predecessor_on_qubit(&self, node: usize, qubit: usize) -> Option<usize> {
        self.inner.predecessor_on_qubit(node, QubitId::from(qubit))
    }

    /// Returns the successor gate for a specific qubit output.
    fn successor_on_qubit(&self, node: usize, qubit: usize) -> Option<usize> {
        self.inner.successor_on_qubit(node, QubitId::from(qubit))
    }

    /// Returns all predecessor gates.
    fn predecessors(&self, node: usize) -> Vec<usize> {
        self.inner.predecessors(node)
    }

    /// Returns all successor gates.
    fn successors(&self, node: usize) -> Vec<usize> {
        self.inner.successors(node)
    }

    /// Returns the circuit depth (longest path from any root to any leaf).
    fn depth(&self) -> usize {
        self.inner.depth()
    }

    /// Returns the circuit width (number of unique qubits used).
    fn width(&self) -> usize {
        self.inner.width()
    }

    /// Returns all unique qubits used in the circuit.
    fn qubits(&self) -> Vec<usize> {
        self.inner.qubits().into_iter().map(usize::from).collect()
    }

    /// Returns the count of single-qubit gates.
    fn single_qubit_gate_count(&self) -> usize {
        self.inner.single_qubit_gate_count()
    }

    /// Returns the count of two-qubit gates.
    fn two_qubit_gate_count(&self) -> usize {
        self.inner.two_qubit_gate_count()
    }

    /// Returns the count of gates of a specific type.
    fn gate_type_count(&self, gate_type: PyGateType) -> usize {
        self.inner.gate_type_count(gate_type.inner)
    }

    /// Returns gates in topological order.
    fn topological_order(&self) -> Vec<usize> {
        self.inner.topological_order()
    }

    /// Returns circuit layers (gates that can execute in parallel).
    fn layers(&self) -> Vec<Vec<usize>> {
        self.inner.layers().collect()
    }

    /// Returns the root gates (gates with no incoming wires).
    fn roots(&self) -> Vec<usize> {
        self.inner.roots()
    }

    /// Returns the leaf gates (gates with no outgoing wires).
    fn leaves(&self) -> Vec<usize> {
        self.inner.leaves()
    }

    /// Returns all gates acting on a specific qubit.
    fn gates_on_qubit(&self, qubit: usize) -> Vec<usize> {
        self.inner.gates_on_qubit(QubitId::from(qubit))
    }

    /// Returns gates acting on a specific qubit in topological order.
    fn qubit_timeline(&self, qubit: usize) -> Vec<usize> {
        self.inner.qubit_timeline(QubitId::from(qubit))
    }

    /// Returns all wires carrying a specific qubit.
    fn wires_for_qubit(&self, qubit: usize) -> Vec<usize> {
        self.inner.wires_for_qubit(QubitId::from(qubit))
    }

    // --- Builder Methods ---
    //
    // These methods provide a fluent API for building circuits, matching
    // the simulator APIs. Each method returns self for method chaining.

    /// Apply a Hadamard gate.
    fn h(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.h(&qubits);
        slf
    }

    /// Apply a Pauli-X gate.
    fn x(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.x(&qubits);
        slf
    }

    /// Apply a Pauli-Y gate.
    fn y(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.y(&qubits);
        slf
    }

    /// Apply a Pauli-Z gate.
    fn z(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.z(&qubits);
        slf
    }

    /// Apply a sqrt(X) gate.
    fn sx(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.sx(&qubits);
        slf
    }

    /// Apply a sqrt(X)-dagger gate.
    fn sxdg(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.sxdg(&qubits);
        slf
    }

    /// Apply a sqrt(Z) gate (S gate).
    fn sz(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.sz(&qubits);
        slf
    }

    /// Apply a sqrt(Z)-dagger gate (S-dagger gate).
    fn szdg(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.szdg(&qubits);
        slf
    }

    /// Apply a T gate (fourth root of Z).
    fn t(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.t(&qubits);
        slf
    }

    /// Apply a T-dagger gate.
    fn tdg(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.tdg(&qubits);
        slf
    }

    /// Apply a CNOT (CX) gate.
    ///
    /// Args:
    ///     pairs: List of (control, target) qubit pairs.
    fn cx(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> Py<Self> {
        slf.borrow_mut(py).inner.cx(&pairs);
        slf
    }

    /// Apply a CZ (controlled-Z) gate.
    ///
    /// Args:
    ///     pairs: List of (q1, q2) qubit pairs.
    fn cz(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> Py<Self> {
        slf.borrow_mut(py).inner.cz(&pairs);
        slf
    }

    /// Apply a sqrt(ZZ) gate.
    fn szz(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> Py<Self> {
        slf.borrow_mut(py).inner.szz(&pairs);
        slf
    }

    /// Apply a sqrt(ZZ)-dagger gate.
    fn szzdg(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> Py<Self> {
        slf.borrow_mut(py).inner.szzdg(&pairs);
        slf
    }

    /// Apply an RX rotation gate.
    ///
    /// Args:
    ///     theta: Rotation angle (angle64 or float radians).
    ///     qubits: List of qubits to rotate.
    fn rx(slf: Py<Self>, py: Python<'_>, theta: AngleParam, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.rx(theta.0, &qubits);
        slf
    }

    /// Apply an RY rotation gate.
    ///
    /// Args:
    ///     theta: Rotation angle (angle64 or float radians).
    ///     qubits: List of qubits to rotate.
    fn ry(slf: Py<Self>, py: Python<'_>, theta: AngleParam, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.ry(theta.0, &qubits);
        slf
    }

    /// Apply an RZ rotation gate.
    ///
    /// Args:
    ///     theta: Rotation angle (angle64 or float radians).
    ///     qubits: List of qubits to rotate.
    fn rz(slf: Py<Self>, py: Python<'_>, theta: AngleParam, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.rz(theta.0, &qubits);
        slf
    }

    /// Apply an RZZ rotation gate.
    ///
    /// Args:
    ///     theta: Rotation angle (angle64 or float radians).
    ///     pairs: List of (q1, q2) qubit pairs.
    fn rzz(
        slf: Py<Self>,
        py: Python<'_>,
        theta: AngleParam,
        pairs: Vec<(usize, usize)>,
    ) -> Py<Self> {
        slf.borrow_mut(py).inner.rzz(theta.0, &pairs);
        slf
    }

    /// Apply an idle gate with a specified duration.
    ///
    /// Idle gates represent waiting time on qubits, useful for noise modeling.
    /// Duration is in abstract time units - interpretation depends on your noise model.
    ///
    /// Args:
    ///     duration: Duration as `TimeUnits`, `Nanoseconds` (deprecated), or integer.
    ///     qubits: List of qubits to idle.
    fn idle(
        slf: Py<Self>,
        py: Python<'_>,
        duration: &Bound<'_, PyAny>,
        qubits: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        // Try to extract as PyTimeUnits, PyNanoseconds (deprecated), or u64
        let units = if let Ok(py_tu) = duration.extract::<PyTimeUnits>() {
            py_tu.inner
        } else if let Ok(py_ns) = duration.extract::<PyNanoseconds>() {
            // Deprecated: treat nanoseconds value as time units directly
            TimeUnits::new(py_ns.ns)
        } else if let Ok(raw) = duration.extract::<u64>() {
            TimeUnits::new(raw)
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "duration must be TimeUnits, Nanoseconds, or an integer",
            ));
        };
        slf.borrow_mut(py).inner.idle(units, &qubits);
        Ok(slf)
    }

    /// Measure qubits in the Z basis.
    ///
    /// Returns a list of `(node, qubit)` tuples that can be passed to
    /// `detector()` and `observable()`.
    ///
    /// Example:
    ///     >>> dag = `DagCircuit()`
    ///     >>> ms = dag.mz([0, 1])
    ///     >>> dag.detector(ms)
    fn mz(slf: &Bound<'_, Self>, qubits: Vec<usize>) -> PyResult<Vec<(usize, usize)>> {
        let refs = slf
            .borrow_mut()
            .inner
            .try_mz(&qubits)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
        Ok(refs.iter().map(|r| (r.node, r.qubit.index())).collect())
    }

    /// Measure and free qubits (destructive measurement).
    fn mz_free(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .inner
            .try_mz_free(&qubits)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
        Ok(slf)
    }

    /// Prepare qubits in the |0> state (Z-basis preparation).
    fn pz(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.pz(&qubits);
        slf
    }

    /// Allocate qubits in the |0> state.
    fn qalloc(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.qalloc(&qubits);
        slf
    }

    /// Free/deallocate qubits.
    fn qfree(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> Py<Self> {
        slf.borrow_mut(py).inner.qfree(&qubits);
        slf
    }

    // ==================== Annotations ====================

    /// Annotate a detector: measurements whose XOR should be deterministic.
    ///
    /// Args:
    ///     measurements: List of measurement refs from `mz()` (tuples of
    ///         `(node, qubit)`), or plain node indices.
    ///     label: Optional label string.
    ///
    /// Returns:
    ///     The zero-based detector definition id: the number of preceding detector annotations.
    ///
    /// Example:
    ///     >>> ms = dag.mz([0, 1])
    ///     >>> dag.detector(ms, `label="Z_0` `Z_1`")
    #[pyo3(signature = (measurements, label=None))]
    fn detector(
        &mut self,
        measurements: &Bound<'_, pyo3::types::PyList>,
        label: Option<String>,
    ) -> PyResult<usize> {
        let refs = extract_dag_meas_refs(&self.inner, measurements)?;
        let definition_id = self.inner.detectors().count();
        let result = if let Some(l) = label {
            self.inner.detector_labeled(&l, &refs)
        } else {
            self.inner.detector(&refs)
        };
        result
            .map(|_| definition_id)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
    }

    /// Annotate a logical observable: measurements whose XOR gives a logical outcome.
    ///
    /// Args:
    ///     measurements: List of measurement refs from `mz()` (tuples of
    ///         `(node, qubit)`), or plain node indices.
    ///     label: Optional label string.
    ///
    /// Returns:
    ///     The zero-based observable definition id: the number of preceding observable annotations.
    #[pyo3(signature = (measurements, label=None))]
    fn observable(
        &mut self,
        measurements: &Bound<'_, pyo3::types::PyList>,
        label: Option<String>,
    ) -> PyResult<usize> {
        let refs = extract_dag_meas_refs(&self.inner, measurements)?;
        let definition_id = self.inner.observables().count();
        let result = if let Some(l) = label {
            self.inner.observable_labeled(&l, &refs)
        } else {
            self.inner.observable(&refs)
        };
        result
            .map(|_| definition_id)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
    }

    /// Place a tracked-Pauli annotation at this point in the circuit.
    ///
    /// Only faults BEFORE this annotation can flip the operator.
    /// Accepts a `PauliString`, which supports `PauliString.X(0) & PauliString.Z(1)`.
    ///
    /// Args:
    ///     pauli: A `PauliString` to track.
    ///     label: Optional label string.
    ///
    /// Returns:
    ///     The zero-based tracked-Pauli id: the number of preceding tracked-Pauli
    ///     annotations. It is not an index into ``annotations()``.
    ///
    /// Example:
    ///     >>> from pecos import PauliString
    ///     >>> dag.tracked_pauli(PauliString.Z(0) & PauliString.Z(1))
    #[pyo3(signature = (pauli, label=None))]
    fn tracked_pauli(
        &mut self,
        pauli: &crate::pauli_bindings::PauliString,
        label: Option<String>,
    ) -> usize {
        let tracked_id = self.inner.tracked_paulis().count();
        if let Some(l) = label {
            self.inner.tracked_pauli_labeled(&l, pauli.inner.clone());
        } else {
            self.inner.tracked_pauli(pauli.inner.clone());
        }
        tracked_id
    }

    /// Resolve a measurement id to ("X" or "Z", qubit).
    /// Raises ValueError if the identity cannot be resolved to a measurement record.
    fn measured_pauli(&self, meas_id: &Bound<'_, PyAny>) -> PyResult<(String, usize)> {
        let meas_id = crate::pauli_bindings::extract_usize_index(meas_id, "meas_id")?;
        self.inner
            .measured_pauli(pecos_core::MeasId::from_raw(meas_id))
            .map(|(pauli, qubit)| {
                (
                    crate::pauli_bindings::Pauli(pauli).__str__().to_owned(),
                    qubit.index(),
                )
            })
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }

    /// Resolve IDs in one circuit scan to ("X" or "Z", qubit), aligned with the input.
    /// Preserves input order and duplicates; raises ValueError for the first unresolved ID.
    fn measured_paulis(&self, meas_ids: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<(String, usize)>> {
        let meas_ids: Vec<_> = meas_ids
            .iter()
            .enumerate()
            .map(|(i, value)| {
                crate::pauli_bindings::extract_usize_index(value, format_args!("meas_ids[{i}]"))
            })
            .collect::<PyResult<_>>()?;
        let ids: Vec<_> = meas_ids
            .iter()
            .copied()
            .map(pecos_core::MeasId::from_raw)
            .collect();
        let measured = self
            .inner
            .measured_paulis(&ids)
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        Ok(measured
            .into_iter()
            .map(|(pauli, qubit)| {
                (
                    crate::pauli_bindings::Pauli(pauli).__str__().to_owned(),
                    qubit.index(),
                )
            })
            .collect())
    }

    /// Get all annotations as a list of dicts.
    ///
    /// Each dict has "kind" and "label". Tracked Paulis have "pauli";
    /// readouts have stored "measurement_ids". This method does not resolve IDs.
    fn annotations(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyList>> {
        let list = pyo3::types::PyList::empty(py);

        for ann in self.inner.annotations() {
            let dict = pyo3::types::PyDict::new(py);
            let kind_str = match &ann.kind {
                pecos_quantum::AnnotationKind::Detector { .. } => "detector",
                pecos_quantum::AnnotationKind::Observable { .. } => "observable",
                pecos_quantum::AnnotationKind::TrackedPauli { .. } => "tracked_pauli",
            };
            dict.set_item("kind", kind_str)?;
            match &ann.kind {
                pecos_quantum::AnnotationKind::Detector {
                    measurement_ids, ..
                }
                | pecos_quantum::AnnotationKind::Observable { measurement_ids } => {
                    let ids: Vec<usize> = measurement_ids.iter().map(|id| id.index()).collect();
                    dict.set_item("measurement_ids", ids)?;
                }
                pecos_quantum::AnnotationKind::TrackedPauli { pauli } => {
                    let ps = crate::pauli_bindings::PauliString {
                        inner: pauli.clone(),
                    };
                    dict.set_item("pauli", ps.into_pyobject(py)?)?;
                }
            }
            dict.set_item("label", &ann.label)?;
            list.append(dict)?;
        }

        Ok(list.unbind())
    }

    // ==================== Metadata ====================

    /// Add metadata to the tail of auto-wired insertion history.
    /// Pass replacements take the original gate's place in this history.
    ///
    /// Args:
    ///     key: The attribute name.
    ///     value: The attribute value.
    fn meta(
        slf: Py<Self>,
        py: Python<'_>,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Py<Self>> {
        let attr = py_to_attribute(py, value)?;
        slf.borrow_mut(py).inner.meta(key, attr);
        Ok(slf)
    }

    /// Add multiple metadata attributes to the tail of auto-wired insertion history.
    /// Pass replacements take the original gate's place in this history.
    ///
    /// Args:
    ///     attrs: A dictionary of attribute names to values.
    fn metas(slf: Py<Self>, py: Python<'_>, attrs: &Bound<'_, PyDict>) -> PyResult<Py<Self>> {
        let attrs_map = py_dict_to_attrs(py, attrs)?;
        slf.borrow_mut(py).inner.metas(attrs_map);
        Ok(slf)
    }

    // --- Attributes ---

    /// Get all circuit-level attributes as a dictionary.
    ///
    /// Returns:
    ///     A dictionary of attribute name to value.
    fn attrs(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        attrs_to_py_dict(py, self.inner.attrs())
    }

    /// Get a circuit-level attribute by key.
    ///
    /// Args:
    ///     key: The attribute name.
    ///
    /// Returns:
    ///     The attribute value, or None if not found.
    fn get_attr(&self, py: Python<'_>, key: &str) -> Option<Py<PyAny>> {
        self.inner
            .get_attr(key)
            .map(|attr| attribute_to_py(py, attr))
    }

    /// Set a circuit-level attribute.
    ///
    /// Args:
    ///     key: The attribute name.
    ///     value: The attribute value (int, float, str, bool, list of ints, list of strings, or dict).
    fn set_attr(&mut self, py: Python<'_>, key: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let attr = py_to_attribute(py, value)?;
        self.inner.set_attr(key, attr);
        Ok(())
    }

    /// Get all attributes on a gate.
    ///
    /// Args:
    ///     node: The gate node index.
    ///
    /// Returns:
    ///     A dictionary of attribute name to value, or None if the node doesn't exist.
    fn gate_attrs(&self, py: Python<'_>, node: usize) -> PyResult<Option<Py<PyDict>>> {
        match self.inner.gate_attrs(node) {
            Some(attrs) => Ok(Some(attrs_to_py_dict(py, attrs)?)),
            None => Ok(None),
        }
    }

    /// Get an attribute from a gate.
    ///
    /// Args:
    ///     node: The gate node index.
    ///     key: The attribute name.
    ///
    /// Returns:
    ///     The attribute value, or None if not found.
    fn get_gate_attr(&self, py: Python<'_>, node: usize, key: &str) -> Option<Py<PyAny>> {
        self.inner
            .get_gate_attr(node, key)
            .map(|attr| attribute_to_py(py, attr))
    }

    /// Set an attribute on a gate.
    ///
    /// Args:
    ///     node: The gate node index.
    ///     key: The attribute name.
    ///     value: The attribute value.
    ///
    /// Returns:
    ///     True if the gate exists, False otherwise.
    fn set_gate_attr(
        &mut self,
        py: Python<'_>,
        node: usize,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let attr = py_to_attribute(py, value)?;
        Ok(self.inner.set_gate_attr(node, key, attr))
    }

    /// Set multiple attributes on a gate at once.
    ///
    /// Args:
    ///     node: The gate node index.
    ///     attrs: A dictionary of attribute names to values.
    ///
    /// Returns:
    ///     True if the gate exists, False otherwise.
    fn set_gate_attrs(
        &mut self,
        py: Python<'_>,
        node: usize,
        attrs: &Bound<'_, PyDict>,
    ) -> PyResult<bool> {
        let attrs_map = py_dict_to_attrs(py, attrs)?;
        Ok(self.inner.set_gate_attrs(node, attrs_map))
    }

    /// Get all attributes on a wire.
    ///
    /// Args:
    ///     `edge_id`: The wire edge ID.
    ///
    /// Returns:
    ///     A dictionary of attribute name to value, or None if the wire doesn't exist.
    fn wire_attrs(&self, py: Python<'_>, edge_id: usize) -> PyResult<Option<Py<PyDict>>> {
        match self.inner.wire_attrs(edge_id) {
            Some(attrs) => Ok(Some(attrs_to_py_dict(py, attrs)?)),
            None => Ok(None),
        }
    }

    /// Get an attribute from a wire.
    ///
    /// Args:
    ///     `edge_id`: The wire edge ID.
    ///     key: The attribute name.
    ///
    /// Returns:
    ///     The attribute value, or None if not found.
    fn get_wire_attr(&self, py: Python<'_>, edge_id: usize, key: &str) -> Option<Py<PyAny>> {
        self.inner
            .get_wire_attr(edge_id, key)
            .map(|attr| attribute_to_py(py, attr))
    }

    /// Set an attribute on a wire.
    ///
    /// Args:
    ///     `edge_id`: The wire edge ID.
    ///     key: The attribute name.
    ///     value: The attribute value.
    ///
    /// Returns:
    ///     True if the wire exists, False otherwise.
    fn set_wire_attr(
        &mut self,
        py: Python<'_>,
        edge_id: usize,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let attr = py_to_attribute(py, value)?;
        Ok(self.inner.set_wire_attr(edge_id, key, attr))
    }

    /// Convert this `DagCircuit` to a `TickCircuit`.
    ///
    /// Gates are scheduled after their predecessors, keeping measurement
    /// emission order from the topological walk keyed by node index.
    /// Circuit-level and gate-level attributes are preserved.
    ///
    /// Returns:
    ///     A new `TickCircuit` with the same gates and measurement order.
    fn to_tick_circuit(&self) -> PyTickCircuit {
        PyTickCircuit {
            inner: TickCircuit::from(&self.inner),
        }
    }

    /// Render a wire diagram in dependency layers, not physical time.
    ///
    /// Formats: ascii, unicode, svg, tikz, dot. Color affects graphical
    /// formats only; text output contains no ANSI escape sequences.
    #[pyo3(signature = (format="svg", *, color=true, angle_unit="radians", start=None, stop=None, title=None, show_measurement_ids=false))]
    fn render(
        &self,
        format: &str,
        color: bool,
        angle_unit: &str,
        start: Option<isize>,
        stop: Option<isize>,
        title: Option<&str>,
        show_measurement_ids: bool,
    ) -> PyResult<String> {
        let style = diagram_style(color, angle_unit, show_measurement_ids)?;
        let length = if start.is_some() && stop.is_none() {
            self.inner.layers().count()
        } else {
            0
        };
        let range = diagram_range(start, stop, length)?;
        let renderer = if let Some(range) = range {
            self.inner
                .render_range(range, &style)
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?
        } else {
            self.inner.render_with(&style)
        };
        let renderer = if let Some(title) = title {
            renderer.with_title(title)
        } else {
            renderer
        };
        render_diagram(&renderer, format)
    }

    /// Return an owned inspection snapshot, optionally including standalone HTML.
    #[pyo3(signature = (*, color=true, angle_unit="radians", start=None, stop=None, show_measurement_ids=false, include_html=false))]
    fn inspect(
        &self,
        py: Python<'_>,
        color: bool,
        angle_unit: &str,
        start: Option<isize>,
        stop: Option<isize>,
        show_measurement_ids: bool,
        include_html: bool,
    ) -> PyResult<Py<PyDict>> {
        let style = diagram_style(color, angle_unit, show_measurement_ids)?;
        let length = self.inner.layers().count();
        let snapshot = if let Some(range) = diagram_range(start, stop, length)? {
            self.inner
                .inspect_range(range, &style)
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?
        } else {
            self.inner.inspect(&style)
        };
        inspection_to_py(py, &snapshot, include_html)
    }

    /// Return an ASCII wire diagram in dependency layers.
    fn to_ascii(&self) -> String {
        self.inner.to_ascii()
    }

    /// Return a Unicode wire diagram in dependency layers.
    fn to_unicode(&self) -> String {
        self.inner.to_unicode()
    }

    /// Return an SVG wire diagram in dependency layers.
    fn to_svg(&self) -> String {
        self.inner.to_svg()
    }

    /// Return TikZ source; no TeX compiler is invoked.
    fn to_tikz(&self) -> String {
        self.inner.to_tikz()
    }

    /// Return DOT source for the wire diagram, not the original DAG edges.
    fn to_dot(&self) -> String {
        self.inner.to_dot()
    }

    /// Display the circuit as SVG in notebooks.
    #[pyo3(name = "_repr_svg_")]
    fn repr_svg(&self) -> String {
        self.inner.to_svg()
    }

    fn __repr__(&self) -> String {
        format!(
            "DagCircuit(gates={}, wires={}, depth={}, width={})",
            self.inner.gate_count(),
            self.inner.wire_count(),
            self.inner.depth(),
            self.inner.width()
        )
    }
}

// Qubit conflict exception
pyo3::create_exception!(
    pecos_rslib,
    GateSignatureMismatchError,
    pyo3::exceptions::PyValueError
);

pyo3::create_exception!(
    pecos_rslib,
    QubitConflictError,
    pyo3::exceptions::PyValueError
);

// Keep generic broadcasting and Python request preparation on the same arity rules.
fn gate_qubit_chunks(gate_type: GateType, qubits: &[usize]) -> PyResult<Vec<&[usize]>> {
    let arity = gate_type.quantum_arity();
    let variable = gate_type.is_crosstalk_payload()
        || matches!(gate_type, GateType::Channel | GateType::TrackedPauliMeta);
    if variable || arity == 0 {
        return Ok(vec![qubits]);
    }
    if qubits.is_empty() || !qubits.len().is_multiple_of(arity) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Gate '{gate_type:?}' requires {arity} qubit(s), got {} (not a valid multiple)",
            qubits.len()
        )));
    }
    Ok(qubits.chunks(arity).collect())
}

fn tick_gate_error_to_pyerr(err: TickGateError, tick_idx: Option<usize>) -> PyErr {
    match err {
        TickGateError::QubitConflict(mut err) => {
            if let Some(tick_idx) = tick_idx {
                err.tick_idx = Some(tick_idx);
            }
            PyErr::new::<QubitConflictError, _>(err.to_string())
        }
        TickGateError::InvalidGate {
            message,
            tick_idx: err_tick_idx,
        } => {
            let tick_idx = tick_idx.or(err_tick_idx);
            let msg = match tick_idx {
                Some(tick_idx) => format!("Invalid gate in tick {tick_idx}: {message}"),
                None => format!("Invalid gate: {message}"),
            };
            PyErr::new::<pyo3::exceptions::PyValueError, _>(msg)
        }
    }
}

/// Resolve `result_tags` on detector/observable JSON using the sound,
/// reorder-immune Guppy `result(tag, ...)` -> measurement binding recovered
/// from the executed lowered QIS program.
///
/// Python supplies the static lowered-program analysis. The measurement-count guard,
/// tag->record resolution, and unknown-tag validation are performed in Rust.
/// Returns the rewritten `(detectors_json, observables_json)` with
/// `result_tags` replaced by record offsets.
///
/// Args:
///     `detectors_json` / `observables_json`: detector/observable JSON.
///     `tag_to_ords`: tag occurrences in lowered execution order, with unsupported
///         occurrences represented as None and supported ones as measurement ordinals.
///     `static_meas_count`: certified lowered-program measurement count.
///     `source_meas_ids`: pre-runtime QIS measurement ids in source order.
///     `runtime_meas_ids`: stable measurement ids in runtime execution order.
///
/// Raises:
///     `ValueError`: on the measurement-count guard, an unknown tag, malformed
///         `result_tags`, or invalid JSON.
#[pyfunction]
#[pyo3(name = "resolve_result_tags_for_guppy")]
fn py_resolve_result_tags_for_guppy(
    detectors_json: &str,
    observables_json: &str,
    tag_to_ords: std::collections::BTreeMap<String, Vec<Option<usize>>>,
    static_meas_count: usize,
    source_meas_ids: Vec<usize>,
    runtime_meas_ids: Vec<usize>,
) -> PyResult<(String, String)> {
    use pecos_qec::fault_tolerance::dem_builder::resolve_result_tags;

    resolve_result_tags(
        detectors_json,
        observables_json,
        &tag_to_ords,
        static_meas_count,
        &source_meas_ids,
        &runtime_meas_ids,
    )
    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

// --- Time Unit Types ---

/// Python wrapper for nanosecond durations.
///
/// Deprecated: Prefer using `TimeUnits` with `TimeScale` for new code.
/// This type is kept for backwards compatibility.
#[pyclass(name = "Nanoseconds", module = "pecos_rslib", from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PyNanoseconds {
    /// Duration in nanoseconds.
    ns: u64,
}

#[pymethods]
impl PyNanoseconds {
    /// Create from nanoseconds.
    #[new]
    fn new(ns: u64) -> Self {
        Self { ns }
    }

    /// Create from nanoseconds.
    #[staticmethod]
    fn from_ns(ns: u64) -> Self {
        Self { ns }
    }

    /// Create from microseconds.
    #[staticmethod]
    fn from_us(us: u64) -> Self {
        Self { ns: us * 1_000 }
    }

    /// Create from milliseconds.
    #[staticmethod]
    fn from_ms(ms: u64) -> Self {
        Self { ns: ms * 1_000_000 }
    }

    /// Create from seconds.
    #[staticmethod]
    fn from_secs(secs: u64) -> Self {
        Self {
            ns: secs * 1_000_000_000,
        }
    }

    /// Get the duration in nanoseconds.
    fn as_ns(&self) -> u64 {
        self.ns
    }

    /// Get the duration in microseconds (truncated).
    fn as_us(&self) -> u64 {
        self.ns / 1_000
    }

    /// Get the duration in milliseconds (truncated).
    fn as_ms(&self) -> u64 {
        self.ns / 1_000_000
    }

    /// Get the duration in seconds (truncated).
    fn as_secs(&self) -> u64 {
        self.ns / 1_000_000_000
    }

    fn __repr__(&self) -> String {
        format!("Nanoseconds({})", self.ns)
    }

    fn __str__(&self) -> String {
        format!("{}ns", self.ns)
    }

    fn __int__(&self) -> u64 {
        self.ns
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.ns == other.ns
    }

    fn __lt__(&self, other: &Self) -> bool {
        self.ns < other.ns
    }

    fn __le__(&self, other: &Self) -> bool {
        self.ns <= other.ns
    }

    fn __gt__(&self, other: &Self) -> bool {
        self.ns > other.ns
    }

    fn __ge__(&self, other: &Self) -> bool {
        self.ns >= other.ns
    }

    fn __add__(&self, other: &Self) -> Self {
        Self {
            ns: self.ns + other.ns,
        }
    }

    fn __sub__(&self, other: &Self) -> Self {
        Self {
            ns: self.ns - other.ns,
        }
    }

    fn __mul__(&self, rhs: u64) -> Self {
        Self { ns: self.ns * rhs }
    }

    fn __hash__(&self) -> u64 {
        self.ns
    }
}

/// Python wrapper for `TimeUnits`.
///
/// Represents an abstract time duration in arbitrary units.
#[pyclass(name = "TimeUnits", module = "pecos_rslib", from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PyTimeUnits {
    inner: TimeUnits,
}

#[pymethods]
impl PyTimeUnits {
    /// Create a new time duration.
    #[new]
    fn new(units: u64) -> Self {
        Self {
            inner: TimeUnits::new(units),
        }
    }

    /// Get the duration as a u64.
    fn as_u64(&self) -> u64 {
        self.inner.as_u64()
    }

    fn __repr__(&self) -> String {
        format!("TimeUnits({})", self.inner.as_u64())
    }

    fn __str__(&self) -> String {
        format!("{} units", self.inner.as_u64())
    }

    fn __int__(&self) -> u64 {
        self.inner.as_u64()
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __lt__(&self, other: &Self) -> bool {
        self.inner < other.inner
    }

    fn __le__(&self, other: &Self) -> bool {
        self.inner <= other.inner
    }

    fn __gt__(&self, other: &Self) -> bool {
        self.inner > other.inner
    }

    fn __ge__(&self, other: &Self) -> bool {
        self.inner >= other.inner
    }

    fn __add__(&self, other: &Self) -> Self {
        Self {
            inner: self.inner + other.inner,
        }
    }

    fn __sub__(&self, other: &Self) -> Self {
        Self {
            inner: self.inner - other.inner,
        }
    }

    fn __mul__(&self, rhs: u64) -> Self {
        Self {
            inner: self.inner * rhs,
        }
    }

    fn __hash__(&self) -> u64 {
        self.inner.as_u64()
    }
}

impl From<TimeUnits> for PyTimeUnits {
    fn from(inner: TimeUnits) -> Self {
        Self { inner }
    }
}

impl From<PyTimeUnits> for TimeUnits {
    fn from(py_tu: PyTimeUnits) -> Self {
        py_tu.inner
    }
}

// --- TickCircuit bindings ---

/// Python wrapper for a single tick (parallel time slice).
#[pyclass(name = "Tick", module = "pecos_rslib.quantum")]
pub struct PyTick {
    inner: Tick,
}

#[pymethods]
impl PyTick {
    /// Get the number of stored gate batches in this tick.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Get the number of individual gate applications in this tick.
    fn gate_count(&self) -> usize {
        self.inner.gate_count()
    }

    /// Get the number of compatible gate batches in this tick.
    fn gate_batch_count(&self) -> usize {
        self.inner.gate_batch_count()
    }

    /// Check if the tick is empty.
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Get the stored gate batches in this tick as a list.
    fn gate_batches(&self) -> Vec<PyGate> {
        self.inner
            .gate_batches()
            .iter()
            .map(|g: &Gate| PyGate { inner: g.clone() })
            .collect()
    }

    /// Get metadata from a gate by index.
    fn get_gate_attr(&self, gate_idx: usize, key: &str, py: Python<'_>) -> Option<Py<PyAny>> {
        self.inner
            .get_gate_attr(gate_idx, key)
            .map(|attr| attribute_to_py(py, attr))
    }

    /// Return every attribute of a stored gate batch.
    fn gate_attrs(&self, gate_idx: usize, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let attrs = self
            .inner
            .gate_attrs(gate_idx)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        attrs_to_py_dict(py, &attrs)
    }

    /// Set metadata on a gate.
    fn set_gate_attr(
        &mut self,
        py: Python<'_>,
        gate_idx: usize,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let attr = py_to_attribute(py, value)?;
        self.inner.set_gate_attr(gate_idx, key, attr);
        Ok(())
    }

    /// Set multiple metadata attributes on a gate at once.
    fn set_gate_attrs(
        &mut self,
        py: Python<'_>,
        gate_idx: usize,
        attrs: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let attrs_map = py_dict_to_attrs(py, attrs)?;
        self.inner.set_gate_attrs(gate_idx, attrs_map);
        Ok(())
    }

    /// Get tick-level metadata.
    fn get_attr(&self, key: &str, py: Python<'_>) -> Option<Py<PyAny>> {
        self.inner
            .get_attr(key)
            .map(|attr| attribute_to_py(py, attr))
    }

    /// Set tick-level metadata.
    fn meta(&mut self, py: Python<'_>, key: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let attr = py_to_attribute(py, value)?;
        self.inner.set_attr(key, attr);
        Ok(())
    }

    /// Set multiple tick-level metadata attributes at once.
    fn metas(&mut self, py: Python<'_>, attrs: &Bound<'_, PyDict>) -> PyResult<()> {
        let attrs_map = py_dict_to_attrs(py, attrs)?;
        self.inner.set_attrs(attrs_map);
        Ok(())
    }

    /// Get the set of qubits used in this tick.
    ///
    /// Returns a sorted list of qubit IDs that are acted upon by gates in this tick.
    fn active_qubits(&self) -> Vec<usize> {
        self.inner
            .active_qubits()
            .into_iter()
            .map(|q| q.0)
            .collect()
    }

    /// Check if a specific qubit is used in this tick.
    fn uses_qubit(&self, qubit: usize) -> bool {
        self.inner.uses_qubit(QubitId::from(qubit))
    }

    /// Check if any of the given qubits are already in use in this tick.
    ///
    /// Returns a list of conflicting qubit IDs.
    fn find_conflicts(&self, qubits: Vec<usize>) -> Vec<PyQubitId> {
        let qubit_ids: Vec<QubitId> = qubits.into_iter().map(QubitId::from).collect();
        self.inner
            .find_conflicts(&qubit_ids)
            .into_iter()
            .map(|q| PyQubitId { inner: q })
            .collect()
    }

    /// Add a gate to this tick.
    ///
    /// Returns the index of the added gate within this tick.
    fn add_gate(&mut self, gate: &PyGate) -> PyResult<usize> {
        self.inner
            .try_add_gate(gate.inner.clone())
            .map_err(|e| tick_gate_error_to_pyerr(e, None))
    }

    /// Try to add a gate to this tick, returning an error if any qubit is already in use.
    ///
    /// Returns the gate index if successful.
    ///
    /// Raises:
    ///     `ValueError`: If any qubit in the gate is already used by another gate in this tick.
    fn try_add_gate(&mut self, gate: &PyGate) -> PyResult<usize> {
        self.inner
            .try_add_gate(gate.inner.clone())
            .map_err(|e| tick_gate_error_to_pyerr(e, None))
    }

    /// Remove all gates that use any of the specified qubits.
    ///
    /// Returns the number of gates removed.
    fn discard(&mut self, qubits: Vec<usize>) -> usize {
        let qubit_ids: Vec<QubitId> = qubits.into_iter().map(QubitId::from).collect();
        self.inner.discard(&qubit_ids)
    }

    /// Remove a specific gate by index.
    ///
    /// Returns the removed gate, or None if the index is out of bounds.
    fn remove_gate(&mut self, idx: usize) -> Option<PyGate> {
        self.inner.remove_gate(idx).map(|g| PyGate { inner: g })
    }

    fn __repr__(&self) -> String {
        format!("Tick(gates={})", self.inner.len())
    }
}

/// Python wrapper for `TickCircuit`.
///
/// A tick-based quantum circuit where each tick contains gates that
/// execute in parallel on non-overlapping qubits.
///
/// Use `tick()` to create a new tick and get a handle for adding gates.
#[pyclass(name = "TickCircuit", module = "pecos_rslib.quantum")]
pub struct PyTickCircuit {
    /// The underlying Rust TickCircuit.
    pub inner: TickCircuit,
}

#[pymethods]
impl PyTickCircuit {
    /// Create a new empty tick circuit.
    #[new]
    fn new() -> Self {
        Self {
            inner: TickCircuit::new(),
        }
    }

    /// Get the number of ticks (excluding trailing empty ticks).
    fn num_ticks(&self) -> usize {
        self.inner.num_ticks()
    }

    /// Get the total number of gates across all ticks.
    fn gate_count(&self) -> usize {
        self.inner.gate_count()
    }

    /// Get the total number of compatible gate batches across all ticks.
    fn gate_batch_count(&self) -> usize {
        self.inner.gate_batch_count()
    }

    /// Get the total number of measurement results produced so far.
    fn num_measurements(&self) -> usize {
        self.inner.num_measurements()
    }

    /// Return (qubit, optional measurement id) pairs in measurement emission order.
    fn measurement_emission(&self) -> Vec<(usize, Option<usize>)> {
        tick_circuit_measurement_emission(&self.inner)
            .into_iter()
            .map(|record| {
                (
                    record.qubit.index(),
                    record.meas_id.map(pecos_core::MeasId::index),
                )
            })
            .collect()
    }

    /// Return measurement-readout definitions resolved to absolute emission positions.
    ///
    /// Detector dictionaries always include the effective `fault_sector` (an opaque
    /// non-empty string, or `None` when unknown). With `measurement_classes`, labels
    /// are derived from parity-reduced support and explicit labels must agree; the
    /// result also includes the validated classes in emission order. Without classes,
    /// explicit labels pass through unchanged.
    /// Observable dictionaries include `reference` (integer 0 or 1) when
    /// metadata supplies a noiseless value, or `None` when absent.
    fn circuit_definitions(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let definitions = definitions_from_tick_circuit(&self.inner)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
        let result = PyDict::new(py);
        result.set_item("num_measurements", definitions.num_measurements)?;
        let classes = definitions
            .measurement_classes
            .map(|classes| {
                classes
                    .into_iter()
                    .map(|class| {
                        class
                            .map(|class| {
                                let entry = PyDict::new(py);
                                entry.set_item("block", class.block)?;
                                entry.set_item("family", class.family)?;
                                entry.set_item("round", class.round)?;
                                Ok::<_, PyErr>(entry)
                            })
                            .transpose()
                    })
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;
        if let Some(classes) = classes {
            result.set_item("measurement_classes", classes)?;
        }
        let detectors = PyList::empty(py);
        for detector in definitions.detectors {
            let entry = PyDict::new(py);
            entry.set_item("id", detector.id)?;
            entry.set_item("measurements", detector.measurements)?;
            entry.set_item("coords", detector.coords)?;
            entry.set_item("label", detector.label)?;
            entry.set_item("fault_sector", detector.fault_sector.as_deref())?;
            detectors.append(entry)?;
        }
        result.set_item("detectors", detectors)?;
        let observables = PyList::empty(py);
        for observable in definitions.observables {
            let entry = PyDict::new(py);
            entry.set_item("id", observable.id)?;
            entry.set_item("measurements", observable.measurements)?;
            entry.set_item("label", observable.label)?;
            entry.set_item("reference", observable.reference)?;
            observables.append(entry)?;
        }
        result.set_item("observables", observables)?;
        Ok(result.unbind())
    }

    /// Get the next tick index that will be allocated.
    fn next_tick_index(&self) -> usize {
        self.inner.next_tick_index()
    }

    /// Get a tick by index.
    fn get_tick(&self, idx: usize) -> Option<PyTick> {
        self.inner
            .get_tick(idx)
            .map(|t: &Tick| PyTick { inner: t.clone() })
    }

    /// Split a named gate's qubits into the applications used by generic insertion.
    /// Custom and variable-arity payload gates retain their complete qubit list.
    #[staticmethod]
    fn gate_locations(name: &str, qubits: Vec<usize>) -> PyResult<Vec<Vec<usize>>> {
        use std::str::FromStr;
        match GateType::from_str(name) {
            Ok(gate_type) => Ok(gate_qubit_chunks(gate_type, &qubits)?
                .into_iter()
                .map(<[usize]>::to_vec)
                .collect()),
            Err(_) => Ok(vec![qubits]),
        }
    }

    /// Commit a prepared tick after Python has classified all its batches.
    ///
    /// Updates insert only selected free batches. Other modes publish the complete
    /// prepared tick; replacement retains unrelated target tick attributes.
    /// Payload, conflict, bounds and signature checks precede mutation.
    #[pyo3(name = "_apply_tick")]
    fn apply_tick(
        &mut self,
        request: &Self,
        index: usize,
        mode: &str,
        gate_indices: Vec<usize>,
    ) -> PyResult<()> {
        let tick_count = self.inner.num_ticks();
        let source = request.inner.get_tick(0).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "request has 0 ticks; supply a request containing one tick",
            )
        })?;
        for (name, signature) in request.inner.gate_signatures() {
            self.inner
                .validate_gate_signature(name, signature.quantum_arity, signature.angle_arity)
                .map_err(|err| PyErr::new::<GateSignatureMismatchError, _>(err.to_string()))?;
        }
        let tick_index_error = || {
            let advice = if tick_count == 0 {
                "the circuit has no ticks; append or insert a tick before indexing".to_string()
            } else {
                format!("use an index below {tick_count}")
            };
            pyo3::exceptions::PyIndexError::new_err(format!(
                "tick index {index} is out of bounds for {tick_count} ticks; {advice}"
            ))
        };
        match mode {
            "append" => {
                let idx = self.inner.tick().index();
                *self.inner.get_tick_mut(idx).ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err("created tick is missing")
                })? = source.clone();
            }
            "insert" => {
                if index > self.inner.num_ticks() {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "tick insertion index {index} is out of bounds for {tick_count} ticks; insert at an index at most {tick_count}"
                    )));
                }
                let _ = self.inner.insert_tick(index);
                *self.inner.get_tick_mut(index).ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err("created tick is missing")
                })? = source.clone();
            }
            "replace" => {
                let tick = self
                    .inner
                    .get_tick_mut(index)
                    .ok_or_else(tick_index_error)?;
                let mut replacement = source.clone();
                for (key, value) in tick.tick_attrs() {
                    if key != "_symbol" && key != "_params" {
                        replacement.set_attr(key, value.clone());
                    }
                }
                *tick = replacement;
            }
            "update" => {
                let gates = gate_indices
                    .iter()
                    .map(|&idx| {
                        source.gate_batches().get(idx).cloned().ok_or_else(|| {
                            let count = source.gate_batches().len();
                            let advice = if count == 0 {
                                "the request has no gates; add a gate before indexing".to_string()
                            } else {
                                format!("use an index below {count}")
                            };
                            pyo3::exceptions::PyIndexError::new_err(format!(
                                "gate index {idx} is out of bounds for {count} gates; {advice}"
                            ))
                        })
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                let tick = self
                    .inner
                    .get_tick_mut(index)
                    .ok_or_else(tick_index_error)?;
                let inserted = tick
                    .try_add_gates(gates)
                    .map_err(|err| tick_gate_error_to_pyerr(err, Some(index)))?;
                for (from, to) in gate_indices.into_iter().zip(inserted) {
                    tick.set_gate_attrs(
                        to,
                        source
                            .gate_attrs(from)
                            .map(|(key, value)| (key.clone(), value.clone()))
                            .collect(),
                    );
                }
                // Python preflight has checked an occupied operation slot for
                // identity. Preserve its raw metadata on an identical repeat.
                if tick.get_attr("_symbol").is_none() {
                    for (key, value) in source.tick_attrs() {
                        tick.set_attr(key, value.clone());
                    }
                }
            }
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown tick commit mode {mode:?}; use append, insert, replace, or update"
                )));
            }
        }
        self.inner
            .import_signatures(request.inner.gate_signatures());
        Ok(())
    }

    /// Create a new tick and return a handle for adding gates.
    ///
    /// The tick acts as a mini-circuit where gates can be chained.
    fn tick(slf: Py<Self>, py: Python<'_>) -> PyTickHandle {
        PyTickHandle::new(slf, py)
    }

    /// Set circuit-level metadata.
    fn set_meta(
        slf: Py<Self>,
        py: Python<'_>,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let attr = py_to_attribute(py, value)?;
        slf.borrow_mut(py).inner.set_meta(key, attr);
        Ok(())
    }

    /// Set multiple circuit-level metadata attributes at once.
    fn metas(slf: Py<Self>, py: Python<'_>, attrs: &Bound<'_, PyDict>) -> PyResult<()> {
        let attrs_map = py_dict_to_attrs(py, attrs)?;
        slf.borrow_mut(py).inner.set_metas(attrs_map);
        Ok(())
    }

    /// Get circuit-level metadata.
    fn get_meta(&self, key: &str, py: Python<'_>) -> Option<Py<PyAny>> {
        self.inner
            .get_meta(key)
            .map(|attr| attribute_to_py(py, attr))
    }

    /// Add detector metadata using measurement-record offsets.
    ///
    /// This is the typed equivalent of appending to the circuit-level
    /// ``"detectors"`` JSON metadata list. Use ``detector(...)`` when you
    /// already have explicit measurement handles from this TickCircuit.
    #[pyo3(signature = (records, coords=None, label=None, detector_id=None, fault_sector=None))]
    fn add_detector(
        &mut self,
        records: Vec<i64>,
        coords: Option<Vec<f64>>,
        label: Option<String>,
        detector_id: Option<usize>,
        fault_sector: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let id = match detector_id {
            Some(id) => id,
            None => self
                .inner
                .next_detector_metadata_id()
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        };
        let fault_sector = fault_sector
            .map(|value| {
                value
                    .extract::<String>()
                    .map(serde_json::Value::String)
                    .map_err(|_| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "detector {id} fault_sector must be a non-empty string or null"
                        ))
                    })
            })
            .transpose()?;
        let fault_sector = pecos_quantum::parse_fault_sector(fault_sector.as_ref(), id)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        self.inner
            .add_detector_metadata(
                &records,
                coords.as_deref(),
                label.as_deref(),
                Some(id),
                fault_sector.as_deref(),
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Add observable metadata using measurement-record offsets.
    ///
    /// Standard observables live in the ``L<n>`` decoder ID space. A label of
    /// ``"L3"`` therefore selects observable id 3 unless ``observable_id`` is
    /// provided, in which case the two must agree. ``reference`` is the noiseless
    /// parity (integer 0 or 1), or None when unknown. It is stored, never applied.
    #[pyo3(signature = (records, observable_id=None, label=None, reference=None))]
    fn add_observable(
        &mut self,
        records: Vec<i64>,
        observable_id: Option<usize>,
        label: Option<String>,
        reference: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let reference = reference
            .map(|value| {
                if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "observable reference must be integer 0 or 1 or absent",
                    ));
                }
                value.extract::<u8>().map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err(
                        "observable reference must be integer 0 or 1 or absent",
                    )
                })
            })
            .transpose()?;
        self.inner
            .add_observable_metadata(&records, observable_id, label.as_deref(), reference)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    // --- Circuit manipulation ---

    /// Clear the circuit and start fresh.
    ///
    /// This completely replaces the circuit with a new empty instance.
    /// For performance-critical code, consider using `reset()` instead.
    fn clear(&mut self) {
        self.inner.clear();
    }

    /// Reset the circuit state while preserving allocated memory.
    ///
    /// This is faster than `clear()` when reusing the same circuit multiple times.
    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Reserve empty ticks in advance.
    ///
    /// Args:
    ///     n: The number of empty ticks to reserve.
    fn reserve_ticks(&mut self, n: usize) {
        self.inner.reserve_ticks(n);
    }

    /// Insert an empty tick at a specific position.
    ///
    /// All ticks at or after `idx` are shifted to the right.
    /// Returns a `TickHandle` to the newly inserted tick.
    ///
    /// Args:
    ///     idx: The position at which to insert the new tick.
    ///
    /// Raises:
    ///     `IndexError`: If `idx > num_ticks()`.
    fn insert_tick(slf: Py<Self>, py: Python<'_>, idx: usize) -> PyResult<PyTickHandle> {
        {
            let mut circuit = slf.borrow_mut(py);
            let num_ticks = circuit.inner.ticks().len();
            if idx > num_ticks {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "insert_tick index {idx} out of bounds for circuit with {num_ticks} ticks"
                )));
            }
            // Insert the tick
            let _ = circuit.inner.insert_tick(idx);
        }
        // Return a handle to the inserted tick
        Ok(PyTickHandle {
            circuit: slf,
            tick_idx: idx,
            last_gate_indices: Vec::new(),
        })
    }

    /// Get a handle to an existing tick for adding more gates.
    ///
    /// This allows adding gates to a tick that was previously created.
    ///
    /// Args:
    ///     idx: The index of the tick to get a handle for.
    ///
    /// Raises:
    ///     `IndexError`: If `idx >= num_ticks()`.
    fn tick_at(slf: Py<Self>, py: Python<'_>, idx: usize) -> PyResult<PyTickHandle> {
        {
            let circuit = slf.borrow(py);
            let num_ticks = circuit.inner.ticks().len();
            if idx >= num_ticks {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "tick_at index {idx} out of bounds for circuit with {num_ticks} ticks"
                )));
            }
        }
        Ok(PyTickHandle {
            circuit: slf,
            tick_idx: idx,
            last_gate_indices: Vec::new(),
        })
    }

    // --- Iteration helpers ---

    /// Get all qubits used in the circuit.
    ///
    /// Returns:
    ///     A list of qubit IDs used in the circuit.
    fn all_qubits(&self) -> Vec<usize> {
        self.inner
            .all_qubits()
            .into_iter()
            .map(usize::from)
            .collect()
    }

    /// Count gates by type across the entire circuit.
    ///
    /// Returns:
    ///     A dictionary mapping gate type names to counts.
    fn gate_counts_by_type(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let counts = self.inner.gate_counts_by_type();
        let dict = PyDict::new(py);
        for (gate_type, count) in counts {
            dict.set_item(format!("{gate_type:?}"), count)?;
        }
        Ok(dict.into())
    }

    /// Get all stored gate batches in the circuit as a list.
    ///
    /// Returns:
    ///     A list of (`tick_index`, gate) tuples.
    fn gate_batches(&self) -> Vec<(usize, PyGate)> {
        self.inner
            .iter_gate_batches_with_tick()
            .map(|(tick_idx, gate)| {
                (
                    tick_idx,
                    PyGate {
                        inner: gate.as_gate().clone(),
                    },
                )
            })
            .collect()
    }

    /// Remove all gates that use any of the specified qubits from a tick.
    ///
    /// Args:
    ///     qubits: List of qubit IDs. Gates using any of these qubits will be removed.
    ///     `tick_idx`: The index of the tick to modify.
    ///
    /// Returns:
    ///     The number of gates removed, or None if the tick index is out of bounds.
    ///
    /// Example:
    ///     >>> circuit = `TickCircuit()`
    ///     >>> circuit.tick().h(&[0]).x(&[1]).cx(2, 3)
    ///     >>> circuit.discard([0, 2], 0)  # Remove H on q0 and CX on q2,q3
    ///     2
    fn discard(&mut self, qubits: Vec<usize>, tick_idx: usize) -> Option<usize> {
        self.inner.discard(&qubits, tick_idx)
    }

    // --- Tick-level and gate-level metadata setters (by index) ---

    /// Clear QuantumCircuit operations while retaining unrelated tick metadata.
    #[pyo3(name = "_clear_tick")]
    fn clear_tick(&mut self, tick_idx: usize) {
        if let Some(tick) = self.inner.get_tick_mut(tick_idx) {
            let indices: Vec<_> = (0..tick.len()).collect();
            tick.remove_gates(&indices);
            tick.remove_attr("_symbol");
            tick.remove_attr("_params");
        }
    }

    /// Set tick-level metadata on a specific tick by index.
    ///
    /// Unlike `get_tick().meta()` which operates on a copy, this method
    /// modifies the tick in place.
    ///
    /// Args:
    ///     `tick_idx`: The index of the tick.
    ///     key: The metadata key.
    ///     value: The metadata value.
    ///
    /// Raises:
    ///     `IndexError`: If `tick_idx` is out of bounds.
    fn set_tick_meta(
        &mut self,
        py: Python<'_>,
        tick_idx: usize,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let attr = py_to_attribute(py, value)?;
        if let Some(tick) = self.inner.get_tick_mut(tick_idx) {
            tick.set_attr(key, attr);
            Ok(())
        } else {
            Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "tick index {tick_idx} out of bounds"
            )))
        }
    }

    /// Get tick-level metadata from a specific tick by index.
    ///
    /// Args:
    ///     `tick_idx`: The index of the tick.
    ///     key: The metadata key.
    ///
    /// Returns:
    ///     The metadata value, or None if not found or `tick_idx` is out of bounds.
    fn get_tick_meta(&self, py: Python<'_>, tick_idx: usize, key: &str) -> Option<Py<PyAny>> {
        self.inner
            .get_tick(tick_idx)
            .and_then(|tick| tick.get_attr(key))
            .map(|attr| attribute_to_py(py, attr))
    }

    /// Set gate-level metadata on a specific gate within a tick.
    ///
    /// Unlike `get_tick().set_gate_attr()` which operates on a copy, this method
    /// modifies the tick in place.
    ///
    /// Args:
    ///     `tick_idx`: The index of the tick.
    ///     `gate_idx`: The index of the gate within the tick.
    ///     key: The metadata key.
    ///     value: The metadata value.
    ///
    /// Raises:
    ///     `IndexError`: If `tick_idx` is out of bounds.
    fn set_gate_meta(
        &mut self,
        py: Python<'_>,
        tick_idx: usize,
        gate_idx: usize,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let attr = py_to_attribute(py, value)?;
        if let Some(tick) = self.inner.get_tick_mut(tick_idx) {
            tick.set_gate_attr(gate_idx, key, attr);
            Ok(())
        } else {
            Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "tick index {tick_idx} out of bounds"
            )))
        }
    }

    /// Get gate-level metadata from a specific gate within a tick.
    ///
    /// Args:
    ///     `tick_idx`: The index of the tick.
    ///     `gate_idx`: The index of the gate within the tick.
    ///     key: The metadata key.
    ///
    /// Returns:
    ///     The metadata value, or None if not found or indices are out of bounds.
    fn get_gate_meta(
        &self,
        py: Python<'_>,
        tick_idx: usize,
        gate_idx: usize,
        key: &str,
    ) -> Option<Py<PyAny>> {
        self.inner
            .get_tick(tick_idx)
            .and_then(|tick| tick.get_gate_attr(gate_idx, key))
            .map(|attr| attribute_to_py(py, attr))
    }

    /// Convert this `TickCircuit` to a `DagCircuit`.
    ///
    /// Gates are added in tick order, with qubit wires connecting
    /// consecutive gates on the same qubit.
    /// Circuit-level and gate-level attributes are preserved.
    ///
    /// Returns:
    ///     A new `DagCircuit` with the same gates and qubit wire connections.
    ///
    /// Raises:
    ///     ValueError: The circuit cannot be converted -- in practice, two
    ///         measurements sharing a `MeasId`.
    fn to_dag_circuit(&self) -> PyResult<PyDagCircuit> {
        let inner = DagCircuit::try_from(&self.inner)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
        Ok(PyDagCircuit { inner })
    }

    /// Lower Clifford-angle rotations to named Clifford gates.
    ///
    /// Replaces parameterized rotations at Clifford angles with their named
    /// equivalents: RZ(pi/2) -> SZ, RZ(pi) -> Z, RX(pi/2) -> SX, etc.
    ///
    /// Use this on circuits from QIS trace (Guppy/Selene) that use
    /// parameterized gates even for Clifford operations. Without this,
    /// stabilizer simulators may reject the circuit.
    ///
    /// Modifies the circuit in place.
    /// Set `preserve_gate_arity=True` when preparing noise analysis to retain
    /// two-qubit half-turns as physical two-qubit locations. The default also
    /// decomposes those rotations into independent one-qubit Pauli gates.
    #[pyo3(signature = (*, preserve_gate_arity=false))]
    fn lower_clifford_rotations(&mut self, preserve_gate_arity: bool) {
        use pecos_quantum::pass;
        if preserve_gate_arity {
            pass::lower_clifford_rotations_preserving_arity(&mut self.inner);
        } else {
            pass::lower_clifford_rotations(&mut self.inner);
        }
    }

    /// Remove unitary identity gates (`I` and zero-angle rotations).
    ///
    /// Modifies the circuit in place.
    fn strip_identities(&mut self) {
        use pecos_quantum::pass::{CircuitPass, StripIdentities};
        StripIdentities.apply_tick(&mut self.inner);
    }

    /// Remove explicit duration-carrying `Idle` gates only.
    ///
    /// This deliberately preserves `I`, the zero-duration `Idle`:
    /// functionally equivalent, but `Idle` is about time (what
    /// `fill_idle_gates()` inserts on inactive qubits) and `I` is about
    /// logic. Zero duration contributes zero idle noise, so idle stripping
    /// has nothing to remove; gate-noise models may still attach noise to
    /// `I`. Removing no-op gates is `strip_identities()`'s job.
    /// Modifies the circuit in place.
    fn strip_idles(&mut self) {
        use pecos_quantum::pass::{CircuitPass, StripIdles};
        StripIdles.apply_tick(&mut self.inner);
    }

    /// Cancel adjacent inverse gate pairs.
    ///
    /// This removes adjacent inverse pairs such as H-H, SX-SXdg, and SZZ-SZZdg
    /// when they act on the same qubits with no intervening operation on those
    /// qubits. Modifies the circuit in place.
    fn cancel_inverses(&mut self) {
        use pecos_quantum::pass::{CancelInverses, CircuitPass};
        CancelInverses.apply_tick(&mut self.inner);
    }

    /// Merge adjacent same-axis rotation gates.
    ///
    /// Consecutive rotations such as RZ(a) followed by RZ(b) on the same qubit
    /// become one RZ(a+b). Run lower_clifford_rotations() afterwards when
    /// special-angle rotations should become named Clifford gates.
    /// Modifies the circuit in place.
    fn merge_adjacent_rotations(&mut self) {
        use pecos_quantum::pass::{CircuitPass, MergeAdjacentRotations};
        MergeAdjacentRotations.apply_tick(&mut self.inner);
    }

    /// Run PECOS's local peephole optimizer.
    ///
    /// Currently recognizes small Clifford patterns such as H-conjugated
    /// two-qubit gates. Modifies the circuit in place.
    fn peephole_optimize(&mut self) {
        use pecos_quantum::pass::{CircuitPass, PeepholeOptimize};
        PeepholeOptimize.apply_tick(&mut self.inner);
    }

    /// Absorb redundant Z-diagonal gates next to Z preparations/measurements.
    ///
    /// Modifies the circuit in place.
    fn absorb_basis_gates(&mut self) {
        use pecos_quantum::pass::{AbsorbBasisGates, CircuitPass};
        AbsorbBasisGates.apply_tick(&mut self.inner);
    }

    /// Simplify adjacent single-qubit Clifford chains.
    ///
    /// Modifies the circuit in place.
    fn simplify_single_qubit_clifford_chains(&mut self) {
        use pecos_quantum::pass::{CircuitPass, SimplifySingleQubitCliffordChains};
        SimplifySingleQubitCliffordChains.apply_tick(&mut self.inner);
    }

    /// Assign MeasId to measurement gates that don't have them.
    ///
    /// Use on circuits from external sources (QIS trace, Stim import)
    /// that don't assign MeasId during construction.
    fn assign_missing_meas_ids(&mut self) {
        use pecos_quantum::pass::{AssignMissingMeasIds, CircuitPass};
        AssignMissingMeasIds.apply_tick(&mut self.inner);
    }

    /// Insert Idle gates after each two-qubit gate on both of its qubits.
    ///
    /// Models idle noise during two-qubit gate execution. The noise model
    /// applies RZ(p_idle * duration) when it encounters an Idle gate.
    ///
    /// Args:
    ///     duration: Idle time in abstract time units (default: 1.0).
    #[pyo3(signature = (duration=1.0))]
    fn insert_idle_after_two_qubit_gates(&mut self, duration: f64) {
        self.inner.insert_idle_after_two_qubit_gates(duration);
    }

    /// Insert identity gates for qubits not operated on during each tick.
    ///
    /// For each tick, qubits not involved in any gate get an identity (I)
    /// gate that receives `p1` noise. This matches Stim's convention of
    /// `DEPOLARIZE1` on idle qubits between ticks.
    fn fill_idle_gates(&mut self) {
        self.inner.fill_idle_gates();
    }

    /// Return a new circuit with explicit Pauli channel operations inserted.
    ///
    /// This compiles gate-triggered quantum noise into inline channel gates.
    /// Measurement readout noise is intentionally not represented here because
    /// it is classical outcome noise, not a quantum channel after measurement.
    #[pyo3(signature = (p1=0.0, p2=0.0, p_meas=0.0, p_prep=0.0))]
    fn with_noise(&self, p1: f64, p2: f64, p_meas: f64, p_prep: f64) -> PyResult<Self> {
        validate_probability("p1", p1)?;
        validate_probability("p2", p2)?;
        validate_probability("p_meas", p_meas)?;
        validate_probability("p_prep", p_prep)?;

        if p_meas > 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "TickCircuit.with_noise inserts quantum channel operations and cannot represent classical measurement readout noise; use sim_neo(...).noise(...) for p_meas",
            ));
        }

        if p1 > 0.0 || p2 > 0.0 || p_prep > 0.0 {
            for (tick_idx, gate) in self.inner.iter_gate_batches_with_tick() {
                match gate_noise_kind(gate.gate_type) {
                    GateNoiseKind::Prep
                    | GateNoiseKind::Single
                    | GateNoiseKind::Two
                    | GateNoiseKind::Measurement
                    | GateNoiseKind::Transparent => {}
                    GateNoiseKind::Error => {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Unsupported gate type {:?} at tick {tick_idx} for with_noise",
                            gate.gate_type
                        )));
                    }
                }
                if p2 > 0.0 && gate.gate_type.is_two_qubit() && !gate.qubits.len().is_multiple_of(2)
                {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "{:?} at tick {tick_idx} has {} qubits; expected pairs",
                        gate.gate_type,
                        gate.qubits.len()
                    )));
                }
            }
        }

        let mut noisy = self
            .inner
            .try_with_noise(&|gate: &Gate| -> Vec<ChannelExpr> {
                let mut channels = Vec::new();
                match gate_noise_kind(gate.gate_type) {
                    GateNoiseKind::Prep if p_prep > 0.0 => {
                        // Match pecos-qec's dem_builder/mem_builder.rs: PX errors are Z flips.
                        channels.extend(gate.qubits.iter().map(|q| {
                            if gate.gate_type == GateType::PX {
                                pecos_core::channel::Dephasing(p_prep, q.index())
                            } else {
                                pecos_core::channel::BitFlip(p_prep, q.index())
                            }
                        }));
                    }
                    GateNoiseKind::Single if p1 > 0.0 => {
                        channels.extend(
                            gate.qubits
                                .iter()
                                .map(|q| pecos_core::channel::Depolarizing(p1, q.index())),
                        );
                    }
                    GateNoiseKind::Two if p2 > 0.0 => {
                        channels.extend(gate.qubits.as_chunks::<2>().0.iter().map(|pair| {
                            pecos_core::channel::Depolarizing2(p2, pair[0].index(), pair[1].index())
                        }));
                    }
                    // Unsupported gates were rejected above whenever noise is active.
                    GateNoiseKind::Prep
                    | GateNoiseKind::Single
                    | GateNoiseKind::Two
                    | GateNoiseKind::Measurement
                    | GateNoiseKind::Transparent
                    | GateNoiseKind::Error => {}
                }
                channels
            })
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        noisy.set_meta("pecos_noise_source", Attribute::String("inline".into()));
        Ok(Self { inner: noisy })
    }

    /// Compact ticks by merging gates into earlier ticks when possible.
    ///
    /// ASAP scheduling: gates that don't share qubits are merged into the
    /// same tick. Useful after replaying a serialized trace where each
    /// gate got its own tick.
    fn compact_ticks(&mut self) {
        self.inner.compact_ticks();
    }

    // --- Gate signature validation ---

    /// Import gate signatures for validation.
    ///
    /// Args:
    ///     sigs: A dictionary mapping gate names to (`quantum_arity`, `angle_arity`) tuples.
    fn import_gate_signatures(&mut self, sigs: &Bound<'_, PyDict>) -> PyResult<()> {
        let mut sig_map = std::collections::BTreeMap::new();
        for (key, value) in sigs.iter() {
            let name: String = key.extract()?;
            let (quantum_arity, angle_arity): (usize, usize) = value.extract()?;
            sig_map.insert(
                name,
                GateSignature {
                    quantum_arity,
                    angle_arity,
                },
            );
        }
        self.inner.import_signatures(&sig_map);
        Ok(())
    }

    /// Get gate signatures as a dictionary.
    ///
    /// Returns:
    ///     A dictionary mapping gate names to (`quantum_arity`, `angle_arity`) tuples.
    fn gate_signatures(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        for (name, sig) in self.inner.gate_signatures() {
            dict.set_item(name, (sig.quantum_arity, sig.angle_arity))?;
        }
        Ok(dict.into())
    }

    /// Import signatures from a `GateRegistry`.
    ///
    /// Extracts signatures from all registered gates and imports them
    /// for validation when adding custom gates.
    fn import_registry(&mut self, registry: &PyGateRegistry) {
        let sigs: std::collections::BTreeMap<_, _> =
            registry.inner.signatures().into_iter().collect();
        self.inner.import_signatures(&sigs);
    }

    /// Render a wire diagram preserving explicit ticks, not physical time.
    ///
    /// Formats: ascii, unicode, svg, tikz, dot. Color affects graphical
    /// formats only; text output contains no ANSI escape sequences.
    #[pyo3(signature = (format="svg", *, color=true, angle_unit="radians", start=None, stop=None, title=None, show_measurement_ids=false))]
    fn render(
        &self,
        format: &str,
        color: bool,
        angle_unit: &str,
        start: Option<isize>,
        stop: Option<isize>,
        title: Option<&str>,
        show_measurement_ids: bool,
    ) -> PyResult<String> {
        let style = diagram_style(color, angle_unit, show_measurement_ids)?;
        let length = if start.is_some() && stop.is_none() {
            self.inner.num_ticks()
        } else {
            0
        };
        let range = diagram_range(start, stop, length)?;
        let renderer = if let Some(range) = range {
            self.inner
                .render_range(range, &style)
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?
        } else {
            self.inner.render_with(&style)
        };
        let renderer = if let Some(title) = title {
            renderer.with_title(title)
        } else {
            renderer
        };
        render_diagram(&renderer, format)
    }

    /// Return an owned inspection snapshot, optionally including standalone HTML.
    #[pyo3(signature = (*, color=true, angle_unit="radians", start=None, stop=None, show_measurement_ids=false, include_html=false))]
    fn inspect(
        &self,
        py: Python<'_>,
        color: bool,
        angle_unit: &str,
        start: Option<isize>,
        stop: Option<isize>,
        show_measurement_ids: bool,
        include_html: bool,
    ) -> PyResult<Py<PyDict>> {
        let style = diagram_style(color, angle_unit, show_measurement_ids)?;
        let length = self.inner.num_ticks();
        let snapshot = if let Some(range) = diagram_range(start, stop, length)? {
            self.inner
                .inspect_range(range, &style)
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?
        } else {
            self.inner.inspect(&style)
        };
        inspection_to_py(py, &snapshot, include_html)
    }

    /// Return an ASCII wire diagram preserving explicit ticks.
    fn to_ascii(&self) -> String {
        self.inner.to_ascii()
    }

    /// Return a Unicode wire diagram preserving explicit ticks.
    fn to_unicode(&self) -> String {
        self.inner.to_unicode()
    }

    /// Return an SVG wire diagram preserving explicit ticks.
    fn to_svg(&self) -> String {
        self.inner.to_svg()
    }

    /// Return TikZ source; no TeX compiler is invoked.
    fn to_tikz(&self) -> String {
        self.inner.to_tikz()
    }

    /// Return DOT source for the wire diagram.
    fn to_dot(&self) -> String {
        self.inner.to_dot()
    }

    /// Display the circuit as SVG in notebooks.
    #[pyo3(name = "_repr_svg_")]
    fn repr_svg(&self) -> String {
        self.inner.to_svg()
    }

    fn __repr__(&self) -> String {
        format!(
            "TickCircuit(ticks={}, gates={})",
            self.inner.num_ticks(),
            self.inner.gate_count()
        )
    }

    // ==================== Annotations ====================

    /// Annotate a detector: measurements whose XOR should be deterministic.
    ///
    /// Returns:
    ///     The zero-based detector definition id: the number of preceding detector annotations.
    #[pyo3(signature = (measurements, label=None))]
    fn detector(
        &mut self,
        measurements: &Bound<'_, pyo3::types::PyList>,
        label: Option<String>,
    ) -> PyResult<usize> {
        let refs = extract_tick_meas_refs(&self.inner, measurements)?;
        let definition_id = self
            .inner
            .annotations()
            .iter()
            .filter(|a| matches!(a.kind, pecos_quantum::AnnotationKind::Detector { .. }))
            .count();
        let result = if let Some(l) = label {
            self.inner.detector_labeled(&l, &refs)
        } else {
            self.inner.detector(&refs)
        };
        result
            .map(|_| definition_id)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
    }

    /// Annotate a logical observable.
    ///
    /// Returns:
    ///     The zero-based observable definition id: the number of preceding observable annotations.
    #[pyo3(signature = (measurements, label=None))]
    fn observable(
        &mut self,
        measurements: &Bound<'_, pyo3::types::PyList>,
        label: Option<String>,
    ) -> PyResult<usize> {
        let refs = extract_tick_meas_refs(&self.inner, measurements)?;
        let definition_id = self
            .inner
            .annotations()
            .iter()
            .filter(|a| matches!(a.kind, pecos_quantum::AnnotationKind::Observable { .. }))
            .count();
        let result = if let Some(l) = label {
            self.inner.observable_labeled(&l, &refs)
        } else {
            self.inner.observable(&refs)
        };
        result
            .map(|_| definition_id)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
    }

    /// Place a tracked-Pauli annotation.
    ///
    /// Returns:
    ///     The zero-based tracked-Pauli id: the number of preceding tracked-Pauli
    ///     annotations. It is not an index into ``annotations()``.
    #[pyo3(signature = (pauli, label=None))]
    fn tracked_pauli(
        &mut self,
        pauli: &crate::pauli_bindings::PauliString,
        label: Option<String>,
    ) -> usize {
        let tracked_id = self
            .inner
            .annotations()
            .iter()
            .filter(|a| matches!(a.kind, pecos_quantum::AnnotationKind::TrackedPauli { .. }))
            .count();
        if let Some(l) = label {
            self.inner.tracked_pauli_labeled(&l, pauli.inner.clone());
        } else {
            self.inner.tracked_pauli(pauli.inner.clone());
        }
        tracked_id
    }

    /// Resolve a measurement id to ("X" or "Z", qubit).
    /// Raises ValueError if the identity cannot be resolved to a measurement record.
    fn measured_pauli(&self, meas_id: &Bound<'_, PyAny>) -> PyResult<(String, usize)> {
        let meas_id = crate::pauli_bindings::extract_usize_index(meas_id, "meas_id")?;
        self.inner
            .measured_pauli(pecos_core::MeasId::from_raw(meas_id))
            .map(|(pauli, qubit)| {
                (
                    crate::pauli_bindings::Pauli(pauli).__str__().to_owned(),
                    qubit.index(),
                )
            })
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }

    /// Resolve IDs in one circuit scan to ("X" or "Z", qubit), aligned with the input.
    /// Preserves input order and duplicates; raises ValueError for the first unresolved ID.
    /// Tick circuits have no removal record: removed IDs report "does not name a measurement".
    fn measured_paulis(&self, meas_ids: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<(String, usize)>> {
        let meas_ids: Vec<_> = meas_ids
            .iter()
            .enumerate()
            .map(|(i, value)| {
                crate::pauli_bindings::extract_usize_index(value, format_args!("meas_ids[{i}]"))
            })
            .collect::<PyResult<_>>()?;
        let ids: Vec<_> = meas_ids
            .iter()
            .copied()
            .map(pecos_core::MeasId::from_raw)
            .collect();
        let measured = self
            .inner
            .measured_paulis(&ids)
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        Ok(measured
            .into_iter()
            .map(|(pauli, qubit)| {
                (
                    crate::pauli_bindings::Pauli(pauli).__str__().to_owned(),
                    qubit.index(),
                )
            })
            .collect())
    }

    /// Get annotations with "kind" and "label", plus "pauli" for tracked Paulis
    /// or stored "measurement_ids" for readouts. This method does not resolve IDs.
    fn annotations(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyList>> {
        let list = pyo3::types::PyList::empty(py);
        for ann in self.inner.annotations() {
            let dict = pyo3::types::PyDict::new(py);
            let kind_str = match &ann.kind {
                pecos_quantum::AnnotationKind::Detector { .. } => "detector",
                pecos_quantum::AnnotationKind::Observable { .. } => "observable",
                pecos_quantum::AnnotationKind::TrackedPauli { .. } => "tracked_pauli",
            };
            dict.set_item("kind", kind_str)?;
            match &ann.kind {
                pecos_quantum::AnnotationKind::Detector {
                    measurement_ids, ..
                }
                | pecos_quantum::AnnotationKind::Observable { measurement_ids } => {
                    let ids: Vec<usize> = measurement_ids.iter().map(|id| id.index()).collect();
                    dict.set_item("measurement_ids", ids)?;
                }
                pecos_quantum::AnnotationKind::TrackedPauli { pauli } => {
                    let ps = crate::pauli_bindings::PauliString {
                        inner: pauli.clone(),
                    };
                    dict.set_item("pauli", ps.into_pyobject(py)?)?;
                }
            }
            dict.set_item("label", &ann.label)?;
            list.append(dict)?;
        }
        Ok(list.unbind())
    }
}

/// Extract `TickMeasRef` from Python list of `(tick, gate_idx, qubit)` tuples.
fn extract_tick_meas_refs(
    circuit: &pecos_quantum::TickCircuit,
    list: &Bound<'_, pyo3::types::PyList>,
) -> PyResult<Vec<pecos_quantum::TickMeasRef>> {
    list.iter()
        .map(|item| {
            let (tick, gate_idx, qubit): (usize, usize, usize) = item.extract().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(
                    "measurements must be (tick, gate_idx, qubit) tuples from mz()",
                )
            })?;
            let qubit = pecos_core::QubitId::from(qubit);
            // Resolve against the circuit rather than fabricating the id.
            // A placeholder id collapsed every reference onto measurement 0
            // and silently corrupted the annotation (issue #382).
            circuit.meas_ref(tick, gate_idx, qubit).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "measurement ref (tick={tick}, gate_idx={gate_idx}, qubit={}) does not \
                     identify a measurement in this circuit; pass refs returned by mz()",
                    qubit.index()
                ))
            })
        })
        .collect()
}

/// Handle to a specific tick for adding gates.
///
/// Gates added through the handle are placed in the associated tick.
/// The handle chains for fluent API usage.
#[pyclass(name = "TickHandle", module = "pecos_rslib.quantum")]
pub struct PyTickHandle {
    circuit: Py<PyTickCircuit>,
    tick_idx: usize,
    last_gate_indices: Vec<usize>,
}

impl PyTickHandle {
    fn new(circuit: Py<PyTickCircuit>, py: Python<'_>) -> Self {
        let tick_idx = {
            let mut circuit_ref = circuit.borrow_mut(py);
            // Call tick() on the inner circuit to allocate a new tick
            let handle = circuit_ref.inner.tick();
            handle.index()
        };
        Self {
            circuit,
            tick_idx,
            last_gate_indices: Vec::new(),
        }
    }

    fn add_gate_internal(&mut self, py: Python<'_>, gate: Gate) -> PyResult<()> {
        let mut circuit = self.circuit.borrow_mut(py);
        if let Some(tick) = circuit.inner.get_tick_mut(self.tick_idx) {
            match tick.try_add_gate(gate) {
                Ok(idx) => {
                    self.last_gate_indices = vec![idx];
                    Ok(())
                }
                Err(err) => Err(tick_gate_error_to_pyerr(err, Some(self.tick_idx))),
            }
        } else {
            Ok(())
        }
    }

    fn add_gate_get_idx(&mut self, py: Python<'_>, gate: Gate) -> PyResult<usize> {
        let mut circuit = self.circuit.borrow_mut(py);
        if let Some(tick) = circuit.inner.get_tick_mut(self.tick_idx) {
            match tick.try_add_gate(gate) {
                Ok(idx) => {
                    self.last_gate_indices = vec![idx];
                    Ok(idx)
                }
                Err(err) => Err(tick_gate_error_to_pyerr(err, Some(self.tick_idx))),
            }
        } else {
            Ok(0)
        }
    }
    fn add_measurement_with_ids(
        &mut self,
        py: Python<'_>,
        mut gate: Gate,
        meas_ids: &[usize],
    ) -> PyResult<usize> {
        if meas_ids.len() != gate.qubits.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "meas_ids length {} != qubits length {}",
                meas_ids.len(),
                gate.qubits.len()
            )));
        }
        // A `MeasId` names one measurement, so a repeat inside a single call is
        // never meaningful: stamped-id resolution would bind to whichever
        // occurrence came first. This checks only the current call; audited
        // trace replay additionally checks uniqueness across the whole stream.
        let mut seen = BTreeSet::new();
        for &mid in meas_ids {
            if !seen.insert(mid) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "meas_ids repeats MeasId({mid}); each measurement needs a unique id"
                )));
            }
        }
        // The highest id has to leave room for a successor, or the record counter
        // cannot advance past it. With no ids there is nothing to make room for --
        // treating an empty list as id 0 reserved a record for a measurement that
        // does not exist.
        let past_highest = match meas_ids.iter().copied().max() {
            Some(highest) => Some(highest.checked_add(1).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "meas_ids contains the largest representable id, leaving no room for a later id",
                )
            })?),
            None => None,
        };
        for &mid in meas_ids {
            gate.meas_ids.push(pecos_core::MeasId::from_raw(mid));
        }
        let gate_idx = self.add_gate_get_idx(py, gate)?;
        // Committed only once the gate is in, so a failed add leaves the counter
        // where it was.
        if let Some(past_highest) = past_highest {
            let mut circuit = self.circuit.borrow_mut(py);
            let current = circuit.inner.num_measurements();
            if past_highest > current {
                circuit
                    .inner
                    .try_advance_meas_counter(past_highest - current)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
            }
        }
        Ok(gate_idx)
    }
}

/// Handle returned by preparation operations on a tick.
///
/// This handle breaks the method chain (unlike regular gates),
/// but still allows attaching metadata via `.meta()`.
#[pyclass(name = "TickPrepHandle", module = "pecos_rslib.quantum")]
pub struct PyTickPrepHandle {
    circuit: Py<PyTickCircuit>,
    tick_idx: usize,
    gate_idx: usize,
}

#[pymethods]
impl PyTickPrepHandle {
    /// Add metadata to this preparation.
    fn meta(&self, py: Python<'_>, key: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let attr = py_to_attribute(py, value)?;
        let mut circuit = self.circuit.borrow_mut(py);
        if let Some(tick) = circuit.inner.get_tick_mut(self.tick_idx) {
            tick.set_gate_attr(self.gate_idx, key, attr);
        }
        Ok(())
    }

    /// Add multiple metadata attributes to this preparation.
    fn metas(&self, py: Python<'_>, attrs: &Bound<'_, PyDict>) -> PyResult<()> {
        let attrs_map = py_dict_to_attrs(py, attrs)?;
        let mut circuit = self.circuit.borrow_mut(py);
        if let Some(tick) = circuit.inner.get_tick_mut(self.tick_idx) {
            tick.set_gate_attrs(self.gate_idx, attrs_map);
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "TickPrepHandle(tick={}, gate={})",
            self.tick_idx, self.gate_idx
        )
    }
}

/// Handle returned by measurement operations on a tick.
///
/// This handle breaks the method chain (unlike regular gates),
/// but still allows attaching metadata via `.meta()`.
#[pyclass(name = "TickMeasureHandle", module = "pecos_rslib.quantum")]
pub struct PyTickMeasureHandle {
    circuit: Py<PyTickCircuit>,
    tick_idx: usize,
    gate_idx: usize,
}

#[pymethods]
impl PyTickMeasureHandle {
    /// Add metadata to this measurement.
    fn meta(&self, py: Python<'_>, key: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let attr = py_to_attribute(py, value)?;
        let mut circuit = self.circuit.borrow_mut(py);
        if let Some(tick) = circuit.inner.get_tick_mut(self.tick_idx) {
            tick.set_gate_attr(self.gate_idx, key, attr);
        }
        Ok(())
    }

    /// Add multiple metadata attributes to this measurement.
    fn metas(&self, py: Python<'_>, attrs: &Bound<'_, PyDict>) -> PyResult<()> {
        let attrs_map = py_dict_to_attrs(py, attrs)?;
        let mut circuit = self.circuit.borrow_mut(py);
        if let Some(tick) = circuit.inner.get_tick_mut(self.tick_idx) {
            tick.set_gate_attrs(self.gate_idx, attrs_map);
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "TickMeasureHandle(tick={}, gate={})",
            self.tick_idx, self.gate_idx
        )
    }
}

#[pymethods]
impl PyTickHandle {
    /// Insert one categorical bit-flip channel at this execution step.
    /// This is a physical X before or after a gate according to its placement,
    /// not a classical readout annotation. Probability must be in [0, 1].
    fn x_error(
        slf: Py<Self>,
        py: Python<'_>,
        probability: f64,
        qubit: usize,
    ) -> PyResult<Py<Self>> {
        validate_probability("probability", probability)?;
        slf.borrow_mut(py).add_gate_internal(
            py,
            Gate::channel(pecos_core::channel::BitFlip(probability, qubit)),
        )?;
        Ok(slf)
    }

    /// Insert one categorical single-qubit depolarizing channel.
    /// I has probability 1-p; X, Y and Z each have probability p/3.
    fn depolarize1(
        slf: Py<Self>,
        py: Python<'_>,
        probability: f64,
        qubit: usize,
    ) -> PyResult<Py<Self>> {
        validate_probability("probability", probability)?;
        slf.borrow_mut(py).add_gate_internal(
            py,
            Gate::channel(pecos_core::channel::Depolarizing(probability, qubit)),
        )?;
        Ok(slf)
    }

    /// Insert one categorical two-qubit depolarizing channel.
    /// II has probability 1-p; the other 15 Pauli words each have p/15.
    /// The two targets must be distinct. This is one physical noise location.
    fn depolarize2(
        slf: Py<Self>,
        py: Python<'_>,
        probability: f64,
        pair: (usize, usize),
    ) -> PyResult<Py<Self>> {
        validate_probability("probability", probability)?;
        if pair.0 == pair.1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "depolarize2 requires two distinct qubits",
            ));
        }
        slf.borrow_mut(py).add_gate_internal(
            py,
            Gate::channel(pecos_core::channel::Depolarizing2(
                probability,
                pair.0,
                pair.1,
            )),
        )?;
        Ok(slf)
    }

    /// Get the tick index this handle refers to.
    fn index(&self) -> usize {
        self.tick_idx
    }

    /// Look up a qubit's stored batch without copying the tick.
    fn gate_on_qubit(&self, py: Python<'_>, qubit: usize) -> Option<usize> {
        self.circuit
            .borrow(py)
            .inner
            .get_tick(self.tick_idx)?
            .gate_on_qubit(QubitId::from(qubit))
    }

    /// Copy just one stored batch, leaving the rest of the tick untouched.
    fn get_gate(&self, py: Python<'_>, index: usize) -> Option<PyGate> {
        self.circuit
            .borrow(py)
            .inner
            .get_tick(self.tick_idx)?
            .gate_batches()
            .get(index)
            .map(|gate| PyGate {
                inner: gate.clone(),
            })
    }

    /// Read one gate attribute directly from the tick.
    fn get_gate_attr(&self, py: Python<'_>, index: usize, key: &str) -> Option<Py<PyAny>> {
        self.circuit
            .borrow(py)
            .inner
            .get_tick(self.tick_idx)?
            .get_gate_attr(index, key)
            .map(|attr| attribute_to_py(py, attr))
    }

    /// Copy the gate batches of this tick for request classification.
    fn gate_batches(&self, py: Python<'_>) -> Vec<PyGate> {
        self.circuit
            .borrow(py)
            .inner
            .get_tick(self.tick_idx)
            .map_or_else(Vec::new, |tick| {
                tick.gate_batches()
                    .iter()
                    .map(|gate| PyGate {
                        inner: gate.clone(),
                    })
                    .collect()
            })
    }

    /// Set metadata on every batch of the last insertion, or on an empty tick.
    fn meta(
        slf: Py<Self>,
        py: Python<'_>,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Py<Self>> {
        let attr = py_to_attribute(py, value)?;
        {
            let handle = slf.borrow_mut(py);
            let tick_idx = handle.tick_idx;
            let last_gate_indices = &handle.last_gate_indices;

            let mut circuit = handle.circuit.borrow_mut(py);
            if let Some(tick) = circuit.inner.get_tick_mut(tick_idx) {
                if last_gate_indices.is_empty() {
                    tick.set_attr(key, attr);
                } else {
                    for &gate_idx in last_gate_indices {
                        tick.set_gate_attr(gate_idx, key, attr.clone());
                    }
                }
            }
        }
        Ok(slf)
    }

    /// Set attributes on every batch of the last insertion, or on an empty tick.
    fn metas(slf: Py<Self>, py: Python<'_>, attrs: &Bound<'_, PyDict>) -> PyResult<Py<Self>> {
        let attrs_map = py_dict_to_attrs(py, attrs)?;
        {
            let handle = slf.borrow_mut(py);
            let tick_idx = handle.tick_idx;
            let last_gate_indices = &handle.last_gate_indices;

            let mut circuit = handle.circuit.borrow_mut(py);
            if let Some(tick) = circuit.inner.get_tick_mut(tick_idx) {
                if last_gate_indices.is_empty() {
                    tick.set_attrs(attrs_map);
                } else {
                    for &gate_idx in last_gate_indices {
                        tick.set_gate_attrs(gate_idx, attrs_map.clone());
                    }
                }
            }
        }
        Ok(slf)
    }

    // --- Single-qubit gates ---

    /// Apply a Hadamard gate.
    fn h(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_gate_internal(py, Gate::h(&qubits))?;
        Ok(slf)
    }

    /// Apply a Pauli-X gate.
    fn x(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_gate_internal(py, Gate::x(&qubits))?;
        Ok(slf)
    }

    /// Apply a Pauli-Y gate.
    fn y(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_gate_internal(py, Gate::y(&qubits))?;
        Ok(slf)
    }

    /// Apply a Pauli-Z gate.
    fn z(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_gate_internal(py, Gate::z(&qubits))?;
        Ok(slf)
    }

    /// Apply an Identity gate.
    fn i(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_gate_internal(py, Gate::i(&qubits))?;
        Ok(slf)
    }

    /// Apply an SX gate (sqrt-X).
    fn sx(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::sx(&qubits))?;
        Ok(slf)
    }

    /// Apply an SX-dagger gate.
    fn sxdg(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::sxdg(&qubits))?;
        Ok(slf)
    }

    /// Apply an SY gate (sqrt-Y).
    fn sy(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::sy(&qubits))?;
        Ok(slf)
    }

    /// Apply an SY-dagger gate.
    fn sydg(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::sydg(&qubits))?;
        Ok(slf)
    }

    /// Apply an SZ gate (sqrt-Z).
    fn sz(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::sz(&qubits))?;
        Ok(slf)
    }

    /// Apply an SZ-dagger gate.
    fn szdg(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::szdg(&qubits))?;
        Ok(slf)
    }

    /// Apply a T gate.
    fn t(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_gate_internal(py, Gate::t(&qubits))?;
        Ok(slf)
    }

    /// Apply a T-dagger gate.
    fn tdg(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::tdg(&qubits))?;
        Ok(slf)
    }

    /// Apply an RX rotation.
    fn rx(
        slf: Py<Self>,
        py: Python<'_>,
        theta: AngleParam,
        qubits: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::rx(theta.0, &qubits))?;
        Ok(slf)
    }

    /// Apply an RY rotation.
    fn ry(
        slf: Py<Self>,
        py: Python<'_>,
        theta: AngleParam,
        qubits: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::ry(theta.0, &qubits))?;
        Ok(slf)
    }

    /// Apply an RZ rotation.
    fn rz(
        slf: Py<Self>,
        py: Python<'_>,
        theta: AngleParam,
        qubits: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::rz(theta.0, &qubits))?;
        Ok(slf)
    }

    /// Apply an RXY1Q rotation (single-qubit gate with two angle parameters).
    ///
    /// Args:
    ///     theta: First rotation angle (angle64 or float radians).
    ///     phi: Second rotation angle (angle64 or float radians).
    ///     qubits: List of qubits to rotate.
    fn rxy1q(
        slf: Py<Self>,
        py: Python<'_>,
        theta: AngleParam,
        phi: AngleParam,
        qubits: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::rxy1q(theta.0, phi.0, &qubits))?;
        Ok(slf)
    }

    /// Apply a U gate (general single-qubit unitary with three angle parameters).
    ///
    /// Args:
    ///     theta: First rotation angle (angle64 or float radians).
    ///     phi: Second rotation angle (angle64 or float radians).
    ///     lam: Third rotation angle (angle64 or float radians).
    ///     qubits: List of qubits to rotate.
    #[pyo3(name = "u")]
    fn u_gate(
        slf: Py<Self>,
        py: Python<'_>,
        theta: AngleParam,
        phi: AngleParam,
        lam: AngleParam,
        qubits: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::u(theta.0, phi.0, lam.0, &qubits))?;
        Ok(slf)
    }

    // --- Two-qubit gates ---

    /// Apply a CNOT (CX) gate.
    fn cx(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_gate_internal(py, Gate::cx(&pairs))?;
        Ok(slf)
    }

    /// Apply a CY gate.
    fn cy(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_gate_internal(py, Gate::cy(&pairs))?;
        Ok(slf)
    }

    /// Apply a CZ gate.
    fn cz(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_gate_internal(py, Gate::cz(&pairs))?;
        Ok(slf)
    }

    /// Apply an SZZ gate (sqrt-ZZ).
    fn szz(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::szz(&pairs))?;
        Ok(slf)
    }

    /// Apply an SZZ-dagger gate.
    fn szzdg(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::szzdg(&pairs))?;
        Ok(slf)
    }

    /// Apply an F gate.
    fn f(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_gate_internal(py, Gate::f(&qubits))?;
        Ok(slf)
    }

    /// Apply an F-dagger gate.
    fn fdg(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::fdg(&qubits))?;
        Ok(slf)
    }

    /// Apply an SXX gate (sqrt-XX).
    fn sxx(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::sxx(&pairs))?;
        Ok(slf)
    }

    /// Apply an SXX-dagger gate.
    fn sxxdg(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::sxxdg(&pairs))?;
        Ok(slf)
    }

    /// Apply an SYY gate (sqrt-YY).
    fn syy(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::syy(&pairs))?;
        Ok(slf)
    }

    /// Apply an SYY-dagger gate.
    fn syydg(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::syydg(&pairs))?;
        Ok(slf)
    }

    /// Apply a SWAP gate.
    fn swap(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::swap(&pairs))?;
        Ok(slf)
    }

    /// Apply a CH gate (controlled-Hadamard).
    fn ch(slf: Py<Self>, py: Python<'_>, pairs: Vec<(usize, usize)>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_gate_internal(py, Gate::ch(&pairs))?;
        Ok(slf)
    }

    /// Lower a CRZ boundary spelling into native gates in consecutive ticks.
    fn crz(
        slf: Py<Self>,
        py: Python<'_>,
        theta_radians: f64,
        pairs: Vec<(usize, usize)>,
    ) -> PyResult<Py<Self>> {
        let tick_idx = slf.borrow(py).tick_idx;
        let circuit_handle = slf.borrow(py).circuit.clone_ref(py);
        let last_gate_idx = {
            let mut circuit = circuit_handle.borrow_mut(py);
            let mut tick = circuit.inner.tick_at(tick_idx);
            tick.try_crz(theta_radians, &pairs)
                .map_err(|err| tick_gate_error_to_pyerr(err, None))?;
            tick.last_gate_index()
        };
        if let Some(last_gate_idx) = last_gate_idx {
            slf.borrow_mut(py).last_gate_indices = vec![last_gate_idx];
        }
        Ok(slf)
    }

    /// Apply a CCX gate (Toffoli).
    fn ccx(
        slf: Py<Self>,
        py: Python<'_>,
        triples: Vec<(usize, usize, usize)>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::ccx(&triples))?;
        Ok(slf)
    }

    /// Apply an RXX rotation.
    fn rxx(
        slf: Py<Self>,
        py: Python<'_>,
        theta: AngleParam,
        pairs: Vec<(usize, usize)>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::rxx(theta.0, &pairs))?;
        Ok(slf)
    }

    /// Apply an RYY rotation.
    fn ryy(
        slf: Py<Self>,
        py: Python<'_>,
        theta: AngleParam,
        pairs: Vec<(usize, usize)>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::ryy(theta.0, &pairs))?;
        Ok(slf)
    }

    /// Apply an RZZ rotation.
    fn rzz(
        slf: Py<Self>,
        py: Python<'_>,
        theta: AngleParam,
        pairs: Vec<(usize, usize)>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::rzz(theta.0, &pairs))?;
        Ok(slf)
    }

    /// Apply an RXYXY2Q rotation.
    fn rxyxy2q(
        slf: Py<Self>,
        py: Python<'_>,
        theta: AngleParam,
        phi: AngleParam,
        pairs: Vec<(usize, usize)>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::rxyxy2q(theta.0, phi.0, &pairs))?;
        Ok(slf)
    }

    // --- Generic gate dispatch (name-based) ---

    /// Add a gate by name, resolving to a native `GateType` if possible.
    ///
    /// If the name matches a known gate type (e.g., "H", "CX", "SZZ"), it is
    /// added as that native type. Otherwise, it falls through to `custom_gate`.
    ///
    /// Args:
    ///     name: The gate name (case-insensitive for standard gates).
    ///     qubits: List of qubit IDs.
    ///     angles: Optional list of angle values (radians).
    #[pyo3(signature = (name, qubits, angles=None))]
    fn add_gate(
        slf: Py<Self>,
        py: Python<'_>,
        name: &str,
        qubits: Vec<usize>,
        angles: Option<Vec<f64>>,
    ) -> PyResult<Py<Self>> {
        use std::str::FromStr;

        match GateType::from_str(name) {
            Ok(gate_type) => {
                let angle_arity = gate_type.angle_arity();

                // Validate angle count for parameterized gates
                let angle_vals: Vec<Angle64> = angles
                    .unwrap_or_default()
                    .into_iter()
                    .map(Angle64::try_from_radians)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
                if angle_arity > 0 && angle_vals.len() != angle_arity {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Gate '{name}' requires {angle_arity} angle(s), got {}",
                        angle_vals.len()
                    )));
                }

                let chunks = gate_qubit_chunks(gate_type, &qubits)?;

                let handle = slf.borrow_mut(py);
                let tick_idx = handle.tick_idx;
                let circuit_py = handle.circuit.clone_ref(py);

                let mut circuit = circuit_py.borrow_mut(py);
                let tick = circuit.inner.get_tick_mut(tick_idx).ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "Tick {tick_idx} does not exist"
                    ))
                })?;

                let gates = chunks
                    .into_iter()
                    .map(|chunk| {
                        let qubit_ids: GateQubits =
                            chunk.iter().copied().map(QubitId::from).collect();
                        Gate::try_new(gate_type, angle_vals.clone(), vec![], qubit_ids)
                            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                let indices = tick
                    .try_add_gates(gates)
                    .map_err(|err| tick_gate_error_to_pyerr(err, Some(tick_idx)))?;
                for &idx in &indices {
                    tick.set_gate_attr(idx, "_symbol", Attribute::String(name.to_string()));
                }
                drop(circuit);
                drop(handle);
                slf.borrow_mut(py).last_gate_indices = indices;
                Ok(slf)
            }
            Err(_) => {
                // Unknown gate name - fall through to custom_gate
                PyTickHandle::custom_gate(slf, py, name, qubits, angles)
            }
        }
    }

    // --- Custom (unrecognized) gates ---

    /// Add a custom (unrecognized) gate on the given qubits.
    fn custom(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        let qubit_ids: GateQubits = qubits.into_iter().map(QubitId::from).collect();
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::custom(qubit_ids))?;
        Ok(slf)
    }

    /// Add a custom gate with signature validation.
    ///
    /// On first use, the gate name's signature (quantum arity, angle arity)
    /// is recorded. Subsequent uses are validated against this signature.
    ///
    /// Args:
    ///     name: The gate name.
    ///     qubits: List of qubit IDs.
    ///     angles: Optional list of angle values (radians).
    ///
    /// Raises:
    ///     `GateSignatureMismatchError`: If the arity does not match a previous use.
    ///     `QubitConflictError`: If a qubit is already in use in this tick.
    #[pyo3(signature = (name, qubits, angles=None))]
    fn custom_gate(
        slf: Py<Self>,
        py: Python<'_>,
        name: &str,
        qubits: Vec<usize>,
        angles: Option<Vec<f64>>,
    ) -> PyResult<Py<Self>> {
        let angle_vals: Vec<Angle64> = angles
            .unwrap_or_default()
            .into_iter()
            .map(Angle64::try_from_radians)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;

        let handle = slf.borrow_mut(py);
        let tick_idx = handle.tick_idx;
        let circuit_py = handle.circuit.clone_ref(py);

        // Validate first; register only after successful insertion.
        let quantum_arity = qubits.len();
        let angle_arity = angle_vals.len();
        let mut circuit = circuit_py.borrow_mut(py);
        match circuit
            .inner
            .validate_gate_signature(name, quantum_arity, angle_arity)
        {
            Ok(()) => {}
            Err(e) => {
                return Err(PyErr::new::<GateSignatureMismatchError, _>(e.to_string()));
            }
        }

        let qubit_ids: GateQubits = qubits.into_iter().map(QubitId::from).collect();
        let gate = Gate::try_new(GateType::Custom, angle_vals, vec![], qubit_ids)
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;

        if let Some(tick) = circuit.inner.get_tick_mut(tick_idx) {
            match tick.try_add_gates(vec![gate]) {
                Ok(indices) => {
                    let idx = indices[0];
                    tick.set_gate_attr(idx, "_symbol", Attribute::String(name.to_string()));
                    circuit
                        .inner
                        .validate_or_register_gate(name, quantum_arity, angle_arity)
                        .map_err(|err| {
                            PyErr::new::<GateSignatureMismatchError, _>(err.to_string())
                        })?;
                    drop(circuit);
                    drop(handle);
                    // Update last_gate_idx through a fresh borrow
                    slf.borrow_mut(py).last_gate_indices = vec![idx];
                    Ok(slf)
                }
                Err(err) => Err(tick_gate_error_to_pyerr(err, Some(tick_idx))),
            }
        } else {
            drop(circuit);
            drop(handle);
            Ok(slf)
        }
    }

    // --- State preparation and measurement ---

    /// Prepare qubits in the |+> state.
    fn px(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<PyTickPrepHandle> {
        let (circuit, tick_idx, gate_idx) = {
            let mut handle = slf.borrow_mut(py);
            let gate_idx = handle.add_gate_get_idx(py, Gate::px(&qubits))?;
            (handle.circuit.clone_ref(py), handle.tick_idx, gate_idx)
        };
        Ok(PyTickPrepHandle {
            circuit,
            tick_idx,
            gate_idx,
        })
    }

    /// Prepare qubits in the |0> state.
    ///
    /// Returns a `TickPrepHandle` that allows attaching metadata via `.meta()`.
    /// This breaks the chain - only `.meta()` can be called on the result.
    fn pz(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<PyTickPrepHandle> {
        let (circuit, tick_idx, gate_idx) = {
            let mut handle = slf.borrow_mut(py);
            let gate_idx = handle.add_gate_get_idx(py, Gate::pz(&qubits))?;
            (handle.circuit.clone_ref(py), handle.tick_idx, gate_idx)
        };
        Ok(PyTickPrepHandle {
            circuit,
            tick_idx,
            gate_idx,
        })
    }

    /// Measure qubits in the Z basis.
    ///
    /// Returns a list of `(tick, gate_idx, qubit)` measurement refs
    /// for use in `detector()` and `observable()` annotations.
    fn mz(
        slf: Py<Self>,
        py: Python<'_>,
        qubits: Vec<usize>,
    ) -> PyResult<Vec<(usize, usize, usize)>> {
        let mut handle = slf.borrow_mut(py);
        let mut gate = Gate::mz(&qubits);
        // Number the measurements from the current counter but do not commit the
        // reservation until the gate is actually in: adding it can fail on a
        // qubit conflict, and a caller that catches that must not be left with
        // records consumed by a measurement the circuit never got.
        let base = {
            let circuit = handle.circuit.borrow(py);
            let base = circuit.inner.num_measurements();
            base.checked_add(qubits.len()).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "cannot reserve {} more measurement records; only {} remain below usize::MAX",
                    qubits.len(),
                    usize::MAX - base
                ))
            })?;
            base
        };
        for (i, _) in qubits.iter().enumerate() {
            gate.meas_ids.push(pecos_core::MeasId::from_raw(base + i));
        }
        let gate_idx = handle.add_gate_get_idx(py, gate)?;
        handle
            .circuit
            .borrow_mut(py)
            .inner
            .try_advance_meas_counter(qubits.len())
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let tick_idx = handle.tick_idx;
        Ok(qubits.iter().map(|&q| (tick_idx, gate_idx, q)).collect())
    }

    /// Measure qubits in the X basis.
    fn mx(
        slf: Py<Self>,
        py: Python<'_>,
        qubits: Vec<usize>,
    ) -> PyResult<Vec<(usize, usize, usize)>> {
        let mut handle = slf.borrow_mut(py);
        let mut gate = Gate::mx(&qubits);
        let base = {
            let circuit = handle.circuit.borrow(py);
            let base = circuit.inner.num_measurements();
            base.checked_add(qubits.len()).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "cannot reserve {} more measurement records; only {} remain below usize::MAX",
                    qubits.len(),
                    usize::MAX - base
                ))
            })?;
            base
        };
        for (i, _) in qubits.iter().enumerate() {
            gate.meas_ids.push(pecos_core::MeasId::from_raw(base + i));
        }
        let gate_idx = handle.add_gate_get_idx(py, gate)?;
        handle
            .circuit
            .borrow_mut(py)
            .inner
            .try_advance_meas_counter(qubits.len())
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let tick_idx = handle.tick_idx;
        Ok(qubits.iter().map(|&q| (tick_idx, gate_idx, q)).collect())
    }

    /// Measure qubits with explicit MeasIds.
    ///
    /// Like ``mz()`` but assigns the given MeasIds instead of auto-assigning.
    /// Used when MeasIds flow from an external source (e.g., Guppy result() IDs).
    ///
    /// The ``meas_ids`` list must have the same length as ``qubits``.
    fn mz_with_ids(
        slf: Py<Self>,
        py: Python<'_>,
        qubits: Vec<usize>,
        meas_ids: Vec<usize>,
    ) -> PyResult<Vec<(usize, usize, usize)>> {
        let mut handle = slf.borrow_mut(py);
        let gate_idx = handle.add_measurement_with_ids(py, Gate::mz(&qubits), &meas_ids)?;
        let tick_idx = handle.tick_idx;
        Ok(qubits.iter().map(|&q| (tick_idx, gate_idx, q)).collect())
    }

    /// Insert non-collapsing detection with externally assigned result IDs.
    /// IDs are reserved without creating Boolean annotation references.
    fn detect_leaked_with_ids(
        slf: Py<Self>,
        py: Python<'_>,
        qubits: Vec<usize>,
        meas_ids: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_measurement_with_ids(py, Gate::detect_leaked(&qubits), &meas_ids)?;
        Ok(slf)
    }

    /// Insert non-collapsing detection with externally assigned result IDs.
    /// IDs are reserved without creating Boolean annotation references.
    fn detect_lost_with_ids(
        slf: Py<Self>,
        py: Python<'_>,
        qubits: Vec<usize>,
        meas_ids: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_measurement_with_ids(py, Gate::detect_lost(&qubits), &meas_ids)?;
        Ok(slf)
    }

    /// Insert non-collapsing detection with externally assigned result IDs.
    /// IDs are reserved without creating Boolean annotation references.
    fn detect_leaked_lost_with_ids(
        slf: Py<Self>,
        py: Python<'_>,
        qubits: Vec<usize>,
        meas_ids: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_measurement_with_ids(
            py,
            Gate::detect_leaked_lost(&qubits),
            &meas_ids,
        )?;
        Ok(slf)
    }

    /// Insert a leakage-aware Z measurement with externally assigned result IDs.
    ///
    /// Outcomes can be 0, 1, or 2 (leaked). Supplied IDs are reserved so later
    /// automatic IDs cannot reuse them. Returns this handle for gate metadata;
    /// these are not Boolean detector-annotation references.
    fn measure_leaked_with_ids(
        slf: Py<Self>,
        py: Python<'_>,
        qubits: Vec<usize>,
        meas_ids: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_measurement_with_ids(
            py,
            Gate::measure_z_leaked(&qubits),
            &meas_ids,
        )?;
        Ok(slf)
    }

    /// Insert a loss-aware Z measurement with externally assigned result IDs.
    ///
    /// Outcomes can be 0, 1, or 3 (lost). IDs are reserved, as with
    /// `measure_leaked_with_ids`, without creating Boolean annotation references.
    fn measure_lost_with_ids(
        slf: Py<Self>,
        py: Python<'_>,
        qubits: Vec<usize>,
        meas_ids: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_measurement_with_ids(
            py,
            Gate::measure_z_lost(&qubits),
            &meas_ids,
        )?;
        Ok(slf)
    }

    /// Insert a leakage/loss-aware Z measurement with externally assigned IDs.
    ///
    /// Outcomes can be 0, 1, 2 (leaked), or 3 (lost). Returns this handle for
    /// metadata; these IDs are not Boolean detector-annotation references.
    fn measure_leaked_lost_with_ids(
        slf: Py<Self>,
        py: Python<'_>,
        qubits: Vec<usize>,
        meas_ids: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        slf.borrow_mut(py).add_measurement_with_ids(
            py,
            Gate::measure_z_leaked_lost(&qubits),
            &meas_ids,
        )?;
        Ok(slf)
    }

    /// Measure and free qubits (destructive measurement).
    ///
    /// Measure and free qubits (destructive measurement).
    ///
    /// Returns measurement refs for annotations.
    fn mz_free(
        slf: Py<Self>,
        py: Python<'_>,
        qubits: Vec<usize>,
    ) -> PyResult<Vec<(usize, usize, usize)>> {
        let mut handle = slf.borrow_mut(py);
        let mut gate = Gate::mz_free(&qubits);
        // Number the measurements from the current counter but do not commit the
        // reservation until the gate is actually in: adding it can fail on a
        // qubit conflict, and a caller that catches that must not be left with
        // records consumed by a measurement the circuit never got.
        let base = {
            let circuit = handle.circuit.borrow(py);
            let base = circuit.inner.num_measurements();
            base.checked_add(qubits.len()).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "cannot reserve {} more measurement records; only {} remain below usize::MAX",
                    qubits.len(),
                    usize::MAX - base
                ))
            })?;
            base
        };
        for (i, _) in qubits.iter().enumerate() {
            gate.meas_ids.push(pecos_core::MeasId::from_raw(base + i));
        }
        let gate_idx = handle.add_gate_get_idx(py, gate)?;
        handle
            .circuit
            .borrow_mut(py)
            .inner
            .try_advance_meas_counter(qubits.len())
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let tick_idx = handle.tick_idx;
        Ok(qubits.iter().map(|&q| (tick_idx, gate_idx, q)).collect())
    }

    // --- Resource management ---

    /// Allocate qubits.
    fn qalloc(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::qalloc(&qubits))?;
        Ok(slf)
    }

    /// Free qubits.
    fn qfree(slf: Py<Self>, py: Python<'_>, qubits: Vec<usize>) -> PyResult<Py<Self>> {
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::qfree(&qubits))?;
        Ok(slf)
    }

    // --- Timing ---

    /// Apply an idle gate with a specified duration.
    ///
    /// Duration is in abstract time units - interpretation depends on your noise model.
    ///
    /// Args:
    ///     duration: Duration as `TimeUnits`, `Nanoseconds` (deprecated), or integer.
    ///     qubits: List of qubits to idle.
    fn idle(
        slf: Py<Self>,
        py: Python<'_>,
        duration: &Bound<'_, PyAny>,
        qubits: Vec<usize>,
    ) -> PyResult<Py<Self>> {
        let units = if let Ok(py_tu) = duration.extract::<PyTimeUnits>() {
            py_tu.inner
        } else if let Ok(py_ns) = duration.extract::<PyNanoseconds>() {
            // Deprecated: treat nanoseconds value as time units directly
            TimeUnits::new(py_ns.ns)
        } else if let Ok(raw) = duration.extract::<u64>() {
            TimeUnits::new(raw)
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "duration must be TimeUnits, Nanoseconds, or an integer",
            ));
        };
        let qubit_ids: Vec<QubitId> = qubits.into_iter().map(QubitId::from).collect();
        slf.borrow_mut(py)
            .add_gate_internal(py, Gate::idle(units.as_f64(), qubit_ids))?;
        Ok(slf)
    }

    fn __repr__(&self) -> String {
        format!("TickHandle(tick={})", self.tick_idx)
    }
}

/// Register the quantum module with Python.
pub fn register_quantum_circuit_types(parent_module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = parent_module.py();

    // Add classes to parent module
    parent_module.add_class::<PyQubitId>()?;
    parent_module.add_class::<PyGateType>()?;
    parent_module.add_function(wrap_pyfunction!(
        py_is_supported_noop_or_metadata_gate,
        parent_module
    )?)?;
    parent_module.add_class::<PyGate>()?;
    parent_module.add_class::<PyDagCircuit>()?;
    parent_module.add_class::<PyTick>()?;
    parent_module.add_class::<PyTickCircuit>()?;
    parent_module.add_class::<PyTickHandle>()?;
    parent_module.add_class::<PyTickPrepHandle>()?;
    parent_module.add_class::<PyTickMeasureHandle>()?;
    parent_module.add("PHYSICAL_DURATION_META_KEY", PHYSICAL_DURATION_META_KEY)?;

    // Add exceptions
    parent_module.add(
        "DagCircuitWouldCycleError",
        py.get_type::<DagCircuitWouldCycleError>(),
    )?;
    parent_module.add("QubitConflictError", py.get_type::<QubitConflictError>())?;
    parent_module.add(
        "GateSignatureMismatchError",
        py.get_type::<GateSignatureMismatchError>(),
    )?;

    // Resolve Python-computed result-tag provenance
    parent_module.add_function(wrap_pyfunction!(
        py_resolve_result_tags_for_guppy,
        parent_module
    )?)?;

    Ok(())
}

/// Register time unit types with Python.
///
/// These are registered separately so they can be added at the pecos namespace level.
pub fn register_time_unit_types(parent_module: &Bound<'_, PyModule>) -> PyResult<()> {
    parent_module.add_class::<PyNanoseconds>()?;
    parent_module.add_class::<PyTimeUnits>()?;
    Ok(())
}
