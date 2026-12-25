// Copyright 2026 The PECOS Developers
use crate::prelude::*;
use crate::simulator_utils::{
    GateParams, GateTarget, SymbolEntry, supports_exact, validate_gate_locations,
};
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

use pecos_simulators::clifford_rotation::CliffordRotation;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PySet, PyTuple};
use std::collections::BTreeMap;

/// Python wrapper for the Rust `PauliProp` simulator
///
/// This simulator tracks how Pauli operators propagate through Clifford circuits.
/// It's particularly useful for fault propagation and stabilizer simulations.
#[pyclass(name = "PauliProp", module = "pecos_rslib")]
pub struct PyPauliProp {
    inner: PauliProp,
    track_sign: bool,
}

#[cfg(test)]
crate::simulator_utils::direct_surface_test!(
    direct_surface_matches_predicate,
    { PyPauliProp::new(false) },
    ignored_forcing = (
        |seed: u64| {
            let mut sim = PyPauliProp::new(true);
            if seed & 1 != 0 {
                sim.inner.track_y(&[0]);
            }
            if seed & 2 != 0 {
                sim.inner.track_z(&[1]);
            }
            if seed & 4 != 0 {
                sim.inner.flip_sign();
            }
            sim
        },
        |sim: &mut PyPauliProp| sim.inner.to_pauli_string()
    )
);

fn supports(entry: &SymbolEntry) -> bool {
    supports_exact! { entry;
        I => ["I"];
        X => ["X"];
        Y => ["Y"];
        Z => ["Z"];
        H => ["H", "H1", "H+z+x"];
        H2 => ["H2", "H-z-x"];
        H3 => ["H3", "H+y-z"];
        H4 => ["H4", "H-y-z"];
        H5 => ["H5", "H-x+y"];
        H6 => ["H6", "H-x-y"];
        F => ["F", "F1"];
        Fdg => ["Fdg", "F1d", "F1dg"];
        F2 => ["F2"];
        F2dg => ["F2dg", "F2d"];
        F3 => ["F3"];
        F3dg => ["F3dg", "F3d"];
        F4 => ["F4"];
        F4dg => ["F4dg", "F4d"];
        Sx => ["Q", "SX", "SqrtX"];
        Sxdg => ["Qd", "SXdg", "SqrtXd", "SqrtXdg"];
        Sy => ["R", "SY", "SqrtY"];
        Sydg => ["Rd", "SYdg", "SqrtYd", "SqrtYdg"];
        Sz => ["S", "SZ", "SqrtZ"];
        Szdg => ["Sd", "SZdg", "SqrtZd", "SqrtZdg"];
        Pz => ["PZ"];
        PzForced => ["PZForced"];
        Pnz => ["PNZ"];
        Px => ["PX"];
        Pnx => ["PNX"];
        Py => ["PY"];
        Pny => ["PNY"];
        InitZ => ["Init", "Init +Z", "init |0>", "leak", "leak |0>", "unleak |0>"];
        InitNz => ["Init -Z", "init |1>", "leak |1>", "unleak |1>"];
        InitX => ["Init +X", "init |+>"];
        InitNx => ["Init -X", "init |->"];
        InitY => ["Init +Y", "init |+i>"];
        InitNy => ["Init -Y", "init |-i>"];
        Mz => ["MZ"];
        MzForced => ["MZForced"];
        MeasureZ => ["Measure", "measure Z", "Measure +Z"];
        Mx => ["MX", "Measure +X", "measure X"];
        My => ["MY", "Measure +Y", "measure Y"];
        Rx => ["RX"];
        Ry => ["RY"];
        Rz => ["RZ"];
        Rxy1q => ["RXY1Q", "R1XY"];
        U => ["U"];
        Cx => ["CX", "CNOT"];
        Cy => ["CY"];
        Cz => ["CZ"];
        Sxx => ["SXX", "SqrtXX"];
        Msxx => ["MS", "MSXX"];
        Sxxdg => ["SXXdg", "SqrtXXd", "SqrtXXdg"];
        Syy => ["SYY", "SqrtYY"];
        Syydg => ["SYYdg", "SqrtYYd", "SqrtYYdg"];
        Szz => ["SZZ", "SqrtZZ"];
        Szzdg => ["SZZdg", "SqrtZZd", "SqrtZZdg"];
        Swap => ["SWAP"];
        G => ["G", "G2"];
        Gdg => ["Gdg"];
        Iswap => ["ISWAP"];
        Iswapdg => ["ISWAPdg"];
        Rxx => ["RXX"];
        Ryy => ["RYY"];
        Rzz => ["RZZ"];
        Rxyxy2q => ["RXYXY2Q"];
        RxxRyyRzz => ["RXXRYYRZZ", "RZZRYYRXX", "R2XXYYZZ", "RXXYYZZ"];
        Ii => ["II"];
    }
}

impl PyPauliProp {
    /// Helper method to build faults dictionary
    fn build_faults_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);

        // Get X-only qubits
        let x_set = PySet::empty(py)?;
        for qubit in self.inner.get_x_only_qubits() {
            x_set.add(qubit)?;
        }
        dict.set_item("X", x_set)?;

        // Get Y qubits
        let y_set = PySet::empty(py)?;
        for qubit in self.inner.get_y_qubits() {
            y_set.add(qubit)?;
        }
        dict.set_item("Y", y_set)?;

        // Get Z-only qubits
        let z_set = PySet::empty(py)?;
        for qubit in self.inner.get_z_only_qubits() {
            z_set.add(qubit)?;
        }
        dict.set_item("Z", z_set)?;

        Ok(dict.into())
    }
}

#[pymethods]
impl PyPauliProp {
    /// Create a new `PauliProp` simulator
    ///
    /// Args:
    ///     `track_sign`: Whether to track sign and phase
    #[new]
    #[pyo3(signature = (*, track_sign=false))]
    pub fn new(track_sign: bool) -> Self {
        let inner = if track_sign {
            PauliProp::with_sign_tracking()
        } else {
            PauliProp::new()
        };

        PyPauliProp { inner, track_sign }
    }

    /// Fixed register capacity, or None for a growable simulator.
    #[getter]
    fn gate_capacity(&self) -> Option<usize> {
        self.inner.qubit_capacity()
    }

    /// Get `track_sign` setting (for backwards compatibility)
    #[getter]
    pub fn track_sign(&self) -> bool {
        self.track_sign
    }

    /// Reset the simulator state
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    #[pyo3(signature = (symbol, location, params=None))]
    fn run_1q_gate(
        &mut self,
        symbol: &str,
        location: usize,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Option<u8>> {
        crate::simulator_utils::validate_qubit(symbol, location, self.inner.qubit_capacity())?;
        self.dispatch_1q_gate(symbol, location, &GateParams::new(params))
    }

    #[pyo3(signature = (symbol, location, params=None))]
    fn run_2q_gate(
        &mut self,
        symbol: &str,
        location: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Option<u8>> {
        let pair = crate::simulator_utils::extract_pair(symbol, location)?;
        crate::simulator_utils::validate_pair(
            symbol,
            pair.0.0,
            pair.1.0,
            self.inner.qubit_capacity(),
        )?;
        self.dispatch_2q_gate(symbol, pair, &GateParams::new(params))
    }

    #[pyo3(signature = (symbol, location, params=None))]
    fn run_gate_internal(
        &mut self,
        symbol: &str,
        location: &Bound<'_, PyTuple>,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Option<u8>> {
        match location.len() {
            1 => self.run_1q_gate(symbol, location.get_item(0)?.extract()?, params),
            2 => self.run_2q_gate(symbol, location, params),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Gate location must be specified for either 1 or 2 qubits",
            )),
        }
    }

    /// Unsupported symbols raise for empty locations; supported symbols return an empty result.
    #[pyo3(signature = (symbol, locations, **params))]
    fn run_gate(
        &mut self,
        symbol: &str,
        locations: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyDict>>,
        py: Python<'_>,
    ) -> PyResult<Py<PyDict>> {
        self.run_gate_highlevel(symbol, locations, params, py)
    }

    #[pyo3(signature = (symbol, locations, **params))]
    fn run_gate_highlevel(
        &mut self,
        symbol: &str,
        locations: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyDict>>,
        py: Python<'_>,
    ) -> PyResult<Py<PyDict>> {
        let output = PyDict::new(py);

        if matches!(symbol, "force output" | "check" | "measure") {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unsupported gate",
            ));
        }

        let locations_set: Bound<PySet> = locations.clone().cast_into()?;
        let locations = validate_gate_locations(
            symbol,
            &locations_set,
            supports,
            self.inner.qubit_capacity(),
        )?;

        if let Some(p) = params
            && let Ok(Some(simulate_gate)) = p.get_item("simulate_gate")
            && let Ok(false) = simulate_gate.extract::<bool>()
        {
            return Ok(output.into());
        }

        if locations.is_empty() {
            return Ok(output.into());
        }

        let has_special_params = params.is_some_and(|p| !p.is_empty());
        if !has_special_params
            && let Some(result) = crate::simulator_utils::try_clifford_batch_dispatch(
                &mut self.inner,
                symbol,
                &locations,
                py,
            )?
        {
            return Ok(result);
        }

        let params = GateParams::new(params);
        locations.apply_all(py, |target| match target {
            GateTarget::Single(qubit) => self.dispatch_1q_gate(symbol, qubit, &params),
            GateTarget::Pair(pair) => self.dispatch_2q_gate(symbol, pair, &params),
        })
    }

    /// Check if a qubit has an X operator
    pub fn contains_x(&self, qubit: usize) -> bool {
        self.inner.contains_x(qubit)
    }

    /// Check if a qubit has a Z operator
    pub fn contains_z(&self, qubit: usize) -> bool {
        self.inner.contains_z(qubit)
    }

    /// Check if a qubit has a Y operator
    pub fn contains_y(&self, qubit: usize) -> bool {
        self.inner.contains_y(qubit)
    }

    /// Track X Pauli(s) on qubit(s)
    pub fn track_x(&mut self, qubits: Vec<usize>) {
        self.inner.track_x(&qubits);
    }

    /// Track Z Pauli(s) on qubit(s)
    pub fn track_z(&mut self, qubits: Vec<usize>) {
        self.inner.track_z(&qubits);
    }

    /// Track Y Pauli(s) on qubit(s)
    pub fn track_y(&mut self, qubits: Vec<usize>) {
        self.inner.track_y(&qubits);
    }

    /// Flip the sign of the Pauli string
    pub fn flip_sign(&mut self) {
        self.inner.flip_sign();
    }

    /// Add imaginary factors
    pub fn flip_img(&mut self, num_is: usize) {
        self.inner.flip_img(num_is);
    }

    /// Add Pauli operators from a dictionary
    ///
    /// Args:
    ///     paulis: Dictionary with keys "X", "Y", "Z" mapping to sets of qubit indices
    pub fn add_paulis(&mut self, paulis: &Bound<'_, PyDict>) -> PyResult<()> {
        let paulis = convert_paulis(paulis)?;
        self.inner.add_paulis(&paulis);
        Ok(())
    }

    /// Get the weight of the Pauli string (number of non-identity operators)
    pub fn weight(&self) -> usize {
        self.inner.weight()
    }

    /// Get the sign string representation
    pub fn sign_string(&self) -> String {
        self.inner.sign_string()
    }

    /// Get the sparse string representation
    pub fn sparse_string(&self) -> String {
        self.inner.sparse_string()
    }

    /// Get the dense string representation (for `PauliProp`)
    /// Raises `ValueError` if a tracked qubit is outside the requested dense width.
    #[pyo3(signature = (num_qubits=None))]
    pub fn dense_string(&self, num_qubits: Option<usize>) -> PyResult<String> {
        num_qubits
            .map_or_else(
                || Ok(self.inner.dense_string()),
                |n| self.inner.dense_string_width(n),
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }

    /// Get the full Pauli string with sign
    pub fn to_pauli_string(&self) -> String {
        self.inner.to_pauli_string()
    }

    /// Get the full dense Pauli string with sign
    /// Raises `ValueError` if a tracked qubit is outside the requested dense width.
    #[pyo3(signature = (num_qubits=None))]
    pub fn to_dense_string(&self, num_qubits: Option<usize>) -> PyResult<String> {
        num_qubits
            .map_or_else(
                || Ok(self.inner.to_dense_string()),
                |n| self.inner.to_dense_string_width(n),
            )
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }

    // Clifford gates

    /// Apply Hadamard gate(s)
    pub fn h(&mut self, qubits: Vec<usize>) -> PyResult<()> {
        crate::simulator_utils::validate_distinct_qubits("H", qubits.iter().copied())?;
        let qs: Vec<QubitId> = qubits.into_iter().map(QubitId).collect();
        self.inner.h(&qs);
        Ok(())
    }

    /// Apply S gate(s) (sqrt(Z))
    pub fn sz(&mut self, qubits: Vec<usize>) -> PyResult<()> {
        crate::simulator_utils::validate_distinct_qubits("SZ", qubits.iter().copied())?;
        let qs: Vec<QubitId> = qubits.into_iter().map(QubitId).collect();
        self.inner.sz(&qs);
        Ok(())
    }

    /// Apply sqrt(X) gate(s)
    pub fn sx(&mut self, qubits: Vec<usize>) -> PyResult<()> {
        crate::simulator_utils::validate_distinct_qubits("SX", qubits.iter().copied())?;
        let qs: Vec<QubitId> = qubits.into_iter().map(QubitId).collect();
        self.inner.sx(&qs);
        Ok(())
    }

    /// Apply sqrt(Y) gate(s)
    pub fn sy(&mut self, qubits: Vec<usize>) -> PyResult<()> {
        crate::simulator_utils::validate_distinct_qubits("SY", qubits.iter().copied())?;
        let qs: Vec<QubitId> = qubits.into_iter().map(QubitId).collect();
        self.inner.sy(&qs);
        Ok(())
    }

    /// Apply CNOT/CX gate(s)
    pub fn cx(&mut self, pairs: Vec<(usize, usize)>) -> PyResult<()> {
        for &(a, b) in &pairs {
            crate::simulator_utils::validate_pair("CX", a, b, self.inner.qubit_capacity())?;
        }
        crate::simulator_utils::validate_distinct_qubits(
            "CX",
            pairs.iter().flat_map(|&(a, b)| [a, b]),
        )?;
        let ps: Vec<(QubitId, QubitId)> = pairs
            .into_iter()
            .map(|(c, t)| (QubitId(c), QubitId(t)))
            .collect();
        self.inner.cx(&ps);
        Ok(())
    }

    /// Apply CY gate(s)
    pub fn cy(&mut self, pairs: Vec<(usize, usize)>) -> PyResult<()> {
        for &(a, b) in &pairs {
            crate::simulator_utils::validate_pair("CY", a, b, self.inner.qubit_capacity())?;
        }
        crate::simulator_utils::validate_distinct_qubits(
            "CY",
            pairs.iter().flat_map(|&(a, b)| [a, b]),
        )?;
        let ps: Vec<(QubitId, QubitId)> = pairs
            .into_iter()
            .map(|(c, t)| (QubitId(c), QubitId(t)))
            .collect();
        self.inner.cy(&ps);
        Ok(())
    }

    /// Apply CZ gate(s)
    pub fn cz(&mut self, pairs: Vec<(usize, usize)>) -> PyResult<()> {
        for &(a, b) in &pairs {
            crate::simulator_utils::validate_pair("CZ", a, b, self.inner.qubit_capacity())?;
        }
        crate::simulator_utils::validate_distinct_qubits(
            "CZ",
            pairs.iter().flat_map(|&(a, b)| [a, b]),
        )?;
        let ps: Vec<(QubitId, QubitId)> = pairs
            .into_iter()
            .map(|(c, t)| (QubitId(c), QubitId(t)))
            .collect();
        self.inner.cz(&ps);
        Ok(())
    }

    /// Apply SWAP gate(s)
    pub fn swap(&mut self, pairs: Vec<(usize, usize)>) -> PyResult<()> {
        for &(a, b) in &pairs {
            crate::simulator_utils::validate_pair("SWAP", a, b, self.inner.qubit_capacity())?;
        }
        crate::simulator_utils::validate_distinct_qubits(
            "SWAP",
            pairs.iter().flat_map(|&(a, b)| [a, b]),
        )?;
        let ps: Vec<(QubitId, QubitId)> = pairs
            .into_iter()
            .map(|(a, b)| (QubitId(a), QubitId(b)))
            .collect();
        self.inner.swap(&ps);
        Ok(())
    }

    /// Measure in Z basis
    pub fn mz(&mut self, qubits: Vec<usize>) -> PyResult<Vec<bool>> {
        crate::simulator_utils::validate_distinct_qubits("MZ", qubits.iter().copied())?;
        let qs: Vec<QubitId> = qubits.into_iter().map(QubitId).collect();
        Ok(self.inner.mz(&qs).into_iter().map(|r| r.outcome).collect())
    }

    /// Check if this is the identity operator
    pub fn is_identity(&self) -> bool {
        self.inner.is_identity()
    }

    /// Get the sign as a boolean (false for +, true for -)
    pub fn get_sign(&self) -> bool {
        self.inner.get_sign()
    }

    /// Get the imaginary component (0 for real, 1 for imaginary)
    pub fn get_img(&self) -> u8 {
        self.inner.get_img()
    }

    /// Get all faults as a dictionary (compatible with Python `PauliFaultProp`)
    /// Also accessible as a property via the `faults` getter
    pub fn get_faults(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.build_faults_dict(py)
    }

    /// Property getter for faults (backwards compatibility with `PauliPropRs` wrapper)
    #[getter(faults)]
    pub fn get_faults_property(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.build_faults_dict(py)
    }

    /// Replace the faults; a mapping that fails conversion leaves them unchanged
    pub fn set_faults(&mut self, paulis: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        let paulis = paulis.map(convert_paulis).transpose()?;
        self.reset();
        if let Some(paulis) = paulis {
            self.inner.add_paulis(&paulis);
        }
        Ok(())
    }

    /// Alias for `get_sign` (backwards compatibility)
    pub fn get_sign_bool(&self) -> bool {
        self.inner.get_sign()
    }

    /// Alias for `get_img` (backwards compatibility)
    pub fn get_img_value(&self) -> u8 {
        self.inner.get_img()
    }

    /// Alias for `to_pauli_string` (backwards compatibility with `PauliFaultProp`)
    pub fn fault_string(&self) -> String {
        self.inner.to_pauli_string()
    }

    /// Alias for weight (backwards compatibility with `PauliFaultProp`)
    pub fn fault_wt(&self) -> usize {
        self.inner.weight()
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        let faults = self.build_faults_dict(py)?;
        let sign = self.inner.get_sign();
        let img = self.inner.get_img();

        let cls = py.get_type::<PyPauliProp>();
        let from_pickle = cls.getattr("_from_pickle")?;
        pyo3::types::PyTuple::new(
            py,
            &[
                from_pickle.into_any(),
                pyo3::types::PyTuple::new(
                    py,
                    &[
                        self.track_sign.into_pyobject(py)?.to_owned().into_any(),
                        faults.into_bound(py).into_any(),
                        sign.into_pyobject(py)?.to_owned().into_any(),
                        img.into_pyobject(py)?.into_any(),
                    ],
                )?
                .into_any(),
            ],
        )
    }

    #[staticmethod]
    #[pyo3(name = "_from_pickle")]
    fn from_pickle(
        track_sign: bool,
        faults: &Bound<'_, PyDict>,
        sign: bool,
        img: u8,
    ) -> PyResult<Self> {
        let mut obj = PyPauliProp::new(track_sign);
        obj.add_paulis(faults)?;
        // Restore sign: if stored sign is negative, flip it (default is false/positive)
        if sign {
            obj.inner.flip_sign();
        }
        // Restore img: add the stored imaginary count
        if img > 0 {
            obj.inner.flip_img(img as usize);
        }
        Ok(obj)
    }

    #[getter]
    fn bindings(slf: PyRef<'_, Self>) -> PyResult<crate::simulator_utils::GateBindingsDict> {
        let py = slf.py();
        let sim_obj: Py<PyAny> = slf.into_bound_py_any(py)?.unbind();
        Ok(crate::simulator_utils::GateBindingsDict::new(
            sim_obj, supports,
        ))
    }

    /// String representation
    fn __repr__(&self) -> String {
        format!("PauliProp({})", self.inner.to_pauli_string())
    }

    /// String representation
    fn __str__(&self) -> String {
        self.inner.to_pauli_string()
    }
}

/// Convert a `{"X"|"Y"|"Z": qubits}` mapping before any of it is applied.
fn convert_paulis(paulis: &Bound<'_, PyDict>) -> PyResult<BTreeMap<String, VecSet<usize>>> {
    let mut btree_map = BTreeMap::new();

    // Iterate a snapshot of the items: iterating a qubit collection can run
    // caller code that mutates the mapping, and PyO3's dict iterator panics on
    // a size change. Iteration errors propagate, so a failing iterable never
    // yields a truncated mapping.
    for item in paulis.items() {
        let (key, value): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item.extract()?;
        let key_str: String = key.extract()?;
        if !matches!(key_str.as_str(), "X" | "Y" | "Z") {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unsupported Pauli key {key_str:?}; use \"X\", \"Y\", or \"Z\""
            )));
        }
        let mut vec_set = VecSet::new();
        for qubit in value.try_iter()? {
            let qubit: usize = qubit?.extract()?;
            vec_set.insert(qubit);
        }
        btree_map.insert(key_str, vec_set);
    }

    Ok(btree_map)
}

impl PyPauliProp {
    // The location has already been validated for the entire batch.
    #[expect(clippy::too_many_lines)]
    fn dispatch_1q_gate(
        &mut self,
        symbol: &str,
        location: usize,
        params: &GateParams<'_, '_>,
    ) -> PyResult<Option<u8>> {
        let q = &[QubitId(location)];
        match symbol {
            "I" => Ok(None),
            "X" => {
                self.inner.x(q);
                Ok(None)
            }
            "Y" => {
                self.inner.y(q);
                Ok(None)
            }
            "Z" => {
                self.inner.z(q);
                Ok(None)
            }
            "H" | "H1" | "H+z+x" => {
                self.inner.h(q);
                Ok(None)
            }
            "H2" | "H-z-x" => {
                self.inner.h2(q);
                Ok(None)
            }
            "H3" | "H+y-z" => {
                self.inner.h3(q);
                Ok(None)
            }
            "H4" | "H-y-z" => {
                self.inner.h4(q);
                Ok(None)
            }
            "H5" | "H-x+y" => {
                self.inner.h5(q);
                Ok(None)
            }
            "H6" | "H-x-y" => {
                self.inner.h6(q);
                Ok(None)
            }
            "F" | "F1" => {
                self.inner.f(q);
                Ok(None)
            }
            "Fdg" | "F1d" | "F1dg" => {
                self.inner.fdg(q);
                Ok(None)
            }
            "F2" => {
                self.inner.f2(q);
                Ok(None)
            }
            "F2dg" | "F2d" => {
                self.inner.f2dg(q);
                Ok(None)
            }
            "F3" => {
                self.inner.f3(q);
                Ok(None)
            }
            "F3dg" | "F3d" => {
                self.inner.f3dg(q);
                Ok(None)
            }
            "F4" => {
                self.inner.f4(q);
                Ok(None)
            }
            "F4dg" | "F4d" => {
                self.inner.f4dg(q);
                Ok(None)
            }
            "Q" | "SX" | "SqrtX" => {
                self.inner.sx(q);
                Ok(None)
            }
            "Qd" | "SXdg" | "SqrtXd" | "SqrtXdg" => {
                self.inner.sxdg(q);
                Ok(None)
            }
            "R" | "SY" | "SqrtY" => {
                self.inner.sy(q);
                Ok(None)
            }
            "Rd" | "SYdg" | "SqrtYd" | "SqrtYdg" => {
                self.inner.sydg(q);
                Ok(None)
            }
            "S" | "SZ" | "SqrtZ" => {
                self.inner.sz(q);
                Ok(None)
            }
            "Sd" | "SZdg" | "SqrtZd" | "SqrtZdg" => {
                self.inner.szdg(q);
                Ok(None)
            }
            "RX" => {
                let angle = params.angle("RX")?;
                self.inner
                    .try_rx(angle, q)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(None)
            }
            "RY" => {
                let angle = params.angle("RY")?;
                self.inner
                    .try_ry(angle, q)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(None)
            }
            "RZ" => {
                let angle = params.angle("RZ")?;
                self.inner
                    .try_rz(angle, q)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(None)
            }
            "RXY1Q" | "R1XY" => {
                let angles = params.angles("RXY1Q", GateType::RXY1Q.angle_arity())?;
                self.inner
                    .try_rxy1q(angles[0], angles[1], q)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(None)
            }
            "U" => {
                let angles = params.angles("U", GateType::U.angle_arity())?;
                self.inner
                    .try_u(angles[0], angles[1], angles[2], q)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(None)
            }
            "PZ" | "PZForced" | "Init" | "Init +Z" | "init |0>" | "leak" | "leak |0>"
            | "unleak |0>" => {
                self.inner.pz(q);
                Ok(None)
            }
            "PNZ" | "Init -Z" | "init |1>" | "leak |1>" | "unleak |1>" => {
                self.inner.pnz(q);
                Ok(None)
            }
            "PX" | "Init +X" | "init |+>" => {
                self.inner.px(q);
                Ok(None)
            }
            "PNX" | "Init -X" | "init |->" => {
                self.inner.pnx(q);
                Ok(None)
            }
            "PY" | "Init +Y" | "init |+i>" => {
                self.inner.py(q);
                Ok(None)
            }
            "PNY" | "Init -Y" | "init |-i>" => {
                self.inner.pny(q);
                Ok(None)
            }
            "MZ" | "MZForced" | "Measure" | "measure Z" | "Measure +Z" => {
                Ok(Some(u8::from(self.inner.mz(q)[0].outcome)))
            }
            "MX" | "Measure +X" | "measure X" => Ok(Some(u8::from(self.inner.mx(q)[0].outcome))),
            "MY" | "Measure +Y" | "measure Y" => Ok(Some(u8::from(self.inner.my(q)[0].outcome))),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unsupported single-qubit gate",
            )),
        }
    }

    // Operands have already been extracted and validated for the entire batch.
    fn dispatch_2q_gate(
        &mut self,
        symbol: &str,
        operands: (QubitId, QubitId),
        params: &GateParams<'_, '_>,
    ) -> PyResult<Option<u8>> {
        let pair = &[operands];
        match symbol {
            "CX" | "CNOT" => {
                self.inner.cx(pair);
                Ok(None)
            }
            "CY" => {
                self.inner.cy(pair);
                Ok(None)
            }
            "CZ" => {
                self.inner.cz(pair);
                Ok(None)
            }
            "SXX" | "SqrtXX" | "MS" | "MSXX" => {
                self.inner.sxx(pair);
                Ok(None)
            }
            "SXXdg" | "SqrtXXd" | "SqrtXXdg" => {
                self.inner.sxxdg(pair);
                Ok(None)
            }
            "SYY" | "SqrtYY" => {
                self.inner.syy(pair);
                Ok(None)
            }
            "SYYdg" | "SqrtYYd" | "SqrtYYdg" => {
                self.inner.syydg(pair);
                Ok(None)
            }
            "SZZ" | "SqrtZZ" => {
                self.inner.szz(pair);
                Ok(None)
            }
            "SZZdg" | "SqrtZZd" | "SqrtZZdg" => {
                self.inner.szzdg(pair);
                Ok(None)
            }
            "SWAP" => {
                self.inner.swap(pair);
                Ok(None)
            }
            "G" | "G2" => {
                self.inner.g(pair);
                Ok(None)
            }
            "Gdg" => {
                self.inner.gdg(pair);
                Ok(None)
            }
            "ISWAP" => {
                self.inner.iswap(pair);
                Ok(None)
            }
            "ISWAPdg" => {
                self.inner.iswapdg(pair);
                Ok(None)
            }
            "RXX" => {
                let angle = params.angle("RXX")?;
                self.inner
                    .try_rxx(angle, pair)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(None)
            }
            "RYY" => {
                let angle = params.angle("RYY")?;
                self.inner
                    .try_ryy(angle, pair)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(None)
            }
            "RXYXY2Q" => {
                let angles = params.angles("RXYXY2Q", GateType::RXYXY2Q.angle_arity())?;
                self.inner
                    .try_rxyxy2q(angles[0], angles[1], pair)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(None)
            }
            "RZZ" => {
                let angle = params.angle("RZZ")?;
                self.inner
                    .try_rzz(angle, pair)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(None)
            }
            "RXXRYYRZZ" | "RZZRYYRXX" | "R2XXYYZZ" | "RXXYYZZ" => {
                let angles = params.angles("RXXRYYRZZ", GateType::RXXRYYRZZ.angle_arity())?;
                self.inner
                    .try_rxxryyrzz(angles[0], angles[1], angles[2], pair)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(None)
            }
            "II" => Ok(None),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Unsupported two-qubit gate",
            )),
        }
    }
}
