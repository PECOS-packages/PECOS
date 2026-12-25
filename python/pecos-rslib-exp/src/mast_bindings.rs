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

use pecos_core::{Angle64, QubitId};
use pecos_simulators::stab_tn::mps::MpsConfig;
use pecos_simulators::stab_tn::stab_mps::mast::{Mast, MastInjectionCounter, ProjectionOrder};
use pecos_simulators::{ArbitraryRotationGateable, QuantumSimulator};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyDict, PyTuple};

/// Python MAST simulator.
///
/// Telemetry and capacity reads report stored state without materializing
/// pending merged RZ rotations. The predetermined half-probability injection
/// outcomes are exact for the untruncated state; after MPS truncation they can
/// differ from the truncated representation's own distribution. Exceeding the
/// constructor's `max_non_clifford` capacity raises `ValueError` before any
/// gate in the call is applied.
/// `remaining_injections` exposes available capacity, and
/// `StabMpsCompile.advise()` reports the required capacity for an analyzed
/// circuit. `project_all()` completes deferred injections explicitly; any MZ
/// gate does so automatically before measuring data. Qubit indices are
/// zero-based, and any bit rows elsewhere in the STN API use `bits[q] == qubit q`.
///
/// # Gate symbols
///
/// The three STN classes accept the same dispatch symbols:
///
/// | Arity | Accepted symbols | Parameters |
/// | --- | --- | --- |
/// | 1 | `I`; `X`; `Y`; `Z` | none |
/// | 1 | `H`, `H1`, `H+z+x`; `F`, `F1`; `Fdg`, `F1d`, `F1dg` | none |
/// | 1 | `SX`, `SqrtX`, `Q`; `SXdg`, `SqrtXdg`, `SqrtXd`, `Qd` | none |
/// | 1 | `SY`, `SqrtY`, `R`; `SYdg`, `SqrtYdg`, `SqrtYd`, `Rd` | none |
/// | 1 | `S`, `SZ`, `SqrtZ`; `Sd`, `SZdg`, `SqrtZdg`, `SqrtZd` | none |
/// | 1 | `RX`; `RY`; `RZ` | `angle` in radians |
/// | 1 | `T`; `Tdg` | none |
/// | 1 | `PZ`, `Init`, `init \|0>`; `PX`, `Init +X`, `init \|+>` | none |
/// | 1 | `MZ`, `Measure`, `measure Z` | none; returns 0 or 1 |
/// | 2 | `CX`, `CNOT`; `CY`; `CZ`; `SXX`; `SXXdg`; `SYY`; `SYYdg`; `SZZ`; `SZZdg`; `SWAP` | none |
/// | 2 | `RZZ` | `angle` in radians |
#[pyclass(name = "Mast", module = "pecos_rslib_exp")]
pub struct PyMast {
    inner: Mast,
}

#[derive(Clone, Copy)]
enum Target {
    Single(QubitId),
    Pair(QubitId, QubitId),
}

/// One symbol and its arguments, shared by the counter and the real simulator.
struct GateCall<'a, 'py> {
    symbol: &'a str,
    params: Option<&'a Bound<'py, PyDict>>,
    angle: Option<Angle64>,
}

impl<'a, 'py> GateCall<'a, 'py> {
    fn new(symbol: &'a str, params: Option<&'a Bound<'py, PyDict>>) -> Self {
        Self {
            symbol,
            params,
            angle: None,
        }
    }

    // Extract only for rotations. Python's __float__ must run at most once.
    fn angle(&mut self) -> PyResult<Angle64> {
        if let Some(angle) = self.angle {
            return Ok(angle);
        }
        let angle = crate::extract_angle(self.params, self.symbol)?;
        self.angle = Some(angle);
        Ok(angle)
    }

    fn apply(
        &mut self,
        sim: &mut impl ArbitraryRotationGateable,
        target: Target,
    ) -> PyResult<Option<u8>> {
        let symbol = self.symbol;
        match target {
            Target::Single(q) => {
                let q = &[q];
                match symbol {
                    "I" => sim.identity(q),
                    "X" => sim.x(q),
                    "Y" => sim.y(q),
                    "Z" => sim.z(q),
                    "H" | "H1" | "H+z+x" => sim.h(q),
                    "F" | "F1" => sim.f(q),
                    "Fdg" | "F1d" | "F1dg" => sim.fdg(q),
                    "SX" | "SqrtX" | "Q" => sim.sx(q),
                    "SXdg" | "SqrtXdg" | "SqrtXd" | "Qd" => sim.sxdg(q),
                    "SY" | "SqrtY" | "R" => sim.sy(q),
                    "SYdg" | "SqrtYdg" | "SqrtYd" | "Rd" => sim.sydg(q),
                    "S" | "SZ" | "SqrtZ" => sim.sz(q),
                    "Sd" | "SZdg" | "SqrtZdg" | "SqrtZd" => sim.szdg(q),
                    "RX" => sim.rx(self.angle()?, q),
                    "RY" => sim.ry(self.angle()?, q),
                    "RZ" => sim.rz(self.angle()?, q),
                    "T" => sim.t(q),
                    "Tdg" => sim.tdg(q),
                    "PZ" | "Init" | "init |0>" => sim.pz(q),
                    "PX" | "Init +X" | "init |+>" => sim.pz(q).h(q),
                    "MZ" | "Measure" | "measure Z" => {
                        return Ok(Some(u8::from(sim.mz(q)[0].outcome)));
                    }
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "Unsupported single-qubit gate: {symbol}"
                        )));
                    }
                }
            }
            Target::Pair(a, b) => {
                let pair = &[(a, b)];
                match symbol {
                    "CX" | "CNOT" => sim.cx(pair),
                    "CY" => sim.cy(pair),
                    "CZ" => sim.cz(pair),
                    "SXX" => sim.sxx(pair),
                    "SXXdg" => sim.sxxdg(pair),
                    "SYY" => sim.syy(pair),
                    "SYYdg" => sim.syydg(pair),
                    "SZZ" => sim.szz(pair),
                    "SZZdg" => sim.szzdg(pair),
                    "SWAP" => sim.swap(pair),
                    "RZZ" => sim.rzz(self.angle()?, pair),
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "Unsupported two-qubit gate: {symbol}"
                        )));
                    }
                }
            }
        };
        Ok(None)
    }
}

impl PyMast {
    fn check_capacity(&self, symbol: &str, counter: &MastInjectionCounter) -> PyResult<()> {
        let remaining = self.inner.remaining_injections();
        let needed = counter.injections();
        if needed > remaining {
            let explanation = if counter.merge_rz() {
                " With merge_rz, each deferred RZ rotation that remains non-Clifford uses a slot when H, CX, a gate built from them, a measurement, or flush applies it."
            } else {
                ""
            };
            let capacity = self.inner.num_ancillas_used() + remaining;
            return Err(PyValueError::new_err(format!(
                "{symbol} exceeds injection capacity (needed {needed}, remaining {remaining}, max_non_clifford={capacity}). Construct Mast with a larger max_non_clifford.{explanation}"
            )));
        }
        Ok(())
    }

    fn run_single(&mut self, gate: &mut GateCall<'_, '_>, target: Target) -> PyResult<Option<u8>> {
        let mut counter = self.inner.injection_counter();
        gate.apply(&mut counter, target)?;
        self.check_capacity(gate.symbol, &counter)?;
        gate.apply(&mut self.inner, target)
    }

    fn check_qubit(&self, q: isize, method: &str) -> PyResult<usize> {
        let num_qubits = self.inner.num_qubits();
        let Ok(q) = usize::try_from(q) else {
            return Err(PyIndexError::new_err(format!(
                "{method}: qubit {q} out of bounds (num_qubits={num_qubits}); use an index in 0..{num_qubits}"
            )));
        };
        if q >= num_qubits {
            return Err(PyIndexError::new_err(format!(
                "{method}: qubit {q} out of bounds (num_qubits={num_qubits}); use an index in 0..{num_qubits}"
            )));
        }
        Ok(q)
    }
}

#[pymethods]
impl PyMast {
    #[new]
    /// Create a MAST simulator.
    ///
    /// `projection_order` accepts `"min_span"` or `"input"`; `None` uses
    /// the Rust default (`"min_span"`). Boolean options are tri-state:
    /// `None` preserves the Rust default, while an explicit bool calls the
    /// corresponding Rust setter. `merge_rz` defaults to false so injection
    /// capacity use remains visible immediately; `StabMps` defaults it to true
    /// for throughput. `max_bond_dim` and
    /// `max_truncation_error` override the coefficient-MPS defaults; the latter
    /// must be finite and non-negative. Calls that would exceed `max_non_clifford`
    /// raise `ValueError` before applying any gate. See `remaining_injections` for
    /// available capacity.
    /// `StabMpsCompile.advise()` reports the required deferred capacity for an
    /// analyzed circuit.
    ///
    /// `seed` initializes PECOS's buffered RapidHash RNG and the tableau. Fresh
    /// instances with the same configuration and call sequence reproduce
    /// stochastic results. For seeded simulators, `reset()` draws the rebuilt
    /// tableau and continuing simulator-RNG seeds from the current simulator
    /// stream rather than replaying the construction stream.
    #[pyo3(signature = (
        num_qubits,
        max_non_clifford,
        seed=None,
        max_bond_dim=None,
        max_truncation_error=None,
        merge_rz=None,
        projection_order=None,
        numerical_flag_redetection=None,
    ))]
    fn new(
        num_qubits: usize,
        max_non_clifford: usize,
        seed: Option<u64>,
        max_bond_dim: Option<usize>,
        max_truncation_error: Option<f64>,
        merge_rz: Option<bool>,
        projection_order: Option<&str>,
        numerical_flag_redetection: Option<bool>,
    ) -> PyResult<Self> {
        if num_qubits.checked_add(max_non_clifford).is_none() {
            return Err(PyValueError::new_err(
                "num_qubits + max_non_clifford exceeds platform capacity",
            ));
        }
        if max_truncation_error.is_some_and(|error| !error.is_finite() || error < 0.0) {
            return Err(PyValueError::new_err(
                "max_truncation_error must be finite and non-negative",
            ));
        }
        let mut mast = if let Some(s) = seed {
            Mast::with_seed(num_qubits, max_non_clifford, s)
        } else {
            Mast::new(num_qubits, max_non_clifford)
        };
        if max_bond_dim.is_some() || max_truncation_error.is_some() {
            let mut config = MpsConfig::default();
            if let Some(value) = max_bond_dim {
                config.max_bond_dim = value;
            }
            if let Some(value) = max_truncation_error {
                config.max_truncation_error = Some(value);
            }
            mast = mast.with_mps_config(config);
        }
        if let Some(value) = merge_rz {
            mast = mast.with_merge_rz(value);
        }
        if let Some(value) = numerical_flag_redetection {
            mast = mast.with_numerical_flag_redetection(value);
        }
        if let Some(order) = projection_order {
            let order = match order {
                "min_span" => ProjectionOrder::MinSpan,
                "input" => ProjectionOrder::Input,
                _ => {
                    return Err(PyValueError::new_err(
                        "projection_order must be 'min_span' or 'input'",
                    ));
                }
            };
            mast = mast.projection_order(order);
        }
        Ok(PyMast { inner: mast })
    }

    /// Reset data, ancillas, capacity use, and diagnostics, returning `self`.
    ///
    /// Configuration is retained. A seeded simulator draws the rebuilt tableau
    /// and continuing simulator-RNG seeds from its current simulator stream,
    /// giving deterministic continuation. An unseeded simulator obtains fresh
    /// entropy.
    fn reset(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf.inner.reset();
        slf
    }

    #[getter]
    /// Number of addressable data qubits.
    ///
    /// Preallocated injection ancillas are internal and excluded.
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    #[getter]
    /// Number of data qubits, equal to `num_qubits` for this binding.
    fn num_data_qubits(&self) -> usize {
        self.inner.num_data_qubits()
    }

    #[getter]
    /// Number of fresh ancilla slots consumed by injections.
    ///
    /// Pending unflushed rotations are not reflected and can consume capacity
    /// when later materialized.
    fn num_ancillas_used(&self) -> usize {
        self.inner.num_ancillas_used()
    }

    #[getter]
    /// Number of additional injections available before capacity is exhausted.
    ///
    /// Pending unflushed rotations are not reflected and can consume capacity
    /// when later materialized.
    /// Calls that would exceed capacity raise `ValueError` before applying any gate.
    fn remaining_injections(&self) -> usize {
        self.inner.remaining_injections()
    }

    #[getter]
    /// Largest bond dimension currently present in the coefficient MPS.
    ///
    /// Pending unflushed operations are not reflected and can later consume
    /// injection capacity. Deferred injections remain unprojected until
    /// `project_all()` or an MZ gate.
    fn max_bond_dim(&self) -> usize {
        self.inner.max_bond_dim()
    }

    #[getter]
    /// Accumulated approximate infidelity from SVD truncation.
    ///
    /// This is a pure stored-state diagnostic: pending merged rotations are not
    /// materialized.
    fn truncation_error(&self) -> f64 {
        self.inner.truncation_error()
    }

    #[getter]
    fn summed_discarded_weight(&self) -> f64 {
        self.inner.summed_discarded_weight()
    }

    #[getter]
    fn lifetime_peak_bond(&self) -> usize {
        self.inner.lifetime_peak_bond()
    }

    #[getter]
    fn branch_vanish_retry_count(&self) -> u64 {
        self.inner.branch_vanish_retry_count()
    }

    #[getter]
    fn deferred_branch_lost_count(&self) -> u64 {
        self.inner.deferred_branch_lost_count()
    }

    #[getter]
    /// Number of SVDs where `max_bond_dim` was the binding cap.
    ///
    /// This is a pure stored-state diagnostic: pending merged rotations are not
    /// materialized.
    fn bond_cap_hits(&self) -> u64 {
        self.inner.bond_cap_hits()
    }

    /// Return diagnostics for deferred magic-state projections since reset.
    ///
    /// Pending unflushed operations are not reflected and can later consume
    /// injection capacity. Each dictionary reports ancilla, support size, MPS
    /// span, and bond dimensions before and after projection.
    fn projection_records(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        self.inner
            .projection_records()
            .iter()
            .map(|record| {
                let result = PyDict::new(py);
                result.set_item("ancilla", record.ancilla)?;
                result.set_item("support_size", record.support_size)?;
                result.set_item("mps_span", record.mps_span)?;
                result.set_item("bond_before", record.bond_before)?;
                result.set_item("bond_after", record.bond_after)?;
                Ok(result.unbind())
            })
            .collect()
    }

    #[getter]
    /// Peak MPS bond dimension observed during deferred projections.
    ///
    /// Returns zero until `project_all()` or an MZ gate projects an injection.
    /// Pending unflushed operations are not reflected and can later consume
    /// injection capacity.
    fn projection_peak_bond(&self) -> usize {
        self.inner.projection_peak_bond()
    }

    /// Return runtime non-Clifford path counters as a dictionary.
    ///
    /// Pending unflushed operations are not reflected and can later consume
    /// injection capacity. Deferred injections remain unprojected.
    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        crate::stab_mps_stats_to_dict(py, &self.inner.stats)
    }

    /// Materialize pending merged RZ rotations.
    ///
    /// Flushing a non-Clifford merged rotation can consume injection capacity.
    /// Raises `ValueError` before flushing any rotation if capacity is insufficient.
    /// This does not project already deferred injections.
    fn flush(&mut self) -> PyResult<()> {
        let mut counter = self.inner.injection_counter();
        counter.flush();
        self.check_capacity("flush", &counter)?;
        self.inner.flush();
        Ok(())
    }

    /// Project all deferred magic-state ancillas and apply their corrections.
    ///
    /// This is the explicit MAST completion step. An MZ gate calls it
    /// automatically before measuring the requested data qubit.
    fn project_all(&mut self) {
        self.inner.project_all();
    }

    // ---- Gate dispatch ----

    /// Apply one accepted gate symbol to one data qubit.
    ///
    /// `location` is zero-based. RX, RY, and RZ require
    /// `params={"angle": radians}`. MZ returns `0` or `1` and first completes
    /// every deferred injection; other gates return `None`. Raises `IndexError`
    /// for an invalid qubit and `ValueError` for an unknown symbol, invalid angle,
    /// or insufficient injection capacity before applying the gate. See `run_gate`
    /// for the complete symbol table.
    #[pyo3(signature = (symbol, location, params=None))]
    fn run_1q_gate(
        &mut self,
        symbol: &str,
        location: isize,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Option<u8>> {
        let location = self.check_qubit(location, symbol)?;
        let mut gate = GateCall::new(symbol, params);
        self.run_single(&mut gate, Target::Single(QubitId(location)))
    }

    /// Apply one accepted two-qubit gate to an ordered data-qubit pair.
    ///
    /// `location` must be a two-element tuple of distinct zero-based indices;
    /// the first is the control for controlled gates. RZZ requires
    /// `params={"angle": radians}`. Raises `IndexError` for an invalid qubit and
    /// `ValueError` for invalid arguments or insufficient injection capacity
    /// before applying the gate. See `run_gate` for the complete symbol table.
    #[pyo3(signature = (symbol, location, params=None))]
    fn run_2q_gate(
        &mut self,
        symbol: &str,
        location: &Bound<'_, PyTuple>,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Option<u8>> {
        if location.len() != 2 {
            return Err(PyValueError::new_err(
                "Two-qubit gate requires exactly 2 qubit locations",
            ));
        }
        let q1 = self.check_qubit(location.get_item(0)?.extract::<isize>()?, symbol)?;
        let q2 = self.check_qubit(location.get_item(1)?.extract::<isize>()?, symbol)?;
        if q1 == q2 {
            return Err(PyValueError::new_err(
                "Two-qubit gate requires distinct qubit locations",
            ));
        }
        let mut gate = GateCall::new(symbol, params);
        self.run_single(&mut gate, Target::Pair(QubitId(q1), QubitId(q2)))
    }

    /// Apply a gate to a set of one- or two-qubit locations.
    ///
    /// `locations` must be a `set`; each item is either a zero-based qubit
    /// integer, a 1-tuple, or an ordered two-integer tuple. Rotation keyword `angle` is in
    /// radians. The returned dictionary contains entries only for measurement
    /// locations, mapped to integer outcomes. Bit-bearing results use the
    /// shared convention `bits[q] == qubit q` wherever represented as rows.
    ///
    /// # Gate symbols
    ///
    /// | Arity | Accepted symbols | Parameters |
    /// | --- | --- | --- |
    /// | 1 | `I`; `X`; `Y`; `Z` | none |
    /// | 1 | `H`, `H1`, `H+z+x`; `F`, `F1`; `Fdg`, `F1d`, `F1dg` | none |
    /// | 1 | `SX`, `SqrtX`, `Q`; `SXdg`, `SqrtXdg`, `SqrtXd`, `Qd` | none |
    /// | 1 | `SY`, `SqrtY`, `R`; `SYdg`, `SqrtYdg`, `SqrtYd`, `Rd` | none |
    /// | 1 | `S`, `SZ`, `SqrtZ`; `Sd`, `SZdg`, `SqrtZdg`, `SqrtZd` | none |
    /// | 1 | `RX`; `RY`; `RZ` | `angle` in radians |
    /// | 1 | `T`; `Tdg` | none |
    /// | 1 | `PZ`, `Init`, `init \|0>`; `PX`, `Init +X`, `init \|+>` | none |
    /// | 1 | `MZ`, `Measure`, `measure Z` | none; returns 0 or 1 |
    /// | 2 | `CX`, `CNOT`; `CY`; `CZ`; `SXX`; `SXXdg`; `SYY`; `SYYdg`; `SZZ`; `SZZdg`; `SWAP` | none |
    /// | 2 | `RZZ` | `angle` in radians |
    ///
    /// All locations are validated before any gate is applied.
    /// Raises `TypeError` for the wrong Python shape, `IndexError` for an
    /// out-of-range qubit, and `ValueError` for bad or mixed arity, repeated
    /// pair members, overlapping locations, an unsupported symbol, an invalid
    /// angle, or insufficient injection capacity for the entire call.
    #[pyo3(signature = (symbol, locations, **params))]
    fn run_gate(
        &mut self,
        symbol: &str,
        locations: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyDict>>,
        py: Python<'_>,
    ) -> PyResult<Py<PyDict>> {
        let validated =
            crate::validate_gate_locations(symbol, locations, |q| self.check_qubit(q, symbol))?;
        let mut gate = GateCall::new(symbol, params);
        let mut counter = self.inner.injection_counter();
        let mut targets = Vec::with_capacity(validated.len());
        for (location, target) in validated {
            // Keep only the validated indices for replay. User conversions must
            // finish before any location is applied to Mast.
            let target = match target {
                crate::GateTarget::Single(q) => Target::Single(QubitId(usize::try_from(q)?)),
                crate::GateTarget::Pair(pair) => {
                    let (a, b) = pair.extract::<(usize, usize)>()?;
                    Target::Pair(QubitId(a), QubitId(b))
                }
            };
            gate.apply(&mut counter, target)?;
            targets.push((location, target));
        }
        self.check_capacity(symbol, &counter)?;
        let mut measurements = Vec::new();
        for (location, target) in targets {
            if let Some(value) = gate.apply(&mut self.inner, target)? {
                measurements.push((location, value));
            }
        }
        // Hashing or comparing the original Python keys can run user code.
        // Finish all measurements before building the result dictionary.
        Ok(measurements.into_py_dict(py)?.unbind())
    }
}
