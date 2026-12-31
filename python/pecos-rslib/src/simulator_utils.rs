// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Simulator utilities implemented in Rust.
//!
//! This module provides `GateBindingsDict` and `TableauWrapper` classes
//! that were previously implemented in Python.

use pecos_core::gate_type::GateType;
use pyo3::exceptions::PyKeyError;
use pyo3::ffi::c_str;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyModule};
use std::collections::HashMap;

use crate::dtypes::AngleParam;
use crate::sparse_stab_bindings::adjust_tableau_string;

/// Validate a pair before dispatch can panic inside a simulator.
/// Growable Pauli trackers have no fixed capacity.
pub(crate) fn validate_pair(
    gate: &str,
    a: usize,
    b: usize,
    capacity: Option<usize>,
) -> PyResult<()> {
    if a == b {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{gate} requires distinct qubits; repeated qubit {a}"
        )));
    }
    for qubit in [a, b] {
        validate_qubit(gate, qubit, capacity)?;
    }
    Ok(())
}

/// Check a fixed-register operand before invoking a simulator.
pub(crate) fn validate_qubit(gate: &str, qubit: usize, capacity: Option<usize>) -> PyResult<()> {
    if let Some(size) = capacity
        && qubit >= size
    {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{gate}: qubit {qubit} is outside the {size}-qubit register"
        )));
    }
    Ok(())
}

/// Reject overlap across an entire batch before any simulator dispatch.
pub(crate) fn validate_distinct_qubits(
    gate: &str,
    qubits: impl IntoIterator<Item = usize>,
) -> PyResult<()> {
    let dups = pecos_core::duplicate_qubits(qubits);
    if !dups.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{gate} requires distinct qubits; duplicated qubits: {dups:?}"
        )));
    }
    Ok(())
}

/// Extract a single caller-supplied index with an actionable error.
pub(crate) fn extract_qubit(gate: &str, location: &Bound<'_, PyAny>) -> PyResult<usize> {
    location.extract().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "{gate}: expected a non-negative qubit index, got {location:?}"
        ))
    })
}

/// Extract operands exactly once, with a gate-named error for malformed locations.
pub(crate) fn extract_pair(
    gate: &str,
    location: &Bound<'_, PyAny>,
) -> PyResult<(QubitId, QubitId)> {
    let invalid_location = || {
        pyo3::exceptions::PyValueError::new_err(format!(
            "{gate}: expected a 2-tuple of non-negative qubit indices, got {location:?}"
        ))
    };
    let tuple = location.cast::<PyTuple>().map_err(|_| invalid_location())?;
    if tuple.len() != 2 {
        return Err(invalid_location());
    }
    let (a, b): (usize, usize) = tuple.extract().map_err(|_| invalid_location())?;
    Ok((QubitId(a), QubitId(b)))
}

/// Return the qubit and whether the caller wrote it as a 1-tuple.
fn extract_validated_single(
    symbol: &str,
    location: &Bound<'_, PyAny>,
    capacity: Option<usize>,
) -> PyResult<(usize, bool)> {
    let invalid = || {
        pyo3::exceptions::PyValueError::new_err(format!(
            "{symbol}: expected a non-negative qubit index or 1-tuple, got {location:?}"
        ))
    };
    let (qubit, tuple) = if let Ok(tuple) = location.cast::<PyTuple>() {
        if tuple.len() != 1 {
            return Err(invalid());
        }
        let qubit = tuple
            .get_item(0)?
            .extract::<usize>()
            .map_err(|_| invalid())?;
        (qubit, true)
    } else {
        (location.extract::<usize>().map_err(|_| invalid())?, false)
    };
    validate_qubit(symbol, qubit, capacity)?;
    Ok((qubit, tuple))
}

fn collect_validated_pairs(
    symbol: &str,
    locations: &[Bound<'_, PyAny>],
    capacity: Option<usize>,
) -> PyResult<Vec<(QubitId, QubitId)>> {
    let pairs = locations
        .iter()
        .map(|location| {
            let (a, b) = extract_pair(symbol, location)?;
            validate_pair(symbol, a.0, b.0, capacity)?;
            Ok((a, b))
        })
        .collect::<PyResult<Vec<_>>>()?;
    validate_distinct_qubits(symbol, pairs.iter().flat_map(|(a, b)| [a.0, b.0]))?;
    Ok(pairs)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Symbol {
    I,
    X,
    Y,
    Z,
    H,
    H2,
    H3,
    H4,
    H5,
    H6,
    F,
    Fdg,
    F2,
    F2dg,
    F3,
    F3dg,
    F4,
    F4dg,
    Sx,
    Sxdg,
    Sy,
    Sydg,
    Sz,
    Szdg,
    T,
    Tdg,
    Pz,
    PzForced,
    Pnz,
    Px,
    Pnx,
    Py,
    Pny,
    InitZ,
    InitNz,
    InitX,
    InitNx,
    InitY,
    InitNy,
    Mz,
    MzForced,
    MeasureZ,
    Mx,
    My,
    Rx,
    Ry,
    Rz,
    Rxy1q,
    U,
    Cx,
    Cy,
    Cz,
    Sxx,
    Msxx,
    Sxxdg,
    Syy,
    Syydg,
    Szz,
    Szzdg,
    Swap,
    G,
    Gdg,
    Iswap,
    Iswapdg,
    Rxx,
    Ryy,
    Rzz,
    Rxyxy2q,
    RxxRyyRzz,
    Ii,
    Crx,
    Cry,
    Crz,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ParameterMode {
    None,
    Angle,
    Radians,
    Angles2,
    Angles3,
    /// Required on forcing simulators; accepted without effect by PauliProp.
    ForcedOutcome,
    /// Optional on every supporting simulator; only forcing simulators use it.
    OptionalForcedOutcome,
}

impl ParameterMode {
    const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Angle => "angle",
            Self::Radians => "radians",
            Self::Angles2 => "angles:2",
            Self::Angles3 => "angles:3",
            Self::ForcedOutcome => "forced_outcome",
            Self::OptionalForcedOutcome => "optional_forced_outcome",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SymbolEntry {
    pub(crate) spelling: &'static str,
    pub(crate) symbol: Symbol,
    pub(crate) parameter_mode: ParameterMode,
}

impl SymbolEntry {
    pub(crate) const fn is_measurement(self) -> bool {
        matches!(
            self.symbol,
            Symbol::Mz | Symbol::MzForced | Symbol::MeasureZ | Symbol::Mx | Symbol::My
        )
    }

    pub(crate) const fn qubit_count(self) -> u8 {
        if matches!(
            self.symbol,
            Symbol::Cx
                | Symbol::Cy
                | Symbol::Cz
                | Symbol::Sxx
                | Symbol::Msxx
                | Symbol::Sxxdg
                | Symbol::Syy
                | Symbol::Syydg
                | Symbol::Szz
                | Symbol::Szzdg
                | Symbol::Swap
                | Symbol::G
                | Symbol::Gdg
                | Symbol::Iswap
                | Symbol::Iswapdg
                | Symbol::Rxx
                | Symbol::Ryy
                | Symbol::Rzz
                | Symbol::Rxyxy2q
                | Symbol::RxxRyyRzz
                | Symbol::Ii
                | Symbol::Crx
                | Symbol::Cry
                | Symbol::Crz
        ) {
            2
        } else {
            1
        }
    }
}

macro_rules! symbol_entries {
    ($($symbol:ident, $mode:ident, [$($spelling:literal),+ $(,)?];)+) => {
        &[
            $($(SymbolEntry {
                spelling: $spelling,
                symbol: Symbol::$symbol,
                parameter_mode: ParameterMode::$mode,
            }),+),+
        ]
    };
}

macro_rules! supports_exact {
    ($entry:ident; $($symbol:ident => [$($spelling:literal),+ $(,)?];)+) => {
        match $entry.symbol {
            $($crate::simulator_utils::Symbol::$symbol => matches!($entry.spelling, $($spelling)|+),)+
            _ => false,
        }
    };
}

pub(crate) use supports_exact;

#[cfg(test)]
pub(crate) fn surface_test_params<'py>(py: Python<'py>, entry: &SymbolEntry) -> Bound<'py, PyDict> {
    let params = pyo3::types::PyDict::new(py);
    match entry.parameter_mode {
        ParameterMode::None => {}
        ParameterMode::Angle | ParameterMode::Radians => {
            params
                .set_item("angle", std::f64::consts::FRAC_PI_2)
                .unwrap();
        }
        ParameterMode::Angles2 => {
            params
                .set_item("angles", (std::f64::consts::FRAC_PI_2, 0.0))
                .unwrap();
        }
        ParameterMode::Angles3 => {
            params.set_item("angles", (0.0, 0.0, 0.0)).unwrap();
        }
        ParameterMode::ForcedOutcome | ParameterMode::OptionalForcedOutcome => {
            params.set_item("forced_outcome", 1).unwrap();
        }
    }
    params
}

/// Batched dispatch omits measured zeros; per-location dispatch may include them.
#[cfg(test)]
pub(crate) fn surface_test_measurement(output: &Bound<'_, PyDict>) -> u8 {
    output
        .get_item(0)
        .unwrap()
        .map_or(0, |value| value.extract().unwrap())
}

#[cfg(test)]
macro_rules! direct_surface_test {
    ($name:ident, $simulator:expr, ignored_forcing = ($seeded:expr, $snapshot:expr)) => {
        $crate::simulator_utils::direct_surface_test!($name, $simulator);
        $crate::simulator_utils::ignored_forced_surface_test!($seeded, $snapshot);
    };
    ($name:ident, $simulator:expr) => {
        #[test]
        fn $name() {
            pyo3::Python::initialize();
            pyo3::Python::attach(|py| {
                for entry in $crate::simulator_utils::SYMBOL_ENTRIES {
                    let mut simulator = $simulator;
                    let params = $crate::simulator_utils::surface_test_params(py, entry);
                    let params = (!params.is_empty()).then_some(&params);
                    let accepted = if entry.qubit_count() == 1 {
                        simulator.run_1q_gate(entry.spelling, 0, params).is_ok()
                    } else {
                        let location = pyo3::types::PyTuple::new(py, [0_usize, 1_usize]).unwrap();
                        simulator
                            .run_2q_gate(entry.spelling, &location, params)
                            .is_ok()
                    };

                    assert_eq!(
                        accepted,
                        supports(entry),
                        "direct dispatch and support predicate disagree for {}",
                        entry.spelling
                    );
                }

                let empty_locations = pyo3::types::PySet::empty(py).unwrap();
                let mut unsupported_simulator = $simulator;
                let unsupported_error = unsupported_simulator
                    .run_gate_highlevel("NOPE", empty_locations.as_any(), None, py)
                    .unwrap_err();
                assert!(
                    unsupported_error
                        .to_string()
                        .contains("Unsupported single-qubit gate: NOPE")
                );

                let supported_spelling = $crate::simulator_utils::SYMBOL_ENTRIES
                    .iter()
                    .find(|entry| supports(entry))
                    .unwrap()
                    .spelling;
                let mut supported_simulator = $simulator;
                let output = supported_simulator
                    .run_gate_highlevel(supported_spelling, empty_locations.as_any(), None, py)
                    .unwrap();
                assert!(output.bind(py).is_empty());
            });
        }

        #[test]
        fn forced_parameter_modes_match_surface() {
            use $crate::simulator_utils::ParameterMode;
            pyo3::Python::initialize();
            pyo3::Python::attach(|py| {
                for entry in $crate::simulator_utils::SYMBOL_ENTRIES {
                    if !supports(entry)
                        || !matches!(
                            entry.parameter_mode,
                            ParameterMode::ForcedOutcome | ParameterMode::OptionalForcedOutcome
                        )
                    {
                        continue;
                    }
                    for forced in [None, Some(0), Some(1)] {
                        let mut simulator = $simulator;
                        simulator.run_1q_gate("H", 0, None).unwrap();
                        let pair = pyo3::types::PyTuple::new(py, [0, 1]).unwrap();
                        simulator.run_2q_gate("CX", &pair, None).unwrap();
                        let params = pyo3::types::PyDict::new(py);
                        if let Some(forced) = forced {
                            params.set_item("forced_outcome", forced).unwrap();
                        }
                        let result = simulator.run_1q_gate(
                            entry.spelling,
                            0,
                            (!params.is_empty()).then_some(&params),
                        );
                        if PREPARATION.reads_forced_outcome
                            && entry.parameter_mode == ParameterMode::ForcedOutcome
                            && forced.is_none()
                        {
                            let error = result.unwrap_err();
                            assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
                            assert!(error.to_string().contains("requires"));
                            assert!(error.to_string().contains(entry.spelling));
                        } else {
                            let outcome = result.unwrap();
                            if PREPARATION.reads_forced_outcome
                                && let Some(forced) = forced
                            {
                                assert_eq!(
                                    outcome,
                                    if entry.is_measurement() {
                                        Some(forced)
                                    } else {
                                        None
                                    },
                                    "{}",
                                    entry.spelling
                                );
                                assert_eq!(
                                    simulator.run_1q_gate("MZ", 0, None).unwrap(),
                                    Some(if entry.is_measurement() { forced } else { 0 }),
                                    "{}",
                                    entry.spelling
                                );
                                assert_eq!(
                                    simulator.run_1q_gate("MZ", 1, None).unwrap(),
                                    Some(forced),
                                    "{}",
                                    entry.spelling
                                );
                            }
                        }
                    }
                }
            });
        }
    };
}

#[cfg(test)]
pub(crate) use direct_surface_test;

/// Compare canonical Z gates with their existing forced spellings, including state.
#[cfg(test)]
macro_rules! forced_z_surface_test {
    ($name:ident, $simulator:expr, $canonical:literal, $aliases:expr, $measurement:literal) => {
        #[test]
        fn $name() {
            pyo3::Python::initialize();
            pyo3::Python::attach(|py| {
                for seed in 0..16 {
                    for forced in [0_u8, 1] {
                        for entangled in [false, true] {
                            for highlevel in [false, true] {
                                for alias in $aliases {
                                    let mut canonical = ($simulator)(seed);
                                    let mut reference = ($simulator)(seed);
                                    for sim in [&mut canonical, &mut reference] {
                                        sim.run_1q_gate("H", 0, None).unwrap();
                                        if entangled {
                                            let pair =
                                                pyo3::types::PyTuple::new(py, [0, 1]).unwrap();
                                            sim.run_2q_gate("CX", &pair, None).unwrap();
                                        }
                                    }
                                    let params = pyo3::types::PyDict::new(py);
                                    params.set_item("forced_outcome", forced).unwrap();
                                    let mut outcomes = Vec::new();
                                    for (sim, spelling) in
                                        [(&mut canonical, $canonical), (&mut reference, *alias)]
                                    {
                                        let outcome = if highlevel {
                                            let locations =
                                                pyo3::types::PySet::new(py, [0]).unwrap();
                                            let output = sim
                                                .run_gate_highlevel(
                                                    spelling,
                                                    locations.as_any(),
                                                    Some(&params),
                                                    py,
                                                )
                                                .unwrap();
                                            if $measurement {
                                                Some(
                                                    output
                                                        .bind(py)
                                                        .get_item(0)
                                                        .unwrap()
                                                        .map_or(0, |value| {
                                                            value.extract::<u8>().unwrap()
                                                        }),
                                                )
                                            } else {
                                                assert!(output.bind(py).is_empty());
                                                None
                                            }
                                        } else {
                                            sim.run_1q_gate(spelling, 0, Some(&params)).unwrap()
                                        };
                                        outcomes.push(outcome);
                                    }
                                    let context = format!(
                                        "{} vs {alias}, seed={seed}, forced={forced}, \
                                         entangled={entangled}, highlevel={highlevel}",
                                        $canonical
                                    );
                                    assert_eq!(outcomes[0], outcomes[1], "{context}");
                                    assert_eq!(
                                        outcomes[0],
                                        if $measurement { Some(forced) } else { None },
                                        "{context}"
                                    );
                                    assert_eq!(
                                        canonical.stab_tableau(),
                                        reference.stab_tableau(),
                                        "{context}"
                                    );
                                    assert_eq!(
                                        canonical.destab_tableau(),
                                        reference.destab_tableau(),
                                        "{context}"
                                    );
                                    assert_eq!(
                                        canonical.run_1q_gate("MZ", 0, None).unwrap(),
                                        Some(if $measurement { forced } else { 0 }),
                                        "{context}"
                                    );
                                    if entangled {
                                        assert_eq!(
                                            canonical.run_1q_gate("MZ", 1, None).unwrap(),
                                            Some(forced),
                                            "{context}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    };
}

#[cfg(test)]
pub(crate) use forced_z_surface_test;

/// Exercise each Z spelling against the random path with an identical RNG stream.
#[cfg(test)]
macro_rules! random_z_surface_test {
    ($name:ident, $simulator:expr, $measurement:literal) => {
        #[test]
        fn $name() {
            use $crate::simulator_utils::{ParameterMode, SYMBOL_ENTRIES};
            pyo3::Python::initialize();
            pyo3::Python::attach(|py| {
                for entry in SYMBOL_ENTRIES.iter().filter(|entry| {
                    supports(entry)
                        && entry.is_measurement() == $measurement
                        && matches!(
                            entry.parameter_mode,
                            ParameterMode::ForcedOutcome | ParameterMode::OptionalForcedOutcome
                        )
                }) {
                    for seed in 0..16 {
                        for highlevel in [false, true] {
                            let mut actual = ($simulator)(seed);
                            let mut expected = ($simulator)(seed);
                            let pair = pyo3::types::PyTuple::new(py, [0, 1]).unwrap();
                            for sim in [&mut actual, &mut expected] {
                                sim.run_1q_gate("H", 0, None).unwrap();
                                sim.run_2q_gate("CX", &pair, None).unwrap();
                            }
                            let params = pyo3::types::PyDict::new(py);
                            params.set_item("forced_outcome", -1).unwrap();
                            let reference = if $measurement { "MZ" } else { "PZ" };
                            let context =
                                format!("{}, seed={seed}, highlevel={highlevel}", entry.spelling);
                            if highlevel {
                                let locations = pyo3::types::PySet::new(py, [0]).unwrap();
                                let output = actual
                                    .run_gate_highlevel(
                                        entry.spelling,
                                        locations.as_any(),
                                        Some(&params),
                                        py,
                                    )
                                    .unwrap();
                                let baseline = expected
                                    .run_gate_highlevel(reference, locations.as_any(), None, py)
                                    .unwrap();
                                if $measurement {
                                    assert_eq!(
                                        $crate::simulator_utils::surface_test_measurement(
                                            output.bind(py)
                                        ),
                                        $crate::simulator_utils::surface_test_measurement(
                                            baseline.bind(py)
                                        ),
                                        "{context}"
                                    );
                                } else {
                                    assert!(
                                        output.bind(py).is_empty() && baseline.bind(py).is_empty()
                                    );
                                }
                            } else {
                                assert_eq!(
                                    actual
                                        .run_1q_gate(entry.spelling, 0, Some(&params))
                                        .unwrap(),
                                    expected.run_1q_gate(reference, 0, None).unwrap(),
                                    "{context}"
                                );
                            }
                            assert_eq!(actual.stab_tableau(), expected.stab_tableau(), "{context}");
                            assert_eq!(
                                actual.destab_tableau(),
                                expected.destab_tableau(),
                                "{context}"
                            );
                            // The sentinel must consume randomness exactly like an unforced call.
                            for _ in 0..4 {
                                actual.run_1q_gate("H", 0, None).unwrap();
                                expected.run_1q_gate("H", 0, None).unwrap();
                                assert_eq!(
                                    actual.run_1q_gate("MZ", 0, None).unwrap(),
                                    expected.run_1q_gate("MZ", 0, None).unwrap(),
                                    "{context}"
                                );
                            }
                        }
                    }
                }
            });
        }
    };
}

#[cfg(test)]
pub(crate) use random_z_surface_test;

#[cfg(test)]
macro_rules! invalid_forced_z_surface_test {
    ($simulator:expr) => {
        #[test]
        fn invalid_forced_z_values_are_rejected() {
            use $crate::simulator_utils::{ParameterMode, SYMBOL_ENTRIES};
            pyo3::Python::initialize();
            pyo3::Python::attach(|py| {
                for entry in SYMBOL_ENTRIES.iter().filter(|entry| {
                    supports(entry)
                        && matches!(
                            entry.parameter_mode,
                            ParameterMode::ForcedOutcome | ParameterMode::OptionalForcedOutcome
                        )
                }) {
                    for value in [-2_i64, 2, i64::MAX] {
                        for highlevel in [false, true] {
                            let mut sim = $simulator;
                            sim.run_1q_gate("H", 0, None).unwrap();
                            let before = (sim.stab_tableau(), sim.destab_tableau());
                            let params = pyo3::types::PyDict::new(py);
                            params.set_item("forced_outcome", value).unwrap();
                            let error = if highlevel {
                                let locations = pyo3::types::PySet::new(py, [0]).unwrap();
                                sim.run_gate_highlevel(
                                    entry.spelling,
                                    locations.as_any(),
                                    Some(&params),
                                    py,
                                )
                                .unwrap_err()
                            } else {
                                sim.run_1q_gate(entry.spelling, 0, Some(&params))
                                    .unwrap_err()
                            };
                            assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
                            assert!(error.to_string().contains(entry.spelling));
                            assert!(error.to_string().contains("forced_outcome"));
                            assert_eq!((sim.stab_tableau(), sim.destab_tableau()), before);
                        }
                    }
                }
            });
        }
    };
}

#[cfg(test)]
pub(crate) use invalid_forced_z_surface_test;

/// Verify ignored parameters for the entire supported surface, including state.
#[cfg(test)]
macro_rules! ignored_forced_surface_test {
    ($simulator:expr, $snapshot:expr) => {
        #[test]
        fn forced_outcome_is_ignored() {
            pyo3::Python::initialize();
            pyo3::Python::attach(|py| {
                for entry in $crate::simulator_utils::SYMBOL_ENTRIES
                    .iter()
                    .filter(|entry| supports(entry))
                {
                    for seed in 0..8 {
                        for forced in [-1, 0, 1, 2] {
                            for highlevel in [false, true] {
                                let mut actual = ($simulator)(seed);
                                let mut expected = ($simulator)(seed);
                                let pair = pyo3::types::PyTuple::new(py, [0, 1]).unwrap();
                                for sim in [&mut actual, &mut expected] {
                                    sim.run_1q_gate("H", 0, None).unwrap();
                                    sim.run_2q_gate("CX", &pair, None).unwrap();
                                }
                                let baseline =
                                    $crate::simulator_utils::surface_test_params(py, entry);
                                if baseline.contains("forced_outcome").unwrap() {
                                    baseline.del_item("forced_outcome").unwrap();
                                }
                                let params = baseline.copy().unwrap();
                                params.set_item("forced_outcome", forced).unwrap();
                                let context = format!(
                                    "{}, seed={seed}, forced={forced}, highlevel={highlevel}",
                                    entry.spelling
                                );
                                if highlevel {
                                    let locations = if entry.qubit_count() == 1 {
                                        pyo3::types::PySet::new(py, [0]).unwrap()
                                    } else {
                                        pyo3::types::PySet::new(py, [&pair]).unwrap()
                                    };
                                    let output = actual
                                        .run_gate_highlevel(
                                            entry.spelling,
                                            locations.as_any(),
                                            Some(&params),
                                            py,
                                        )
                                        .unwrap();
                                    let reference = expected
                                        .run_gate_highlevel(
                                            entry.spelling,
                                            locations.as_any(),
                                            (!baseline.is_empty()).then_some(&baseline),
                                            py,
                                        )
                                        .unwrap();
                                    if entry.is_measurement() {
                                        assert_eq!(
                                            $crate::simulator_utils::surface_test_measurement(
                                                output.bind(py)
                                            ),
                                            $crate::simulator_utils::surface_test_measurement(
                                                reference.bind(py)
                                            ),
                                            "{context}"
                                        );
                                    } else {
                                        assert!(
                                            output.bind(py).is_empty()
                                                && reference.bind(py).is_empty()
                                        );
                                    }
                                } else {
                                    let output = if entry.qubit_count() == 1 {
                                        actual
                                            .run_1q_gate(entry.spelling, 0, Some(&params))
                                            .unwrap()
                                    } else {
                                        actual
                                            .run_2q_gate(entry.spelling, &pair, Some(&params))
                                            .unwrap()
                                    };
                                    let reference = if entry.qubit_count() == 1 {
                                        expected
                                            .run_1q_gate(entry.spelling, 0, Some(&baseline))
                                            .unwrap()
                                    } else {
                                        expected
                                            .run_2q_gate(entry.spelling, &pair, Some(&baseline))
                                            .unwrap()
                                    };
                                    assert_eq!(output, reference, "{context}");
                                }
                                assert_eq!(
                                    ($snapshot)(&mut actual),
                                    ($snapshot)(&mut expected),
                                    "{context}"
                                );
                            }
                        }
                    }
                }
            });
        }
    };
}

#[cfg(test)]
pub(crate) use ignored_forced_surface_test;

/// Exact gate spellings accepted by at least one Rust-backed simulator.
pub(crate) const SYMBOL_ENTRIES: &[SymbolEntry] = symbol_entries! {
    I, None, ["I"];
    X, None, ["X"];
    Y, None, ["Y"];
    Z, None, ["Z"];
    H, None, ["H", "H1", "H+z+x"];
    H2, None, ["H2", "H-z-x"];
    H3, None, ["H3", "H+y-z"];
    H4, None, ["H4", "H-y-z"];
    H5, None, ["H5", "H-x+y"];
    H6, None, ["H6", "H-x-y"];
    F, None, ["F", "F1"];
    Fdg, None, ["Fdg", "F1d", "F1dg"];
    F2, None, ["F2"];
    F2dg, None, ["F2dg", "F2d"];
    F3, None, ["F3"];
    F3dg, None, ["F3dg", "F3d"];
    F4, None, ["F4"];
    F4dg, None, ["F4dg", "F4d"];
    Sx, None, ["Q", "SX", "SqrtX"];
    Sxdg, None, ["Qd", "SXdg", "SqrtXd", "SqrtXdg"];
    Sy, None, ["R", "SY", "SqrtY"];
    Sydg, None, ["Rd", "SYdg", "SqrtYd", "SqrtYdg"];
    Sz, None, ["S", "SZ", "SqrtZ"];
    Szdg, None, ["Sd", "SZdg", "SqrtZd", "SqrtZdg"];
    T, None, ["T"];
    Tdg, None, ["Tdg"];
    Pz, OptionalForcedOutcome, ["PZ"];
    PzForced, ForcedOutcome, ["PZForced"];
    Pnz, None, ["PNZ"];
    Px, None, ["PX"];
    Pnx, None, ["PNX"];
    Py, None, ["PY"];
    Pny, None, ["PNY"];
    InitZ, OptionalForcedOutcome,
        ["Init", "Init +Z", "init |0>", "leak", "leak |0>", "unleak |0>"];
    InitNz, None, ["Init -Z", "init |1>", "leak |1>", "unleak |1>"];
    InitX, None, ["Init +X", "init |+>"];
    InitNx, None, ["Init -X", "init |->"];
    InitY, None, ["Init +Y", "init |+i>"];
    InitNy, None, ["Init -Y", "init |-i>"];
    Mz, OptionalForcedOutcome, ["MZ"];
    MzForced, ForcedOutcome, ["MZForced"];
    MeasureZ, OptionalForcedOutcome, ["Measure", "measure Z", "Measure +Z"];
    Mx, None, ["MX", "Measure +X", "measure X"];
    My, None, ["MY", "Measure +Y", "measure Y"];
    Rx, Angle, ["RX"];
    Ry, Angle, ["RY"];
    Rz, Angle, ["RZ"];
    Rxy1q, Angles2, ["RXY1Q", "R1XY"];
    U, Angles3, ["U"];
    Cx, None, ["CX", "CNOT"];
    Cy, None, ["CY"];
    Cz, None, ["CZ"];
    Sxx, None, ["SXX", "SqrtXX"];
    Msxx, None, ["MS", "MSXX"];
    Sxxdg, None, ["SXXdg", "SqrtXXd", "SqrtXXdg"];
    Syy, None, ["SYY", "SqrtYY"];
    Syydg, None, ["SYYdg", "SqrtYYd", "SqrtYYdg"];
    Szz, None, ["SZZ", "SqrtZZ"];
    Szzdg, None, ["SZZdg", "SqrtZZd", "SqrtZZdg"];
    Swap, None, ["SWAP"];
    G, None, ["G", "G2"];
    Gdg, None, ["Gdg"];
    Iswap, None, ["ISWAP"];
    Iswapdg, None, ["ISWAPdg"];
    Rxx, Angle, ["RXX"];
    Ryy, Angle, ["RYY"];
    Rzz, Angle, ["RZZ"];
    Rxyxy2q, Angles2, ["RXYXY2Q"];
    RxxRyyRzz, Angles3, ["RXXRYYRZZ", "RZZRYYRXX", "R2XXYYZZ", "RXXYYZZ"];
    Ii, None, ["II"];
    // Boundary spellings lowered before simulator dispatch.
    Crx, Radians, ["CRX"];
    Cry, Radians, ["CRY"];
    Crz, Radians, ["CRZ"];
};

pub(crate) fn resolve_symbol(spelling: &str) -> Option<&'static SymbolEntry> {
    SYMBOL_ENTRIES
        .iter()
        .find(|entry| entry.spelling == spelling)
}

/// Raw generators data: `(col_x, col_z, row_x, row_z)`.
pub type GensData = (
    Vec<Vec<usize>>,
    Vec<Vec<usize>>,
    Vec<Vec<usize>>,
    Vec<Vec<usize>>,
);

/// Special dict that delegates all gate lookups to Rust's `run_gate()`.
///
/// This provides backwards compatibility for code that accesses sim.bindings[`gate_name`].
/// Instead of storing lambdas for every gate, we create them on-demand.
#[pyclass(mapping)]
pub struct GateBindingsDict {
    sim: Py<PyAny>,
    cache: HashMap<String, Py<PyAny>>,
    supports: fn(&SymbolEntry) -> bool,
}

static GATE_LAMBDA_FACTORY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

impl GateBindingsDict {
    /// Create a new `GateBindingsDict` from Rust code.
    pub(crate) fn new(sim: Py<PyAny>, supports: fn(&SymbolEntry) -> bool) -> Self {
        Self {
            sim,
            cache: HashMap::new(),
            supports,
        }
    }
}

#[pymethods]
impl GateBindingsDict {
    fn __getitem__(&mut self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        // Check cache first
        if let Some(cached) = self.cache.get(key) {
            return Ok(cached.clone_ref(py));
        }

        let entry = resolve_symbol(key)
            .filter(|entry| (self.supports)(entry))
            .ok_or_else(|| PyKeyError::new_err(key.to_string()))?;
        let gate_name = key.to_string();

        let factory = GATE_LAMBDA_FACTORY.get_or_try_init(py, || {
            let code = c_str!(
                r#"
def make_gate_lambda(sim, gate_name, is_measurement):
    def gate_lambda(simulator, location, **params):
        if isinstance(location, (tuple, list)):
            loc_tuple = tuple(location)
        else:
            loc_tuple = (location,)

        loc_set = {loc_tuple}
        result_dict = sim.run_gate(gate_name, loc_set, **params)

        # One location yields at most one entry. Take its value rather than looking
        # the key up: keys are tuples of native ints, while the caller's location
        # object may hash differently from its index.
        if result_dict:
            return next(iter(result_dict.values()))
        # run_gate returns {} both for a measured 0 and for execution disabled via
        # simulate_gate=False; only the former is an outcome.
        if is_measurement and params.get("simulate_gate", True):
            return 0
        return None

    return gate_lambda
"#
            );
            let module = PyModule::from_code(
                py,
                code,
                c_str!("_pecos_gate_bindings"),
                c_str!("_pecos_gate_bindings"),
            )?;
            Ok::<_, PyErr>(module.getattr("make_gate_lambda")?.unbind())
        })?;
        let gate_lambda = factory
            .bind(py)
            .call1((self.sim.clone_ref(py), &gate_name, entry.is_measurement()))?
            .unbind();

        // Cache the lambda
        self.cache
            .insert(key.to_string(), gate_lambda.clone_ref(py));

        Ok(gate_lambda)
    }

    fn __setitem__(&mut self, _py: Python<'_>, key: &str, value: Py<PyAny>) {
        // Store the value in the cache (allows overriding gate lambdas)
        self.cache.insert(key.to_string(), value);
    }

    fn __contains__(&self, key: &str) -> bool {
        self.cache.contains_key(key)
            || resolve_symbol(key).is_some_and(|entry| (self.supports)(entry))
    }

    #[pyo3(signature = (key, default=None))]
    fn get(
        &mut self,
        py: Python<'_>,
        key: &str,
        default: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        if self.__contains__(key) {
            self.__getitem__(py, key)
        } else {
            Ok(default.unwrap_or_else(|| py.None()))
        }
    }

    /// Return the number of cached generated callables and overrides.
    fn __len__(&self) -> usize {
        self.cache.len()
    }

    /// Return cached generated-callable and override keys, not every supported symbol.
    fn keys(&self) -> Vec<String> {
        self.cache.keys().cloned().collect()
    }
}

#[pyfunction(name = "_gate_bindings_symbols")]
fn gate_bindings_symbols() -> Vec<(String, bool, String, u8)> {
    SYMBOL_ENTRIES
        .iter()
        .map(|entry| {
            (
                entry.spelling.to_string(),
                entry.is_measurement(),
                entry.parameter_mode.name().to_string(),
                entry.qubit_count(),
            )
        })
        .collect()
}

/// Wrapper for accessing stabilizer/destabilizer tableaus from simulators.
#[pyclass]
pub struct TableauWrapper {
    sim: Py<PyAny>,
    is_stab: bool,
}

impl TableauWrapper {
    /// Create a new `TableauWrapper` from Rust code.
    pub fn new(sim: Py<PyAny>, is_stab: bool) -> Self {
        Self { sim, is_stab }
    }
}

#[pymethods]
impl TableauWrapper {
    #[new]
    #[pyo3(signature = (sim, *, is_stab))]
    fn py_new(sim: Py<PyAny>, is_stab: bool) -> Self {
        Self::new(sim, is_stab)
    }

    #[pyo3(signature = (*, verbose = false))]
    fn print_tableau(&self, py: Python<'_>, verbose: bool) -> PyResult<Vec<String>> {
        // Get the tableau from the simulator
        let tableau: String = if self.is_stab {
            self.sim.call_method0(py, "stab_tableau")?.extract(py)?
        } else {
            self.sim.call_method0(py, "destab_tableau")?.extract(py)?
        };

        // Split into lines and adjust each
        let lines: Vec<String> = tableau
            .lines()
            .map(|line| adjust_tableau_string(line, self.is_stab, false))
            .collect();

        // Print if verbose
        if verbose {
            for line in &lines {
                println!("{line}");
            }
        }

        Ok(lines)
    }

    /// Helper to get raw gens data from the simulator.
    fn get_gens_data(&self, py: Python<'_>) -> PyResult<GensData> {
        self.sim
            .call_method1(py, "_gens_data", (self.is_stab,))?
            .extract(py)
    }

    #[getter]
    fn col_x(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        Ok(self.get_gens_data(py)?.0)
    }

    #[getter]
    fn col_z(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        Ok(self.get_gens_data(py)?.1)
    }

    #[getter]
    fn row_x(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        Ok(self.get_gens_data(py)?.2)
    }

    #[getter]
    fn row_z(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        Ok(self.get_gens_data(py)?.3)
    }
}

/// Register the simulator utils module
pub fn register_simulator_utils(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GateBindingsDict>()?;
    m.add_class::<TableauWrapper>()?;
    m.add_function(wrap_pyfunction!(gate_bindings_symbols, m)?)?;
    Ok(())
}

// --- Shared batch dispatch for simulator bindings ---

use pecos_core::{Angle64, QubitId};
use pecos_simulators::{CliffordGateable, MeasurementResult};
use pyo3::types::{PySet, PyTuple};

/// Extracted operands retained through both dispatch paths.
///
/// After validation, dispatch and result keys use only these native values,
/// never the caller's set or location objects.
pub(crate) struct ValidatedLocations {
    qubits: Vec<usize>,
    /// Parallel to `qubits`: whether the caller wrote that location as a 1-tuple.
    tuple_qubits: Vec<bool>,
    pairs: Option<Vec<(QubitId, QubitId)>>,
}

/// One validated operand of a per-location dispatch.
#[derive(Clone, Copy, Debug)]
pub(crate) enum GateTarget {
    Single(usize),
    Pair((QubitId, QubitId)),
}

impl ValidatedLocations {
    pub(crate) fn is_empty(&self) -> bool {
        self.qubits.is_empty() && self.pairs.as_ref().is_none_or(Vec::is_empty)
    }

    /// Apply `apply` to every target in order, then build the result dict.
    ///
    /// Inserting a result never runs caller code, so after the first
    /// mutation only `apply` itself can fail.
    pub(crate) fn apply_all(
        &self,
        py: Python<'_>,
        mut apply: impl FnMut(GateTarget) -> PyResult<Option<u8>>,
    ) -> PyResult<Py<PyDict>> {
        let values = if let Some(pairs) = &self.pairs {
            pairs
                .iter()
                .map(|&pair| apply(GateTarget::Pair(pair)))
                .collect::<PyResult<Vec<_>>>()?
        } else {
            self.qubits
                .iter()
                .map(|&qubit| apply(GateTarget::Single(qubit)))
                .collect::<PyResult<Vec<_>>>()?
        };
        self.results(py, &values)
    }

    /// Key each value by a native copy of its location in the caller's shape:
    /// an int, a 1-tuple, or a pair of ints. These keys hash and compare equal
    /// to the caller's locations without calling their `__hash__` or `__eq__`.
    fn results(&self, py: Python<'_>, values: &[Option<u8>]) -> PyResult<Py<PyDict>> {
        let output = PyDict::new(py);
        if let Some(pairs) = &self.pairs {
            debug_assert_eq!(pairs.len(), values.len(), "one result per validated pair");
            for (&(a, b), value) in pairs.iter().zip(values) {
                if let Some(value) = value {
                    output.set_item((a.0, b.0), value)?;
                }
            }
        } else {
            debug_assert_eq!(
                self.qubits.len(),
                self.tuple_qubits.len(),
                "one key shape per validated qubit"
            );
            debug_assert_eq!(
                self.qubits.len(),
                values.len(),
                "one result per validated qubit"
            );
            for ((&qubit, &tuple), value) in self.qubits.iter().zip(&self.tuple_qubits).zip(values)
            {
                match (value, tuple) {
                    (Some(value), true) => output.set_item((qubit,), value)?,
                    (Some(value), false) => output.set_item(qubit, value)?,
                    (None, _) => {}
                }
            }
        }
        Ok(output.unbind())
    }
}

/// Native values for one gate, shared by all its targets. An absent outer
/// option means dispatch must never request that parameter.
#[derive(Default)]
pub(crate) struct PreparedParams {
    angle: Option<Angle64>,
    angles: Option<Vec<Angle64>>,
    radians: Option<f64>,
    forced_outcome: Option<ForcedOutcome>,
}

/// A prepared Z outcome. None requests randomness, including the -1 sentinel.
struct ForcedOutcome(Option<bool>);

fn missing_parameter(gate: &str, parameter: &str) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(format!(
        "Internal invariant: prepare and dispatch disagree on {gate} parameter {parameter}"
    ))
}

impl PreparedParams {
    pub(crate) fn angle(&self, gate: &str) -> PyResult<Angle64> {
        self.angle.ok_or_else(|| missing_parameter(gate, "angle"))
    }

    pub(crate) fn angles(&self, gate: &str, count: usize) -> PyResult<&[Angle64]> {
        self.angles
            .as_deref()
            .filter(|angles| angles.len() == count)
            .ok_or_else(|| missing_parameter(gate, "angles"))
    }

    pub(crate) fn radians(&self, gate: &str) -> PyResult<f64> {
        self.radians
            .ok_or_else(|| missing_parameter(gate, "radians"))
    }

    pub(crate) fn forced_outcome(&self, gate: &str) -> PyResult<Option<bool>> {
        self.forced_outcome
            .as_ref()
            .map(|outcome| outcome.0)
            .ok_or_else(|| missing_parameter(gate, "forced_outcome"))
    }
}

impl Symbol {
    fn rotation_kind(self) -> GateType {
        match self {
            Self::Rx => GateType::RX,
            Self::Ry => GateType::RY,
            Self::Rz => GateType::RZ,
            Self::Rxy1q => GateType::RXY1Q,
            Self::U => GateType::U,
            Self::Rxx => GateType::RXX,
            Self::Ryy => GateType::RYY,
            Self::Rzz => GateType::RZZ,
            Self::Rxyxy2q => GateType::RXYXY2Q,
            Self::RxxRyyRzz => GateType::RXXRYYRZZ,
            _ => unreachable!("every angle parameter mode must identify a rotation"),
        }
    }
}

#[test]
fn rotation_parameter_modes_match_angle_arity() {
    for entry in SYMBOL_ENTRIES {
        let expected = match entry.parameter_mode {
            ParameterMode::Angle => 1,
            ParameterMode::Angles2 => 2,
            ParameterMode::Angles3 => 3,
            _ => continue,
        };
        assert_eq!(
            entry.symbol.rotation_kind().angle_arity(),
            expected,
            "{}",
            entry.spelling
        );
    }
}

/// Everything dispatch needs, independent of subsequent changes to Python inputs.
pub(crate) struct PreparedGate {
    pub(crate) symbol: &'static str,
    pub(crate) locations: ValidatedLocations,
    pub(crate) params: PreparedParams,
    pub(crate) skip: bool,
    /// The params dict was absent or empty. Only the bindings with a Clifford batch fast path
    /// read this; the others always dispatch per location.
    pub(crate) batch: bool,
}

/// The dispatch capabilities of one binding, shared by direct and high-level calls.
pub(crate) struct GatePreparation {
    pub(crate) supports: fn(&SymbolEntry) -> bool,
    pub(crate) reads_forced_outcome: bool,
    pub(crate) clifford_only: bool,
}

impl GatePreparation {
    fn prepare_params(
        &self,
        entry: &SymbolEntry,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PreparedParams> {
        let mut prepared = PreparedParams::default();
        match entry.parameter_mode {
            ParameterMode::None => {}
            ParameterMode::Angle | ParameterMode::Angles2 | ParameterMode::Angles3 => {
                let kind = entry.symbol.rotation_kind();
                let angles = if entry.parameter_mode == ParameterMode::Angle {
                    std::slice::from_ref(prepared.angle.insert(extract_angle(params, kind)?))
                } else {
                    prepared
                        .angles
                        .insert(extract_angles(params, kind)?)
                        .as_slice()
                };
                if self.clifford_only {
                    pecos_simulators::clifford_rotation::check_clifford_rotation(kind, angles)
                        .map_err(pyo3::exceptions::PyValueError::new_err)?;
                }
            }
            ParameterMode::Radians => prepared.radians = Some(extract_radians(params)?),
            ParameterMode::ForcedOutcome | ParameterMode::OptionalForcedOutcome => {
                if self.reads_forced_outcome {
                    let required = entry.parameter_mode == ParameterMode::ForcedOutcome;
                    let outcome = extract_forced_outcome(params, entry.spelling, required)?;
                    prepared.forced_outcome = Some(ForcedOutcome(outcome));
                }
            }
        }
        Ok(prepared)
    }

    /// Leave unsupported symbols and wrong arities to the direct dispatch arm,
    /// which has its own error text.
    pub(crate) fn direct_params(
        &self,
        symbol: &str,
        arity: u8,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PreparedParams> {
        match resolve_symbol(symbol)
            .filter(|entry| (self.supports)(entry) && entry.qubit_count() == arity)
        {
            Some(entry) => self.prepare_params(entry, params),
            None => Ok(PreparedParams::default()),
        }
    }

    pub(crate) fn prepare_gate(
        &self,
        symbol: &str,
        locations: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyDict>>,
        capacity: Option<usize>,
    ) -> PyResult<PreparedGate> {
        let locations_set: Bound<PySet> = locations.clone().cast_into()?;
        let (entry, locations) =
            validate_gate_locations(symbol, &locations_set, self.supports, capacity)?;
        let simulate_gate_false = params
            .and_then(|p| p.get_item("simulate_gate").ok().flatten())
            .is_some_and(|sg| matches!(sg.extract::<bool>(), Ok(false)));
        let skip = simulate_gate_false || locations.is_empty();
        let batch = params.is_none_or(pyo3::types::PyDictMethods::is_empty);
        let params = if skip {
            PreparedParams::default()
        } else {
            self.prepare_params(entry, params)?
        };
        Ok(PreparedGate {
            symbol: entry.spelling,
            locations,
            params,
            skip,
            batch,
        })
    }

    /// Finish each item before advancing the iterator to preserve first-error order.
    pub(crate) fn prepare_circuit(
        &self,
        circuit: &Bound<'_, PyAny>,
        removed_locations: Option<&Bound<'_, PySet>>,
        capacity: Option<usize>,
    ) -> PyResult<Vec<PreparedGate>> {
        let mut gates = Vec::new();
        for item in circuit.call_method0("items")?.try_iter()? {
            let tuple = item?.cast_into::<PyTuple>()?;
            let symbol: String = tuple.get_item(0)?.extract()?;
            let locations = tuple.get_item(1)?.cast_into::<PySet>()?;
            let params = tuple.get_item(2)?.cast_into::<PyDict>()?;
            let final_locations = if let Some(removed) = removed_locations {
                locations.call_method1("__sub__", (removed,))?
            } else {
                locations.into_any()
            };
            gates.push(self.prepare_gate(&symbol, &final_locations, Some(&params), capacity)?);
        }
        Ok(gates)
    }
}

/// Gate results are exact dicts keyed by native integers or tuples of integers.
pub(crate) fn apply_circuit(
    py: Python<'_>,
    gates: &[PreparedGate],
    mut apply: impl FnMut(&PreparedGate) -> PyResult<Py<PyDict>>,
) -> PyResult<Py<PyDict>> {
    let results = PyDict::new(py);
    for gate in gates {
        results.update(apply(gate)?.bind(py).as_mapping())?;
    }
    Ok(results.unbind())
}

/// Validate the symbol and its entire location set before any dispatch.
/// Both batch and per-location paths, including circuit/fault replay, enter here.
fn validate_gate_locations(
    symbol: &str,
    locations: &Bound<'_, PySet>,
    supports: fn(&SymbolEntry) -> bool,
    capacity: Option<usize>,
) -> PyResult<(&'static SymbolEntry, ValidatedLocations)> {
    // Snapshot the members before converting any of them: a conversion can run
    // caller code (`__index__`) that mutates the set. For an exact `set`, taking
    // the snapshot runs no caller code; a subclass's `__iter__` may run, and any
    // error it raises propagates (PyO3's own set iterator would panic instead).
    let locations = locations
        .try_iter()?
        .collect::<PyResult<Vec<Bound<'_, PyAny>>>>()?;
    if let Some(entry) = resolve_symbol(symbol).filter(|entry| supports(entry)) {
        if entry.qubit_count() == 2 {
            return Ok((
                entry,
                ValidatedLocations {
                    qubits: Vec::new(),
                    tuple_qubits: Vec::new(),
                    pairs: Some(collect_validated_pairs(symbol, &locations, capacity)?),
                },
            ));
        }
        let (qubits, tuple_qubits): (Vec<_>, Vec<_>) = locations
            .iter()
            .map(|location| extract_validated_single(symbol, location, capacity))
            .collect::<PyResult<Vec<_>>>()?
            .into_iter()
            .unzip();
        validate_distinct_qubits(symbol, qubits.iter().copied())?;
        return Ok((
            entry,
            ValidatedLocations {
                qubits,
                tuple_qubits,
                pairs: None,
            },
        ));
    }

    let arity = locations.first().map_or(1, |location| {
        location
            .cast::<PyTuple>()
            .map_or(1, pyo3::types::PyTupleMethods::len)
    });
    let gate_kind = if arity == 2 { "two" } else { "single" };
    Err(pyo3::exceptions::PyValueError::new_err(format!(
        "Unsupported {gate_kind}-qubit gate: {symbol}"
    )))
}

/// Parse the shared Z measurement/preparation contract: -1 is random, 0/1 force a branch.
/// Required spellings still need the parameter, even when its value is the random sentinel.
fn extract_forced_outcome(
    params: Option<&Bound<'_, PyDict>>,
    gate_name: &str,
    required: bool,
) -> PyResult<Option<bool>> {
    let value = params
        .map(|params| params.get_item("forced_outcome"))
        .transpose()?
        .flatten();
    let Some(value) = value else {
        return if required {
            Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{gate_name} requires a 'forced_outcome' parameter"
            )))
        } else {
            Ok(None)
        };
    };
    let invalid_value = || {
        pyo3::exceptions::PyValueError::new_err(format!(
            "{gate_name} requires 'forced_outcome' to be -1 (random), 0, or 1"
        ))
    };
    match value.extract::<i32>().map_err(|_| invalid_value())? {
        -1 => Ok(None),
        0 => Ok(Some(false)),
        1 => Ok(Some(true)),
        _ => Err(invalid_value()),
    }
}

/// Extract one angle from the `"angle"` parameter.
fn extract_angle(params: Option<&Bound<'_, PyDict>>, kind: GateType) -> PyResult<Angle64> {
    let params = params.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!("{kind} requires params with 'angle'"))
    })?;
    let value = params.get_item("angle")?.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!("{kind} requires an 'angle' parameter"))
    })?;
    let angle = value.extract::<AngleParam>().or_else(|error| {
        let supplied = value.repr()?.to_string();
        Err::<AngleParam, _>(pyo3::exceptions::PyValueError::new_err(format!(
            "Expected a valid angle parameter for {kind}, got {supplied}: {error}; supply a finite angle"
        )))
    })?;
    Ok(angle.0)
}

/// Extract the required number of angles from the `"angles"` parameter.
fn extract_angles(params: Option<&Bound<'_, PyDict>>, kind: GateType) -> PyResult<Vec<Angle64>> {
    let count = kind.angle_arity();
    let params = params.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!("{kind} requires params with 'angles'"))
    })?;
    let value = params.get_item("angles")?.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!("{kind} requires an 'angles' parameter"))
    })?;
    let angles = value.extract::<Vec<AngleParam>>().or_else(|error| {
        let supplied = value.repr()?.to_string();
        Err::<Vec<AngleParam>, _>(pyo3::exceptions::PyValueError::new_err(format!(
            "Expected valid angle parameters for {kind}, got {supplied}: {error}; supply a list of finite angles"
        )))
    })?;
    if angles.len() != count {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Gate {kind} expected {count} angle parameters, got {}",
            angles.len()
        )));
    }
    Ok(angles.into_iter().map(|angle| angle.0).collect())
}

/// Extract controlled-rotation radians from the `"angle"` parameter.
fn extract_radians(params: Option<&Bound<'_, PyDict>>) -> PyResult<f64> {
    let missing = || {
        pyo3::exceptions::PyValueError::new_err(
            "Angle parameter missing for controlled rotation gate",
        )
    };
    let value = params
        .ok_or_else(missing)?
        .get_item("angle")?
        .ok_or_else(missing)?;
    let radians = value.extract::<f64>().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(
            "Expected a float radians parameter for controlled rotation gate",
        )
    })?;
    Angle64::try_from_radians(radians)
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
    Ok(radians)
}

/// Build a measurement output dict, omitting zero outcomes.
fn build_meas_output(
    py: Python<'_>,
    locations: &ValidatedLocations,
    results: &[MeasurementResult],
) -> PyResult<Py<PyDict>> {
    let values: Vec<_> = results
        .iter()
        .map(|result| result.outcome.then_some(1u8))
        .collect();
    locations.results(py, &values)
}

/// Try to dispatch a gate in batch mode for any `CliffordGateable` simulator.
///
/// Returns `Some(output_dict)` if the gate was handled, `None` to fall back to
/// per-location dispatch (for parameterized gates, unknown symbols, etc.).
pub(crate) fn try_clifford_batch_dispatch<S: CliffordGateable>(
    sim: &mut S,
    symbol: &str,
    locations: &ValidatedLocations,
    py: Python<'_>,
) -> PyResult<Option<Py<PyDict>>> {
    let qubits = locations.qubits.as_slice();
    let pairs = locations.pairs.as_deref();
    match symbol {
        // Identity
        "I" => return Ok(Some(PyDict::new(py).into())),

        // Single-qubit Clifford gates (no return value)
        "X" | "Y" | "Z" | "H" | "H1" | "H+z+x" | "H2" | "H-z-x" | "H3" | "H+y-z" | "H4"
        | "H-y-z" | "H5" | "H-x+y" | "H6" | "H-x-y" | "F" | "F1" | "Fdg" | "F1d" | "F1dg"
        | "F2" | "F2dg" | "F2d" | "F3" | "F3dg" | "F3d" | "F4" | "F4dg" | "F4d" | "Q" | "SX"
        | "SqrtX" | "Qd" | "SXdg" | "SqrtXd" | "SqrtXdg" | "R" | "SY" | "SqrtY" | "Rd" | "SYdg"
        | "SqrtYd" | "SqrtYdg" | "S" | "SZ" | "SqrtZ" | "Sd" | "SZdg" | "SqrtZd" | "SqrtZdg" => {
            let qubits: Vec<QubitId> = qubits.iter().copied().map(QubitId).collect();
            match symbol {
                "X" => {
                    sim.x(&qubits);
                }
                "Y" => {
                    sim.y(&qubits);
                }
                "Z" => {
                    sim.z(&qubits);
                }
                "H" | "H1" | "H+z+x" => {
                    sim.h(&qubits);
                }
                "H2" | "H-z-x" => {
                    sim.h2(&qubits);
                }
                "H3" | "H+y-z" => {
                    sim.h3(&qubits);
                }
                "H4" | "H-y-z" => {
                    sim.h4(&qubits);
                }
                "H5" | "H-x+y" => {
                    sim.h5(&qubits);
                }
                "H6" | "H-x-y" => {
                    sim.h6(&qubits);
                }
                "F" | "F1" => {
                    sim.f(&qubits);
                }
                "Fdg" | "F1d" | "F1dg" => {
                    sim.fdg(&qubits);
                }
                "F2" => {
                    sim.f2(&qubits);
                }
                "F2dg" | "F2d" => {
                    sim.f2dg(&qubits);
                }
                "F3" => {
                    sim.f3(&qubits);
                }
                "F3dg" | "F3d" => {
                    sim.f3dg(&qubits);
                }
                "F4" => {
                    sim.f4(&qubits);
                }
                "F4dg" | "F4d" => {
                    sim.f4dg(&qubits);
                }
                "Q" | "SX" | "SqrtX" => {
                    sim.sx(&qubits);
                }
                "Qd" | "SXdg" | "SqrtXd" | "SqrtXdg" => {
                    sim.sxdg(&qubits);
                }
                "R" | "SY" | "SqrtY" => {
                    sim.sy(&qubits);
                }
                "Rd" | "SYdg" | "SqrtYd" | "SqrtYdg" => {
                    sim.sydg(&qubits);
                }
                "S" | "SZ" | "SqrtZ" => {
                    sim.sz(&qubits);
                }
                "Sd" | "SZdg" | "SqrtZd" | "SqrtZdg" => {
                    sim.szdg(&qubits);
                }
                _ => unreachable!(),
            }
            return Ok(Some(PyDict::new(py).into()));
        }

        // Preparations (no return value)
        "PZ" | "Init" | "Init +Z" | "init |0>" | "leak" | "leak |0>" | "unleak |0>" => {
            sim.pz(&qubits.iter().copied().map(QubitId).collect::<Vec<_>>());
            return Ok(Some(PyDict::new(py).into()));
        }
        "PNZ" | "Init -Z" | "init |1>" | "leak |1>" | "unleak |1>" => {
            sim.pnz(&qubits.iter().copied().map(QubitId).collect::<Vec<_>>());
            return Ok(Some(PyDict::new(py).into()));
        }
        "PX" | "Init +X" | "init |+>" => {
            sim.px(&qubits.iter().copied().map(QubitId).collect::<Vec<_>>());
            return Ok(Some(PyDict::new(py).into()));
        }
        "PNX" | "Init -X" | "init |->" => {
            sim.pnx(&qubits.iter().copied().map(QubitId).collect::<Vec<_>>());
            return Ok(Some(PyDict::new(py).into()));
        }
        "PY" | "Init +Y" | "init |+i>" => {
            sim.py(&qubits.iter().copied().map(QubitId).collect::<Vec<_>>());
            return Ok(Some(PyDict::new(py).into()));
        }
        "PNY" | "Init -Y" | "init |-i>" => {
            sim.pny(&qubits.iter().copied().map(QubitId).collect::<Vec<_>>());
            return Ok(Some(PyDict::new(py).into()));
        }

        // Measurements (return outcomes)
        "MZ" | "Measure" | "measure Z" | "Measure +Z" => {
            let qubit_ids: Vec<QubitId> = qubits.iter().map(|&q| QubitId(q)).collect();
            let results = sim.mz(&qubit_ids);
            return Ok(Some(build_meas_output(py, locations, &results)?));
        }
        "MX" | "Measure +X" => {
            let qubit_ids: Vec<QubitId> = qubits.iter().map(|&q| QubitId(q)).collect();
            let results = sim.mx(&qubit_ids);
            return Ok(Some(build_meas_output(py, locations, &results)?));
        }
        "MY" | "Measure +Y" => {
            let qubit_ids: Vec<QubitId> = qubits.iter().map(|&q| QubitId(q)).collect();
            let results = sim.my(&qubit_ids);
            return Ok(Some(build_meas_output(py, locations, &results)?));
        }

        // Two-qubit Clifford gates (no return value)
        "CX" | "CNOT" | "CY" | "CZ" | "SZZ" | "SZZdg" | "SXX" | "SXXdg" | "SYY" | "SYYdg"
        | "SqrtZZ" | "SqrtZZd" | "SqrtXX" | "SqrtXXd" | "SqrtYY" | "SqrtYYd" | "SWAP" | "G"
        | "G2" | "Gdg" | "ISWAP" | "ISWAPdg" => {
            let pairs = pairs
                .expect("internal dispatch invariant: two-qubit symbol has no validated pairs");
            match symbol {
                "CX" | "CNOT" => {
                    sim.cx(pairs);
                }
                "CY" => {
                    sim.cy(pairs);
                }
                "CZ" => {
                    sim.cz(pairs);
                }
                "SZZ" | "SqrtZZ" => {
                    sim.szz(pairs);
                }
                "SZZdg" | "SqrtZZd" => {
                    sim.szzdg(pairs);
                }
                "SXX" | "SqrtXX" => {
                    sim.sxx(pairs);
                }
                "SXXdg" | "SqrtXXd" => {
                    sim.sxxdg(pairs);
                }
                "SYY" | "SqrtYY" => {
                    sim.syy(pairs);
                }
                "SYYdg" | "SqrtYYd" => {
                    sim.syydg(pairs);
                }
                "SWAP" => {
                    sim.swap(pairs);
                }
                "G" | "G2" => {
                    sim.g(pairs);
                }
                "Gdg" => {
                    sim.gdg(pairs);
                }
                "ISWAP" => {
                    sim.iswap(pairs);
                }
                "ISWAPdg" => {
                    sim.iswapdg(pairs);
                }
                _ => unreachable!(),
            }
            return Ok(Some(PyDict::new(py).into()));
        }

        _ => {}
    }

    Ok(None)
}
