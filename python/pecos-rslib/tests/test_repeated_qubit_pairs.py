# Copyright 2026 The PECOS Developers
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.

"""Caller errors must be ValueError, never a Rust PanicException."""

import math
import re

import pytest
from pecos_rslib import CoinToss, PauliProp, SparseStab, Stabilizer, StabVec, StateVec, _gate_bindings_symbols


@pytest.mark.parametrize("simulator_class", [SparseStab, Stabilizer, StateVec, StabVec, PauliProp])
@pytest.mark.parametrize(
    "gate",
    [
        "CX",
        "CNOT",
        "CY",
        "CZ",
        "SXX",
        "SXXdg",
        "SYY",
        "SYYdg",
        "SZZ",
        "SZZdg",
        "SWAP",
        "G",
        "RXX",
        "RYY",
        "RZZ",
        "RXYXY2Q",
    ],
)
def test_repeated_pair_is_value_error(simulator_class, gate):
    simulator = simulator_class() if simulator_class is PauliProp else simulator_class(2)
    with pytest.raises(ValueError, match=rf"{gate} requires distinct qubits; repeated qubit 1"):
        simulator.run_2q_gate(gate, (1, 1), None)


@pytest.mark.parametrize("gate", ["cx", "cy", "cz", "swap"])
def test_pauli_prop_direct_gate_rejects_entire_batch(gate):
    simulator = PauliProp()
    simulator.add_paulis({"X": {0}})
    before = simulator.to_dense_string(3)
    with pytest.raises(ValueError, match=rf"{gate.upper()} requires distinct qubits; repeated qubit 2"):
        getattr(simulator, gate)([(0, 1), (2, 2)])
    assert simulator.to_dense_string(3) == before


FIXED_REGISTER_CLASSES = [SparseStab, Stabilizer, StateVec, StabVec]
BATCH_CLASSES = [*FIXED_REGISTER_CLASSES, PauliProp]


def _prepared_simulator(simulator_class):
    if simulator_class is PauliProp:
        simulator = PauliProp()
        simulator.add_paulis({"X": {0}})
    else:
        simulator = simulator_class(3)
        simulator.run_gate("H", {0})
    return simulator


def _snapshot(simulator):
    if isinstance(simulator, PauliProp):
        return simulator.to_dense_string(3)
    if isinstance(simulator, StabVec):
        return simulator.state_vector()
    if isinstance(simulator, StateVec):
        return simulator.__reduce__()[1]  # Register size and exact amplitude bytes.
    return simulator.stab_tableau(), simulator.destab_tableau()


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize("gate", ["CX", "CNOT", "SWAP"])
def test_run_gate_repeated_pair_is_value_error(simulator_class, gate):
    simulator = _prepared_simulator(simulator_class)
    with pytest.raises(ValueError, match=rf"{gate} requires distinct qubits; repeated qubit 1"):
        simulator.run_gate(gate, {(1, 1)})


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize(
    "params",
    [{}, {"simulate_gate": True}, {"simulate_gate": False}],
    ids=["batch_fast", "per_location", "skipped"],
)
def test_run_gate_repeated_batch_is_atomic(simulator_class, params):
    simulator = _prepared_simulator(simulator_class)
    before = _snapshot(simulator)
    with pytest.raises(ValueError, match="CX requires distinct qubits; repeated qubit 2"):
        simulator.run_gate("CX", {(0, 1), (2, 2)}, **params)
    assert _snapshot(simulator) == before


@pytest.mark.parametrize("simulator_class", FIXED_REGISTER_CLASSES)
@pytest.mark.parametrize(
    "params",
    [{}, {"simulate_gate": True}, {"simulate_gate": False}],
    ids=["batch_fast", "per_location", "skipped"],
)
@pytest.mark.parametrize("invalid_pair", [(2, 3), (3, 2)])
def test_run_gate_out_of_range_batch_is_atomic(simulator_class, params, invalid_pair):
    simulator = _prepared_simulator(simulator_class)
    before = _snapshot(simulator)
    with pytest.raises(ValueError, match="CX: qubit 3 is outside the 3-qubit register"):
        simulator.run_gate("CX", {(0, 1), invalid_pair}, **params)
    assert _snapshot(simulator) == before


@pytest.mark.parametrize("simulator_class", FIXED_REGISTER_CLASSES)
@pytest.mark.parametrize(("gate", "params"), [("CX", None), ("RZZ", {"angle": 0.25})])
@pytest.mark.parametrize("pair", [(0, 9), (9, 0)])
def test_direct_pair_bounds_are_value_error(simulator_class, gate, params, pair):
    simulator = _prepared_simulator(simulator_class)
    before = _snapshot(simulator)
    with pytest.raises(ValueError, match=rf"{gate}: qubit 9 is outside the 3-qubit register"):
        simulator.run_2q_gate(gate, pair, params)
    assert _snapshot(simulator) == before


@pytest.mark.parametrize("simulator_class", FIXED_REGISTER_CLASSES)
@pytest.mark.parametrize("gate", ["X", "H", "MZ"])
def test_direct_single_qubit_bounds_are_value_error(simulator_class, gate):
    simulator = _prepared_simulator(simulator_class)
    before = _snapshot(simulator)
    with pytest.raises(ValueError, match=rf"{gate}: qubit 9 is outside the 3-qubit register"):
        simulator.run_1q_gate(gate, 9, None)
    assert _snapshot(simulator) == before


def test_growable_pauli_prop_accepts_any_single_qubit_index():
    assert PauliProp().run_1q_gate("X", 99, None) is None


class _GateBatchCircuit:
    def __init__(self, gate, locations, params=None):
        self.gate = gate
        self.locations = locations
        self.params = params or {}

    def items(self):
        return [(self.gate, self.locations, self.params)]


@pytest.mark.parametrize(
    ("simulator_class", "entry"),
    [
        (SparseStab, "run_circuit"),
        (SparseStab, "add_faults"),
        (Stabilizer, "run_circuit"),
        (Stabilizer, "add_faults"),
        (StateVec, "run_circuit"),
        (StabVec, "run_circuit"),
        (StabVec, "add_faults"),
    ],
)
@pytest.mark.parametrize(
    ("invalid_pair", "message"),
    [
        ((2, 2), "CX requires distinct qubits; repeated qubit 2"),
        ((2, 3), "CX: qubit 3 is outside the 3-qubit register"),
    ],
)
def test_circuit_gate_batch_is_atomic(simulator_class, entry, invalid_pair, message):
    simulator = _prepared_simulator(simulator_class)
    before = _snapshot(simulator)
    circuit = _GateBatchCircuit("CX", {(0, 1), invalid_pair})
    with pytest.raises(ValueError, match=message):
        getattr(simulator, entry)(circuit)
    assert _snapshot(simulator) == before


def test_pauli_prop_can_grow_beyond_current_support():
    simulator = _prepared_simulator(PauliProp)
    simulator.run_gate("CX", {(0, 9)})
    assert simulator.contains_x(9)
    simulator.run_2q_gate("CX", (9, 12), None)
    assert simulator.contains_x(12)


@pytest.mark.parametrize("gate", ["CX", "SWAP", "RZZ"])
@pytest.mark.parametrize(
    ("pair", "message"),
    [
        ((1, 1), "requires distinct qubits; repeated qubit 1"),
        ((0, 3), "qubit 3 is outside the 3-qubit register"),
        ((3, 0), "qubit 3 is outside the 3-qubit register"),
    ],
)
def test_coin_toss_pair_is_value_error(gate, pair, message):
    simulator = CoinToss(3)
    with pytest.raises(ValueError, match=rf"{gate}.*{message}"):
        simulator.run_gate_2(gate, *pair, None)


def test_coin_toss_valid_pair_remains_noop():
    simulator = CoinToss(3)
    assert simulator.run_gate_2("CX", 0, 1, None) == {}


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
def test_run_gate_rotation_repeated_batch_is_atomic(simulator_class):
    simulator = _prepared_simulator(simulator_class)
    before = _snapshot(simulator)
    with pytest.raises(ValueError, match="RZZ requires distinct qubits; repeated qubit 2"):
        simulator.run_gate("RZZ", {(0, 1), (2, 2)}, angle=math.pi / 2)
    assert _snapshot(simulator) == before


class _ChangingIndex:
    """Catch a second extraction of a caller-controlled operand."""

    def __init__(self, first):
        self.first = first
        self.calls = 0

    def __index__(self):
        self.calls += 1
        return self.first if self.calls == 1 else 2


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize("path", ["batch", "per_location", "direct"])
def test_pair_operands_are_extracted_once(simulator_class, path):
    simulator = _prepared_simulator(simulator_class)
    expected = _prepared_simulator(simulator_class)
    expected.run_gate("CX", {(0, 1)})
    a, b = _ChangingIndex(0), _ChangingIndex(1)
    if path == "direct":
        simulator.run_2q_gate("CX", (a, b), None)
    else:
        params = {} if path == "batch" else {"simulate_gate": True}
        simulator.run_gate("CX", {(a, b)}, **params)
    assert (a.calls, b.calls) == (1, 1)
    assert _snapshot(simulator) == _snapshot(expected)


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize("location", [0, "bad", (0,), (0, 1, 2), (-1, 0), (0, -1), (0, 1.5)])
@pytest.mark.parametrize("path", ["batch", "per_location", "skipped", "direct"])
def test_malformed_pair_has_gate_and_location(simulator_class, location, path):
    simulator = _prepared_simulator(simulator_class)
    before = _snapshot(simulator)
    params = {} if path == "batch" else {"simulate_gate": path != "skipped"}
    operation = (
        (lambda: simulator.run_2q_gate("CX", location, None))
        if path == "direct"
        else (lambda: simulator.run_gate("CX", {(0, 1), location}, **params))
    )
    with pytest.raises(ValueError, match="CX") as error:
        operation()
    assert "CX" in str(error.value)
    assert repr(location) in str(error.value)
    assert "2-tuple of non-negative qubit indices" in str(error.value)
    assert _snapshot(simulator) == before


@pytest.mark.parametrize("method", ["run_gate_1", "run_gate_2", "run_measure"])
def test_coin_toss_all_entry_points_check_bounds(method):
    simulator = CoinToss(3, seed=42)
    control = CoinToss(3, seed=42)
    symbol = "MZ" if method == "run_measure" else "X" if method == "run_gate_1" else "CX"
    args = (3,) if method == "run_measure" else (symbol, 3, None) if method == "run_gate_1" else (symbol, 0, 3, None)
    with pytest.raises(ValueError, match=rf"{symbol}: qubit 3 is outside the 3-qubit register"):
        getattr(simulator, method)(*args)
    assert [simulator.run_measure(0) for _ in range(20)] == [control.run_measure(0) for _ in range(20)]


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize("simulate_gate", [False, True])
def test_two_qubit_identity_validates_pairs(simulator_class, simulate_gate):
    simulator = _prepared_simulator(simulator_class)
    before = _snapshot(simulator)
    with pytest.raises(ValueError, match="II requires distinct qubits; repeated qubit 2"):
        simulator.run_gate("II", {(0, 1), (2, 2)}, simulate_gate=simulate_gate)
    if simulator_class is not PauliProp:
        with pytest.raises(ValueError, match="II: qubit 3 is outside the 3-qubit register"):
            simulator.run_gate("II", {(0, 1), (2, 3)}, simulate_gate=simulate_gate)
    assert _snapshot(simulator) == before


@pytest.mark.parametrize(
    ("method", "args", "gate"),
    [
        ("run_gate_1", ("X", -1, None), "X"),
        ("run_gate_2", ("CX", -1, 0, None), "CX"),
        ("run_gate_2", ("CX", 0, -1, None), "CX"),
        ("run_measure", (-1,), "MZ"),
    ],
)
def test_coin_toss_negative_indices_are_gate_named_value_errors(method, args, gate):
    simulator = CoinToss(3)
    with pytest.raises(ValueError, match=rf"{gate}: expected a non-negative qubit index, got -1"):
        getattr(simulator, method)(*args)


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize("params", [{}, {"simulate_gate": True}, {"simulate_gate": False}])
@pytest.mark.parametrize("invalid", [(1, 2), -1, 1.5])
def test_single_qubit_invalid_batch_is_atomic(simulator_class, params, invalid):
    simulator = _prepared_simulator(simulator_class)
    before = _snapshot(simulator)
    # H(0) changes every prepared state, including PauliProp's X frame, so a partial application is visible.
    with pytest.raises(ValueError, match="H: expected a non-negative qubit index or 1-tuple"):
        simulator.run_gate("H", {0, invalid}, **params)
    assert _snapshot(simulator) == before


@pytest.mark.parametrize("simulator_class", FIXED_REGISTER_CLASSES)
@pytest.mark.parametrize("params", [{}, {"simulate_gate": True}, {"simulate_gate": False}])
def test_single_qubit_out_of_range_batch_is_atomic(simulator_class, params):
    simulator = simulator_class(3)
    before = _snapshot(simulator)
    with pytest.raises(ValueError, match="X: qubit 3 is outside the 3-qubit register"):
        simulator.run_gate("X", {0, 3}, **params)
    assert _snapshot(simulator) == before


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize("params", [{}, {"simulate_gate": True}])
def test_single_qubit_operands_are_extracted_once(simulator_class, params):
    simulator = _prepared_simulator(simulator_class)
    expected = _prepared_simulator(simulator_class)
    expected.run_gate("H", {0}, **params)
    qubit = _ChangingIndex(0)
    simulator.run_gate("H", {qubit}, **params)
    assert qubit.calls == 1
    assert _snapshot(simulator) == _snapshot(expected)


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize("params", [{}, {"simulate_gate": True}, {"simulate_gate": False}])
@pytest.mark.parametrize(
    ("gate", "locations", "duplicates"),
    [
        ("SYY", {(1, 2), (0, 1)}, [1]),
        ("H", {0, (0,)}, [0]),
        ("SYY", {(2, 0), (0, 1), (1, 2)}, [0, 1, 2]),
        ("H", {1, (1,), 0, (0,)}, [0, 1]),
    ],
)
def test_run_gate_overlapping_batch_is_atomic(simulator_class, params, gate, locations, duplicates):
    simulator = _prepared_simulator(simulator_class)
    before = _snapshot(simulator)
    with pytest.raises(ValueError, match="requires distinct qubits") as error:
        simulator.run_gate(gate, locations, **params)
    assert str(error.value) == f"{gate} requires distinct qubits; duplicated qubits: {duplicates}"
    assert _snapshot(simulator) == before


@pytest.mark.parametrize("gate", ["h", "sz", "sx", "sy", "mz", "cx", "cy", "cz", "swap"])
def test_pauli_prop_list_overlap_is_atomic(gate):
    simulator = _prepared_simulator(PauliProp)
    if gate == "sx":
        simulator.add_paulis({"Z": {0}})  # SX leaves the X frame unchanged; it changes Y.
    before = _snapshot(simulator)
    # Each gate's first location touches qubit 0, so a partial application changes the
    # frame. MZ never changes the frame, so for it only the error is checked.
    qubits = [(0, 1), (1, 2)] if gate in {"cx", "cy", "cz", "swap"} else [0, 1, 1]
    with pytest.raises(ValueError, match="requires distinct qubits") as error:
        getattr(simulator, gate)(qubits)
    assert str(error.value) == f"{gate.upper()} requires distinct qubits; duplicated qubits: [1]"
    assert _snapshot(simulator) == before


# `run_gate` reads parameters once, applies only validated native targets, and
# builds its result from native keys after every location has been applied.

NUM_QUBITS = 4


def _state(simulator):
    if isinstance(simulator, PauliProp):
        return simulator.to_dense_string(NUM_QUBITS)
    return _snapshot(simulator)


def _superposed(simulator_class):
    """Z rotations change the state of every qubit."""
    if simulator_class is PauliProp:
        simulator = PauliProp()
        simulator.add_paulis({"X": set(range(NUM_QUBITS))})
    else:
        simulator = simulator_class(NUM_QUBITS)
        simulator.run_gate("H", set(range(NUM_QUBITS)))
    return simulator


def _all_ones(simulator_class):
    """Every qubit measures 1 in Z, so every outcome appears in every result."""
    if simulator_class is PauliProp:
        simulator = PauliProp()
        simulator.add_paulis({"X": set(range(NUM_QUBITS))})
    else:
        simulator = simulator_class(NUM_QUBITS)
        simulator.run_gate("X", set(range(NUM_QUBITS)))
    return simulator


class _ConvertsOnce:
    """A parameter whose conversion succeeds once and raises on any later call."""

    def __init__(self, value):
        self.value = value
        self.calls = 0

    def _convert(self):
        self.calls += 1
        if self.calls > 1:
            msg = "parameter converted more than once"
            raise RuntimeError(msg)
        return self.value

    def __float__(self):
        return float(self._convert())

    def __index__(self):
        return int(self._convert())


def _assert_plain_keys(results):
    for key in results:
        assert type(key) is int or (type(key) is tuple and all(type(qubit) is int for qubit in key)), key


PATHS = {"batch": {}, "per_location": {"simulate_gate": True}}


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize(
    ("gate", "locations", "params"),
    [
        ("RZ", {0, 1, 2}, {"angle": math.pi / 2}),
        ("RZZ", {(0, 1), (2, 3)}, {"angle": math.pi / 2}),
        ("RXY1Q", {0, (1,), 2}, {"angles": [math.pi / 2, 0.0]}),
    ],
)
def test_run_gate_converts_each_parameter_once(simulator_class, gate, locations, params):
    simulator = _superposed(simulator_class)
    expected = _superposed(simulator_class)
    expected.run_gate(gate, locations, **params)
    converting = {
        key: [_ConvertsOnce(v) for v in value] if isinstance(value, list) else _ConvertsOnce(value)
        for key, value in params.items()
    }
    assert simulator.run_gate(gate, locations, **converting) == {}
    for value in converting.values():
        for parameter in value if isinstance(value, list) else [value]:
            assert parameter.calls == 1
    assert _state(simulator) == _state(expected)


@pytest.mark.parametrize("simulator_class", [SparseStab, Stabilizer])
@pytest.mark.parametrize("gate", ["MZ", "MZForced", "Measure"])
def test_run_gate_converts_forced_outcome_once(simulator_class, gate):
    simulator = _superposed(simulator_class)
    forced = _ConvertsOnce(1)
    results = simulator.run_gate(gate, {0, (1,), 2}, forced_outcome=forced)
    assert forced.calls == 1
    assert results == {0: 1, (1,): 1, 2: 1}
    assert simulator.run_gate("MZ", {0, 1, 2}, simulate_gate=True) == {0: 1, 1: 1, 2: 1}


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize("path", PATHS)
def test_run_gate_result_keys_never_hash_caller_locations(simulator_class, path):
    class Location(int):
        fail = False

        def __hash__(self):
            if Location.fail:
                msg = "location hashed after validation"
                raise RuntimeError(msg)
            return super().__hash__()

    simulator = _all_ones(simulator_class)
    locations = {Location(0), Location(1), (Location(2),)}
    Location.fail = True
    results = simulator.run_gate("MZ", locations, **PATHS[path])
    assert results == {0: 1, 1: 1, (2,): 1}
    _assert_plain_keys(results)


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("gate", ["MZ", "MX", "Measure"])
def test_run_gate_result_keys_keep_location_shape(simulator_class, path, gate):
    simulator = _all_ones(simulator_class)
    if gate == "MX":
        simulator.run_gate("H", set(range(NUM_QUBITS)))
    singleton = (1,)
    results = simulator.run_gate(gate, {0, singleton, 2}, **PATHS[path])
    assert results == {0: 1, singleton: 1, 2: 1}
    _assert_plain_keys(results)
    assert results[singleton] == 1


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
def test_run_gate_ignores_location_set_mutated_by_a_parameter(simulator_class):
    locations = {0, 1}

    class GrowingAngle:
        def __float__(self):
            locations.add(3)
            return math.pi / 2

    simulator = _superposed(simulator_class)
    expected = _superposed(simulator_class)
    expected.run_gate("RZ", {0, 1}, angle=math.pi / 2)
    assert simulator.run_gate("RZ", locations, angle=GrowingAngle()) == {}
    assert locations == {0, 1, 3}
    assert _state(simulator) == _state(expected)


def _failing_qubits():
    yield 1
    msg = "qubit iteration failed"
    raise RuntimeError(msg)


@pytest.mark.parametrize(
    ("make_invalid", "error"),
    [
        (lambda: {"Z": {1, "bad"}}, TypeError),
        (lambda: {"X": [2, None]}, TypeError),
        (lambda: {3: {1}}, TypeError),
        (lambda: {"Y": 4}, TypeError),
        (lambda: {"Y": _failing_qubits()}, RuntimeError),
        (lambda: {"Z": {1}, "Q": {2}}, ValueError),
    ],
)
def test_pauli_prop_set_faults_keeps_faults_when_mapping_is_invalid(make_invalid, error):
    simulator = PauliProp()
    simulator.set_faults({"X": {0}, "Z": {2}})
    before = simulator.faults
    with pytest.raises(error):
        simulator.set_faults(make_invalid())
    assert simulator.faults == before
    simulator.set_faults({"Y": {1}})
    assert simulator.faults == {"X": set(), "Y": {1}, "Z": set()}


@pytest.mark.parametrize("method", ["set_faults", "add_paulis"])
@pytest.mark.parametrize("key", ["Q", "x", "I", ""])
def test_pauli_prop_rejects_unknown_pauli_keys(method, key):
    simulator = PauliProp()
    simulator.set_faults({"X": {0}})
    before = simulator.faults
    message = f'unsupported Pauli key "{key}"; use "X", "Y", or "Z"'
    with pytest.raises(ValueError, match=re.escape(message)):
        getattr(simulator, method)({"Z": {1}, key: {2}})
    assert simulator.faults == before


def test_pauli_prop_set_faults_converts_a_snapshot_of_the_mapping():
    faults = {}

    class Qubits:
        def __iter__(self):
            faults["Z"] = {5}
            return iter([1])

    faults["X"] = Qubits()
    simulator = PauliProp()
    simulator.set_faults(faults)
    assert simulator.faults == {"X": {1}, "Y": set(), "Z": set()}


class _MutatingIndex:
    """A location operand whose conversion adds a junk member to the location set."""

    def __init__(self, value, locations):
        self.value = value
        self.locations = locations

    def __index__(self):
        self.locations.add("junk")
        return self.value


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize(
    ("gate", "make_locations", "plain"),
    [
        # H changes every all-ones state, including PauliProp's X frame, which X leaves unchanged.
        ("H", lambda locations: {0, _MutatingIndex(1, locations)}, {0, 1}),
        ("H", lambda locations: {0, (_MutatingIndex(1, locations),)}, {0, 1}),
        ("CX", lambda locations: {(0, 1), (_MutatingIndex(2, locations), 3)}, {(0, 1), (2, 3)}),
    ],
)
def test_run_gate_validates_a_snapshot_of_the_location_set(simulator_class, gate, make_locations, plain):
    simulator = _all_ones(simulator_class)
    expected = _all_ones(simulator_class)
    expected.run_gate(gate, plain)
    locations = set()
    locations |= make_locations(locations)
    assert simulator.run_gate(gate, locations) == {}
    assert "junk" in locations
    assert _state(simulator) == _state(expected)


class _RaisingIterSet(set):
    """A location set whose ``__iter__`` raises before yielding anything."""

    def __iter__(self):
        msg = "location iteration refused"
        raise RuntimeError(msg)


class _FailingAfterOneSet(set):
    """A location set whose ``__iter__`` yields one valid location, then raises."""

    def __iter__(self):
        yield next(set.__iter__(self))
        msg = "location iteration refused"
        raise RuntimeError(msg)


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize("set_class", [_RaisingIterSet, _FailingAfterOneSet])
# H changes every all-ones state, including PauliProp's X frame, so a partial application is visible.
@pytest.mark.parametrize(("gate", "locations"), [("H", {0, 1}), ("CX", {(0, 1), (2, 3)})])
def test_run_gate_propagates_location_set_iteration_errors(simulator_class, set_class, gate, locations):
    simulator = _all_ones(simulator_class)
    before = _state(simulator)
    with pytest.raises(RuntimeError, match="location iteration refused"):
        simulator.run_gate(gate, set_class(locations))
    assert _state(simulator) == before


class _IndexOnly:
    """A qubit operand that converts through ``__index__`` but hashes by identity."""

    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


@pytest.mark.parametrize("simulator_class", BATCH_CLASSES)
@pytest.mark.parametrize(
    "make_location",
    # The gate lambda accepts a bare location or a 1-tuple; cover both input forms.
    [_IndexOnly, lambda qubit: (_IndexOnly(qubit),)],
    ids=["bare", "tuple"],
)
def test_bindings_measurement_returns_outcome_for_index_only_location(simulator_class, make_location):
    simulator = _all_ones(simulator_class)
    assert simulator.bindings["MZ"](simulator, make_location(1)) == 1


# For every gate spelling that takes a parameter: each parameter is converted
# exactly once per run_gate call, however many locations the call has, and a
# parameter whose first conversion fails leaves the simulator unchanged.

FORCING_CLASSES = (SparseStab, Stabilizer)
PLAIN_PARAMS = {
    "radians": {"angle": math.pi / 2},
    "angle": {"angle": math.pi / 2},
    "angles:2": {"angles": [math.pi / 2, math.pi / 2]},
    "angles:3": {"angles": [math.pi / 2, math.pi / 2, math.pi / 2]},
    "forced_outcome": {"forced_outcome": 1},
    "optional_forced_outcome": {"forced_outcome": 1},
}


def _seeded(simulator_class):
    """A seeded superposition, so rotations and random outcomes are observable and repeatable."""
    if simulator_class is PauliProp:
        return _superposed(PauliProp)
    simulator = simulator_class(NUM_QUBITS, seed=11)
    simulator.run_gate("H", set(range(NUM_QUBITS)))
    return simulator


def _parametrized_cases():
    cases = []
    for simulator_class in BATCH_CLASSES:
        bindings = _seeded(simulator_class).bindings
        for spelling, _, mode, qubit_count in _gate_bindings_symbols():
            if mode in PLAIN_PARAMS and spelling in bindings:
                reads = not mode.endswith("forced_outcome") or simulator_class in FORCING_CLASSES
                cases.append(
                    pytest.param(
                        simulator_class,
                        spelling,
                        mode,
                        qubit_count,
                        reads,
                        id=f"{simulator_class.__name__}-{spelling}",
                    )
                )
    return cases


PARAMETRIZED_CASES = _parametrized_cases()


def _batch(qubit_count):
    return {0, 1} if qubit_count == 1 else {(0, 1), (2, 3)}


def _wrap(params, wrapper):
    return {
        key: [wrapper(v) for v in value] if isinstance(value, list) else wrapper(value) for key, value in params.items()
    }


def _flat(params):
    return [parameter for value in params.values() for parameter in (value if isinstance(value, list) else [value])]


def test_parametrized_cases_cover_every_parameter_kind():
    modes = {mode for _, _, mode, _ in _gate_bindings_symbols()}
    assert modes - {"none"} == set(PLAIN_PARAMS)
    covered = {(case.values[0], case.values[1]) for case in PARAMETRIZED_CASES}
    for spelling in ["CRX", "CRY", "CRZ", "U", "RXY1Q", "RXYXY2Q", "RXXRYYRZZ", "RZZ"]:
        assert (StateVec, spelling) in covered
    for simulator_class in FORCING_CLASSES:
        for spelling in ["PZ", "PZForced", "Init", "MZ", "MZForced", "Measure"]:
            assert (simulator_class, spelling) in covered


@pytest.mark.parametrize(("simulator_class", "spelling", "mode", "qubit_count", "reads"), PARAMETRIZED_CASES)
def test_parametrized_gate_converts_each_parameter_once(simulator_class, spelling, mode, qubit_count, reads):
    plain = PLAIN_PARAMS[mode]
    expected = _seeded(simulator_class)
    expected_results = expected.run_gate(spelling, _batch(qubit_count), **plain)
    simulator = _seeded(simulator_class)
    converting = _wrap(plain, _ConvertsOnce)
    results = simulator.run_gate(spelling, _batch(qubit_count), **converting)
    assert [parameter.calls for parameter in _flat(converting)] == [int(reads)] * len(_flat(converting))
    assert results == expected_results
    assert _state(simulator) == _state(expected)


REJECTED_PARAMETER = (
    r"Expected (a valid angle parameter|valid angle parameters|a float radians parameter)|requires 'forced_outcome'"
)


class _RejectsFirst:
    """A parameter whose first conversion fails."""

    def __float__(self):
        msg = "parameter rejected"
        raise RuntimeError(msg)

    __index__ = __float__


@pytest.mark.parametrize(
    ("simulator_class", "spelling", "mode", "qubit_count", "reads"),
    [case for case in PARAMETRIZED_CASES if case.values[4]],
)
def test_parametrized_gate_rejected_parameter_changes_nothing(simulator_class, spelling, mode, qubit_count, reads):
    simulator = _seeded(simulator_class)
    before = _state(simulator)
    with pytest.raises(ValueError, match=REJECTED_PARAMETER):
        simulator.run_gate(spelling, _batch(qubit_count), **_wrap(PLAIN_PARAMS[mode], lambda _: _RejectsFirst()))
    assert _state(simulator) == before
