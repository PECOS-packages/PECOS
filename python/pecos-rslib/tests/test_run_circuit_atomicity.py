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

"""Native circuit execution must finish preparing caller input before applying any gate."""

import math
import re

import pytest
from pecos_rslib import PauliProp, SparseStab, Stabilizer, StabVec, StateVec

SIMULATORS = [StateVec, Stabilizer, SparseStab, StabVec]


class _Circuit:
    def __init__(self, *items):
        self._items = items

    def items(self):
        yield from self._items


class _BrokenIterator(_Circuit):
    def items(self):
        yield from super().items()
        msg = "iterator failed"
        raise RuntimeError(msg)


class _BrokenLocations(set):
    def __sub__(self, other):
        msg = "subtraction failed"
        raise RuntimeError(msg)


class _BrokenAngle:
    def __float__(self):
        msg = "conversion failed"
        raise RuntimeError(msg)

    def __repr__(self):
        return "broken_angle"


def _state(simulator):
    if isinstance(simulator, StateVec):
        return simulator.__reduce__()[1]
    if isinstance(simulator, StabVec):
        return simulator.state_vector()
    return simulator.stab_tableau(), simulator.destab_tableau()


def _twins(simulator_class):
    return simulator_class(2, seed=11), simulator_class(2, seed=11)


def _measurements(simulator):
    outcomes = []
    for _ in range(12):
        simulator.run_gate("H", {0})
        outcomes.append(simulator.run_gate("MZ", {0}))
    return outcomes


def _assert_rejected(simulator_class, circuit, error, message, *, removed=None, method="run_circuit"):
    simulator, twin = _twins(simulator_class)
    with pytest.raises(error, match=rf"^{re.escape(message)}$"):
        getattr(simulator, method)(circuit, removed)
    assert _state(simulator) == _state(twin)
    assert _measurements(simulator) == _measurements(twin)


BAD_ANGLE = (
    "Expected a valid angle parameter for RX, got broken_angle: "
    "TypeError: expected angle64 or float for angle parameter; supply a finite angle"
)


@pytest.mark.parametrize("simulator_class", SIMULATORS)
@pytest.mark.parametrize(
    ("item", "error", "message"),
    [
        pytest.param(("NOPE", {1}, {}), ValueError, "Unsupported single-qubit gate: NOPE", id="unknown"),
        pytest.param(("X", {2}, {}), ValueError, "X: qubit 2 is outside the 2-qubit register", id="bounds"),
        pytest.param(("RX", {1}, {}), ValueError, "RX requires an 'angle' parameter", id="missing"),
        pytest.param(("RX", {1}, {"angle": _BrokenAngle()}), ValueError, BAD_ANGLE, id="conversion"),
        pytest.param(("R1XY", {1}, {}), ValueError, "RXY1Q requires an 'angles' parameter", id="alias"),
        pytest.param(("X", {1}), IndexError, "tuple index out of range", id="short"),
        pytest.param(["X", {1}, {}], TypeError, "'list' object is not an instance of 'tuple'", id="item"),
        pytest.param(("X", [1], {}), TypeError, "'list' object is not an instance of 'set'", id="locations"),
        pytest.param(("X", {1}, []), TypeError, "'list' object is not an instance of 'dict'", id="params"),
    ],
)
def test_bad_last_item(simulator_class, item, error, message):
    _assert_rejected(simulator_class, _Circuit(("H", {0}, {}), item), error, message)


@pytest.mark.parametrize("simulator_class", [Stabilizer, SparseStab])
@pytest.mark.parametrize(
    ("item", "message"),
    [
        (("RX", {1}, {"angle": math.pi / 4}), "RX(0.125000 turns) is not a Clifford rotation"),
        (
            ("R2XXYYZZ", {(0, 1)}, {"angles": (0.0, 0.0, math.pi / 4)}),
            "RXXRYYRZZ(alpha=0.000000 turns, beta=0.000000 turns, gamma=0.125000 turns) is not a Clifford rotation",
        ),
        (("MZForced", {1}, {}), "MZForced requires a 'forced_outcome' parameter"),
    ],
    ids=["rotation", "composite", "forced"],
)
def test_stabilizer_admission(simulator_class, item, message):
    _assert_rejected(simulator_class, _Circuit(("H", {0}, {}), item), ValueError, message)


def test_invalid_controlled_rotation():
    circuit = _Circuit(("H", {0}, {}), ("CRY", {(0, 1)}, {"angle": _BrokenAngle()}))
    _assert_rejected(StateVec, circuit, ValueError, "Expected a float radians parameter for controlled rotation gate")


@pytest.mark.parametrize("simulator_class", SIMULATORS)
def test_iterator_failure(simulator_class):
    _assert_rejected(simulator_class, _BrokenIterator(("H", {0}, {})), RuntimeError, "iterator failed")


@pytest.mark.parametrize("simulator_class", SIMULATORS)
def test_subtraction_failure(simulator_class):
    circuit = _Circuit(("H", {0}, {}), ("X", _BrokenLocations({1}), {}))
    _assert_rejected(simulator_class, circuit, RuntimeError, "subtraction failed", removed={1})


@pytest.mark.parametrize("simulator_class", SIMULATORS)
def test_rng_unchanged_after_rejection(simulator_class):
    # Measuring and resetting would consume randomness even though qubit 0 ends up back in |0>.
    circuit = _Circuit(("H", {0}, {}), ("MZ", {0}, {}), ("PZ", {0}, {}), ("RX", {1}, {}))
    _assert_rejected(simulator_class, circuit, ValueError, "RX requires an 'angle' parameter")


@pytest.mark.parametrize("simulator_class", [Stabilizer, SparseStab, StabVec])
def test_add_faults(simulator_class):
    circuit = _Circuit(("H", {0}, {}), ("RX", {1}, {}))
    _assert_rejected(simulator_class, circuit, ValueError, "RX requires an 'angle' parameter", method="add_faults")


@pytest.mark.parametrize("simulator_class", SIMULATORS)
def test_quantum_circuit(simulator_class):
    import pecos

    circuit = pecos.QuantumCircuit()
    circuit.append("H", {0})
    circuit.append("X", {2})
    _assert_rejected(simulator_class, circuit, ValueError, "X: qubit 2 is outside the 2-qubit register")


@pytest.mark.parametrize("simulator_class", SIMULATORS)
def test_first_error_precedes_malformed_item(simulator_class):
    circuit = _Circuit(("RX", {0}, {"angle": _BrokenAngle()}), ("X",))
    _assert_rejected(simulator_class, circuit, ValueError, BAD_ANGLE)


@pytest.mark.parametrize("simulator_class", SIMULATORS)
def test_later_conversion_cannot_change_earlier_gate(simulator_class):
    rotation = {"angle": math.pi}
    measurement = {}

    class MutatingAngle:
        def __float__(self):
            rotation["angle"] = 0.0
            measurement["simulate_gate"] = False
            return math.pi / 2

    def circuit(angle):
        return _Circuit(("RX", {0}, rotation), ("MZ", {0, 1}, measurement), ("RY", {1}, {"angle": angle}))

    simulator, twin = _twins(simulator_class)
    expected = twin.run_circuit(circuit(math.pi / 2))
    assert expected[0] == 1
    assert simulator.run_circuit(circuit(MutatingAngle())) == expected
    assert rotation["angle"] == 0.0
    assert measurement == {"simulate_gate": False}
    assert _state(simulator) == _state(twin)


@pytest.mark.parametrize("simulator_class", SIMULATORS)
def test_conversion_once_per_gate(simulator_class):
    class Counter:
        calls = 0

        def __float__(self):
            self.calls += 1
            return math.pi / 2

    angle = Counter()
    params = {"angle": angle}
    circuit = _Circuit(("RX", {0, 1}, params), ("RZ", {0, 1}, params))
    simulator_class(2).run_circuit(circuit)
    assert angle.calls == 2


@pytest.mark.parametrize("simulator_class", SIMULATORS)
def test_removed_and_skipped_locations(simulator_class):
    simulator, twin = _twins(simulator_class)
    circuit = _Circuit(("H", {0, 2}, {}), ("RX", {2}, {}), ("RY", {1}, {"simulate_gate": False}))
    assert simulator.run_circuit(circuit, removed_locations={2}) == twin.run_gate("H", {0})
    assert _state(simulator) == _state(twin)


@pytest.mark.parametrize("simulator_class", SIMULATORS)
def test_success_matches_individual_gates(simulator_class):
    simulator, twin = _twins(simulator_class)
    circuit = _Circuit(
        ("H", {0}, {}),
        ("CX", {(0, 1)}, {}),
        ("RZ", {0, 1}, {"angle": math.pi / 2}),
        ("MZ", {0, (1,)}, {}),
        ("X", {0}, {}),
        ("MZ", {0}, {"simulate_gate": True}),
    )
    expected = {}
    for symbol, locations, params in circuit.items():
        expected.update(twin.run_gate(symbol, locations, **params))
    assert simulator.run_circuit(circuit) == expected
    assert _state(simulator) == _state(twin)
    assert _measurements(simulator) == _measurements(twin)


@pytest.mark.parametrize("simulator_class", [*SIMULATORS, PauliProp])
@pytest.mark.parametrize(
    ("method", "symbol", "location", "arity"),
    [
        ("run_1q_gate", "RXX", 0, "single"),
        ("run_2q_gate", "RX", (0, 1), "two"),
        ("run_gate_internal", "RXX", (0,), "single"),
        ("run_gate_internal", "RX", (0, 1), "two"),
    ],
)
def test_direct_unsupported_gate_precedes_parameter_conversion(simulator_class, method, symbol, location, arity):
    simulator = PauliProp() if simulator_class is PauliProp else simulator_class(2)
    suffix = f": {symbol}" if simulator_class is StabVec else ""
    with pytest.raises(ValueError, match=rf"^Unsupported {arity}-qubit gate{suffix}$"):
        getattr(simulator, method)(symbol, location, {"angle": _BrokenAngle()})


@pytest.mark.parametrize("simulator_class", [Stabilizer, SparseStab, StabVec, PauliProp])
@pytest.mark.parametrize("params", [None, {"angle": _BrokenAngle()}])
def test_direct_unsupported_controlled_rotation(simulator_class, params):
    simulator = PauliProp() if simulator_class is PauliProp else simulator_class(2)
    suffix = ": CRX" if simulator_class is StabVec else ""
    with pytest.raises(ValueError, match=rf"^Unsupported two-qubit gate{suffix}$"):
        simulator.run_2q_gate("CRX", (0, 1), params)
