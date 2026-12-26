"""Whole-set location validation for the experimental simulators."""

import math

import pecos_rslib_exp as exp
import pytest
from pecos_rslib import _gate_bindings_symbols


@pytest.fixture(params=[exp.Mast, exp.StabMps, exp.StabMpsCompile])
def sim(request):
    if request.param is exp.Mast:
        # Make each non-Clifford rotation consume an ancilla immediately.
        return exp.Mast(3, 3, merge_rz=False)
    return request.param(3)


@pytest.mark.parametrize(
    ("gate", "locations", "duplicates"),
    [
        ("SZZ", {(1, 2), (0, 1)}, [1]),
        ("H", {0, (0,)}, [0]),
        ("SZZ", {(2, 0), (0, 1), (1, 2)}, [0, 1, 2]),
        ("H", {1, (1,), 0, (0,)}, [0, 1]),
    ],
)
def test_rejects_overlapping_locations(sim, gate, locations, duplicates):
    with pytest.raises(ValueError, match="requires distinct qubits") as exc:
        sim.run_gate(gate, locations)
    assert str(exc.value) == f"{gate} requires distinct qubits; duplicated qubits: {duplicates}"


def snapshot(sim):
    """StabMps exposes its state; Mast and StabMpsCompile expose only counters.

    The counters change whenever a non-Clifford rotation is applied, so they
    show whether a rotation ran, but not which qubit it ran on.
    """
    if isinstance(sim, exp.Mast):
        return sim.num_ancillas_used
    if isinstance(sim, exp.StabMpsCompile):
        return sim.total_nonclifford
    return sim.state_vector_up_to_phase()


@pytest.mark.parametrize(
    ("other", "error", "message"),
    [
        ((1, 2), ValueError, r"RZZ requires distinct qubits; duplicated qubits: \[1\]"),
        ((2, 2), ValueError, "Two-qubit gate requires distinct qubit locations"),
        ((2, 3), IndexError, "RZZ: qubit 3 out of bounds"),
        ((-1, 2), IndexError, "RZZ: qubit -1 out of bounds"),
        (2, ValueError, "RZZ locations mix 1-qubit and 2-qubit entries"),
        ((), ValueError, "Gate location must be 1 or 2 qubits"),
        ((0, 1, 2), ValueError, "Gate location must be 1 or 2 qubits"),
    ],
)
def test_invalid_locations_leave_state_unchanged(sim, other, error, message):
    # H on qubit 1 puts (0, 1) in a parity superposition, so RZZ(pi/4) changes
    # relative phases. CPython iterates these small-int tuple sets in a fixed
    # order with (0, 1) first, so per-location dispatch would apply it before
    # reaching the invalid element.
    sim.run_gate("H", {1})
    before = snapshot(sim)
    valid = (0, 1)
    with pytest.raises(error, match=message):
        sim.run_gate("RZZ", {valid, other}, angle=math.pi / 4)
    assert snapshot(sim) == before

    sim.run_gate("RZZ", {valid}, angle=math.pi / 4)
    assert snapshot(sim) != before


def assert_plain_keys(results):
    for key in results:
        assert type(key) is int or (type(key) is tuple and all(type(qubit) is int for qubit in key)), key


def test_measurement_preserves_location_keys(sim):
    sim.run_gate("X", {0, (2,)})
    singleton = (1,)
    results = sim.run_gate("MZ", {0, singleton, 2})
    assert results == {0: 1, singleton: 0, 2: 1}
    assert results[singleton] == 0
    assert_plain_keys(results)


def test_result_keys_never_hash_caller_locations(sim):
    class Location(int):
        fail = False

        def __hash__(self):
            if Location.fail:
                msg = "location hashed after validation"
                raise RuntimeError(msg)
            return super().__hash__()

    sim.run_gate("X", {0, 2})
    locations = {Location(0), Location(1), (Location(2),)}
    Location.fail = True
    results = sim.run_gate("MZ", locations)
    assert results == {0: 1, 1: 0, (2,): 1}
    assert_plain_keys(results)


def test_rotation_converts_angle_once(sim):
    class Angle:
        calls = 0

        def __float__(self):
            self.calls += 1
            if self.calls > 1:
                msg = "angle converted more than once"
                raise RuntimeError(msg)
            return 0.37

    expected = type(sim)(3, 3, merge_rz=False) if isinstance(sim, exp.Mast) else type(sim)(3)
    for simulator in (sim, expected):
        simulator.run_gate("H", {0, 1, 2})
    expected.run_gate("RZ", {0, 1, 2}, angle=0.37)
    angle = Angle()
    assert sim.run_gate("RZ", {0, (1,), 2}, angle=angle) == {}
    assert angle.calls == 1
    assert snapshot(sim) == snapshot(expected)


def test_rotation_ignores_location_set_mutated_by_angle(sim):
    locations = {0, 1}

    class GrowingAngle:
        def __float__(self):
            locations.add(2)
            return 0.37

    expected = type(sim)(3, 3, merge_rz=False) if isinstance(sim, exp.Mast) else type(sim)(3)
    for simulator in (sim, expected):
        simulator.run_gate("H", {0, 1, 2})
    expected.run_gate("RZ", {0, 1}, angle=0.37)
    assert sim.run_gate("RZ", locations, angle=GrowingAngle()) == {}
    assert locations == {0, 1, 2}
    assert snapshot(sim) == snapshot(expected)


def make_sim(simulator_class, num_qubits=4):
    if simulator_class is exp.Mast:
        return exp.Mast(num_qubits, num_qubits, merge_rz=False)
    return simulator_class(num_qubits)


class MutatingIndex:
    """A location operand whose conversion adds a junk member to the location set."""

    def __init__(self, value, locations):
        self.value = value
        self.locations = locations

    def __index__(self):
        self.locations.add("junk")
        return self.value


@pytest.mark.parametrize("simulator_class", [exp.Mast, exp.StabMps, exp.StabMpsCompile])
@pytest.mark.parametrize(
    "make_locations",
    [
        lambda locations: {0, MutatingIndex(1, locations)},
        lambda locations: {0, (MutatingIndex(1, locations),)},
    ],
)
def test_validates_a_snapshot_of_the_location_set(simulator_class, make_locations):
    sim = make_sim(simulator_class)
    locations = set()
    locations |= make_locations(locations)
    assert sim.run_gate("X", locations) == {}
    assert "junk" in locations
    assert sim.run_gate("MZ", {0, 1, 2, 3}) == {0: 1, 1: 1, 2: 0, 3: 0}


class ConvertsOnce:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def __float__(self):
        self.calls += 1
        if self.calls > 1:
            msg = "angle converted more than once"
            raise RuntimeError(msg)
        return self.value


class RejectsFirst:
    def __float__(self):
        msg = "angle rejected"
        raise RuntimeError(msg)


ROTATIONS = [("RX", {0, 1}), ("RY", {0, (1,)}), ("RZ", {0, 1}), ("RZZ", {(0, 1), (2, 3)})]


@pytest.mark.parametrize("simulator_class", [exp.Mast, exp.StabMps, exp.StabMpsCompile])
def test_rotations_table_lists_every_angle_gate(simulator_class):
    """Probe every registered gate spelling without an angle; the ones that ask for one must be in ROTATIONS.

    The exp simulators publish no list of their gates, so the probe tries every
    spelling in pecos_rslib's gate table and records the ones whose error asks
    for an angle. An exp-only spelling that is absent from that table is not
    probed, so a new exp rotation needs a ROTATIONS row added by hand.
    """
    angle_gates = set()
    for spelling, _, _, qubit_count in _gate_bindings_symbols():
        try:
            make_sim(simulator_class).run_gate(spelling, {0} if qubit_count == 1 else {(0, 1)})
        except ValueError as error:
            if f"{spelling} requires params with 'angle'" in str(error):
                angle_gates.add(spelling)
    assert angle_gates == {gate for gate, _ in ROTATIONS}


class RaisingIterSet(set):
    def __iter__(self):
        msg = "location iteration refused"
        raise RuntimeError(msg)


class FailingAfterOneSet(set):
    def __iter__(self):
        yield next(set.__iter__(self))
        msg = "location iteration refused"
        raise RuntimeError(msg)


@pytest.mark.parametrize("simulator_class", [exp.Mast, exp.StabMps, exp.StabMpsCompile])
@pytest.mark.parametrize("set_class", [RaisingIterSet, FailingAfterOneSet])
@pytest.mark.parametrize(("gate", "locations"), [("X", {1, 3}), ("CX", {(0, 1), (2, 3)})])
def test_propagates_location_set_iteration_errors(simulator_class, set_class, gate, locations):
    sim = make_sim(simulator_class)
    sim.run_gate("X", {0, 2})
    with pytest.raises(RuntimeError, match="location iteration refused"):
        sim.run_gate(gate, set_class(locations))
    assert sim.run_gate("MZ", {0, 1, 2, 3}) == {0: 1, 1: 0, 2: 1, 3: 0}


@pytest.mark.parametrize("simulator_class", [exp.Mast, exp.StabMps, exp.StabMpsCompile])
@pytest.mark.parametrize(("gate", "locations"), ROTATIONS)
def test_every_rotation_converts_its_angle_once(simulator_class, gate, locations):
    sim = make_sim(simulator_class)
    expected = make_sim(simulator_class)
    for simulator in (sim, expected):
        simulator.run_gate("H", {0, 1, 2, 3})
    expected.run_gate(gate, locations, angle=0.37)
    angle = ConvertsOnce(0.37)
    assert sim.run_gate(gate, locations, angle=angle) == {}
    assert angle.calls == 1
    assert snapshot(sim) == snapshot(expected)


@pytest.mark.parametrize("simulator_class", [exp.Mast, exp.StabMps, exp.StabMpsCompile])
@pytest.mark.parametrize(("gate", "locations"), ROTATIONS)
def test_every_rotation_rejected_angle_changes_nothing(simulator_class, gate, locations):
    sim = make_sim(simulator_class)
    sim.run_gate("H", {0, 1, 2, 3})
    before = snapshot(sim)
    with pytest.raises(ValueError, match=f"Expected a float 'angle' parameter for {gate}"):
        sim.run_gate(gate, locations, angle=RejectsFirst())
    assert snapshot(sim) == before
