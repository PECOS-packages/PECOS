"""Whole-set location validation for the experimental simulators."""

import math

import pecos_rslib_exp as exp
import pytest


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


def test_measurement_preserves_location_keys(sim):
    sim.run_gate("X", {0, (2,)})
    singleton = (1,)
    results = sim.run_gate("MZ", {0, singleton, 2})
    assert results == {0: 1, singleton: 0, 2: 1}
    assert any(key is singleton for key in results)
