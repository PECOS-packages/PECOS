"""Mast rejects a whole call if its materialized rotations would not fit."""

import re

import pecos_rslib_exp as exp
import pytest


def capacity_error(symbol, needed, remaining, capacity, *, merge_rz=False):
    message = (
        f"{symbol} exceeds injection capacity (needed {needed}, remaining {remaining}, "
        f"max_non_clifford={capacity}). Construct Mast with a larger max_non_clifford."
    )
    if merge_rz:
        message += (
            " With merge_rz, each deferred RZ rotation that remains non-Clifford uses a slot "
            "when H, CX, a gate built from them, a measurement, or flush applies it."
        )
    return pytest.raises(ValueError, match=f"^{re.escape(message)}$")


def snapshot(sim):
    # Mast exposes stored diagnostics but no state vector. Also check the
    # prepared state by undoing the preparation and measuring below.
    return (
        sim.num_ancillas_used,
        sim.remaining_injections,
        sim.stats(),
        sim.projection_records(),
        sim.max_bond_dim,
        sim.truncation_error,
    )


def test_second_t_exceeds_capacity():
    sim = exp.Mast(2, 1, merge_rz=False)
    sim.run_1q_gate("T", 0)
    assert sim.num_ancillas_used == 1
    with capacity_error("T", 1, 0, 1):
        sim.run_1q_gate("T", 1)
    assert sim.num_ancillas_used == 1


def test_rejects_all_locations_before_first_injection():
    sim = exp.Mast(3, 1, seed=42)
    sim.run_gate("H", {0, 1})
    before = snapshot(sim)
    with capacity_error("T", 2, 1, 1):
        sim.run_gate("T", {0, 1})
    assert snapshot(sim) == before
    assert sim.num_ancillas_used == 0
    sim.run_gate("H", {0, 1})
    assert sim.run_gate("MZ", {0, 1, 2}) == {0: 0, 1: 0, 2: 0}


@pytest.mark.parametrize("symbol", ["RX", "RY", "RZ", "RZZ"])
def test_rotation_costs_one_injection(symbol):
    sim = exp.Mast(2, 1)
    run, target = (sim.run_2q_gate, (0, 1)) if symbol == "RZZ" else (sim.run_1q_gate, 0)
    run(symbol, target, {"angle": 0.37})
    assert sim.num_ancillas_used == 1
    with capacity_error(symbol, 1, 0, 1):
        run(symbol, target, {"angle": 0.37})
    assert sim.num_ancillas_used == 1


def test_rx_with_merging_explains_capacity_without_prior_pending_rotations():
    sim = exp.Mast(1, 0, merge_rz=True)
    with capacity_error("RX", 1, 0, 0, merge_rz=True):
        sim.run_1q_gate("RX", 0, {"angle": 0.37})
    assert sim.num_ancillas_used == 0


@pytest.mark.parametrize("symbol", ["H", "MZ", "PZ", "PX", "SZZ"])
def test_pending_rotation_only_costs_capacity_when_materialized(symbol):
    sim = exp.Mast(2, 1, merge_rz=True)
    sim.run_gate("T", {1})
    assert sim.num_ancillas_used == 0
    sim.flush()
    assert sim.remaining_injections == 0

    sim.run_gate("T", {0})
    sim.run_gate("S", {0})
    sim.run_gate("Z", {0})
    sim.run_gate("CZ", {(0, 1)})
    before = snapshot(sim)
    with capacity_error(symbol, 1, 0, 1, merge_rz=True):
        sim.run_gate(symbol, {(0, 1)} if symbol == "SZZ" else {0})
    assert snapshot(sim) == before
    # The rejected call must leave the pending T available for cancellation.
    sim.run_gate("Tdg", {0})
    sim.flush()


def test_zero_capacity_allows_merging_through_s():
    sim = exp.Mast(1, 0, merge_rz=True)
    sim.run_1q_gate("T", 0)
    sim.run_1q_gate("S", 0)
    sim.run_1q_gate("Tdg", 0)
    sim.flush()
    assert sim.num_ancillas_used == 0

    sim.run_1q_gate("T", 0)
    with capacity_error("H", 1, 0, 0, merge_rz=True):
        sim.run_1q_gate("H", 0)


def test_flush_rejects_all_pending_rotations_together():
    sim = exp.Mast(2, 1, seed=42, merge_rz=True)
    sim.run_gate("H", {0, 1})
    sim.run_gate("T", {0, 1})
    assert sim.num_ancillas_used == 0
    before = snapshot(sim)
    with capacity_error("flush", 2, 1, 1, merge_rz=True):
        sim.flush()
    assert snapshot(sim) == before
    sim.run_gate("Tdg", {0, 1})
    sim.flush()
    assert sim.num_ancillas_used == 0
    sim.run_gate("H", {0, 1})
    assert sim.run_gate("MZ", {0, 1}) == {0: 0, 1: 0}


def test_rotation_converts_angle_once_for_both_passes_and_all_locations():
    class Angle:
        calls = 0

        def __float__(self):
            self.calls += 1
            return 0.37 if self.calls == 1 else 0.0

    sim = exp.Mast(2, 2)
    angle = Angle()
    sim.run_gate("RZ", {0, 1}, angle=angle)
    assert angle.calls == 1
    assert sim.num_ancillas_used == 2


def test_result_keys_never_hash_caller_locations():
    class Location(int):
        fail = False

        def __hash__(self):
            if self.fail:
                msg = "result key failed"
                raise RuntimeError(msg)
            return super().__hash__()

    sim = exp.Mast(2, 2, merge_rz=True)
    sim.run_gate("T", {0, 1})
    locations = {Location(0), Location(1)}
    Location.fail = True
    results = sim.run_gate("MZ", locations)
    assert results == {0: 0, 1: 0}
    assert all(type(key) is int for key in results)
    assert sim.num_ancillas_used == 2
    assert len(sim.projection_records()) == 2
