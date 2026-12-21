# Copyright 2026 The PECOS Developers
# Licensed under the Apache License, Version 2.0

"""Fault-distance acceptance under uniform p1=p2=p_meas=p_prep=0.001 noise."""

from time import perf_counter

import pytest
import stim
from pecos.qec import DetectorErrorModel
from pecos.qec.helix import memory_circuit
from pecos.qec.surface.circuit_builder import tick_circuit_to_stim

UNIFORM_NOISE = {"p1": 0.001, "p2": 0.001, "p_meas": 0.001, "p_prep": 0.001}
# Stim set-size cap for cross-checking a distance PECOS proves exactly. A smaller cap can
# only make stim miss a witness and fail the cross-check; it cannot hide a regression, since
# the PECOS assertion catches any change in distance. Size 4 finds the proven distance on
# every pinned circuit here under 1 GB; size 6 peaked at 11 GB per search and ran the hosted
# runner out of memory (#1773).
PINNED_WITNESS_SET_SIZE = 4


def _cluster(basis: str, rounds: int, max_weight: int, distance: int | None) -> None:
    """PECOS connected-cluster search: `distance` per observable, or None for none through `max_weight`."""
    tc = memory_circuit(basis, rounds)
    dem = DetectorErrorModel.from_circuit(tc, **UNIFORM_NOISE)
    start = perf_counter()
    distances = dem.per_observable_fault_distances(max_weight)
    elapsed = perf_counter() - start
    values = [None if result is None else result.distance for result in distances]
    print(f"cluster basis={basis} rounds={rounds} max_weight={max_weight}: {values}, {elapsed:.3f}s", flush=True)
    assert values == [distance, distance], str(distances)


def _stim_witness(basis: str, rounds: int, max_set_size: int = 6) -> None:
    circuit = stim.Circuit(tick_circuit_to_stim(memory_circuit(basis, rounds), **UNIFORM_NOISE))
    start = perf_counter()
    witness = circuit.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=max_set_size,
        dont_explore_edges_with_degree_above=6,
        dont_explore_edges_increasing_symptom_degree=False,
        canonicalize_circuit_errors=True,
    )
    elapsed = perf_counter() - start
    print(f"stim basis={basis} rounds={rounds}: weight={len(witness)}, {elapsed:.3f}s", flush=True)
    assert len(witness) == 6


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_uniform_noise_one_round_distance_six(basis: str) -> None:
    """PECOS proves d = 6 and stim's witness cross-checks it."""
    _cluster(basis, 1, 6, 6)
    _stim_witness(basis, 1)


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_uniform_noise_two_round_cluster_weight_four(basis: str) -> None:
    """Exhaust weight four in the default lane; the slow lane pins d = 6."""
    _cluster(basis, 2, 4, None)


@pytest.mark.slow
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_uniform_noise_two_round_distance_six(basis: str) -> None:
    """PECOS proves d = 6 and stim's witness cross-checks it."""
    _cluster(basis, 2, 6, 6)
    _stim_witness(basis, 2, PINNED_WITNESS_SET_SIZE)


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_two_round_derived_sector_distance(basis: str) -> None:
    """A circuit-derived exact sector proves distance six for both memory observables."""
    tc = memory_circuit(basis, 2)
    dem = DetectorErrorModel.from_circuit(tc, **UNIFORM_NOISE)
    reduction = dem.detector_sector_reduction(circuit=tc)
    assert len(reduction.kept_detectors) < len(dem.detector_coordinates())
    results = reduction.dem.per_observable_fault_distances(6)
    assert [None if result is None else result.distance for result in results] == [6, 6]
