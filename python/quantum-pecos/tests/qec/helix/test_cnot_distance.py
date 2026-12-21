# Copyright 2026 The PECOS Developers
# Licensed under the Apache License, Version 2.0

"""Two-block CNOT distance bounds under uniform p1=p2=p_meas=p_prep=0.001.

Prepare, one round, transversal CNOT, one round, readout; no TICK barriers.
The post-merge slow lane pins d = 6 for ZZ, XX and ZX.
"""

from time import perf_counter

import pytest
import stim
from pecos.qec import DetectorErrorModel
from pecos.qec.helix import cnot_circuit
from pecos.qec.surface.circuit_builder import tick_circuit_to_stim

from qec.helix.test_cnot import PAIRS
from qec.helix.test_memory_distance import PINNED_WITNESS_SET_SIZE, UNIFORM_NOISE


def _cluster(pair: str, max_weight: int, distance: int | None) -> None:
    """PECOS connected-cluster search: `distance` per observable, or None for none through `max_weight`."""
    dem = DetectorErrorModel.from_circuit(cnot_circuit(*pair), **UNIFORM_NOISE)
    start = perf_counter()
    distances = dem.per_observable_fault_distances(max_weight)
    values = [None if result is None else result.distance for result in distances]
    print(f"CNOT {pair}: cluster max_weight={max_weight}: {values}, {perf_counter() - start:.3f}s", flush=True)
    assert values == [distance] * 4, str(distances)


@pytest.mark.parametrize("pair", PAIRS)
def test_cluster_weight_three(pair: str) -> None:
    """Exhaust weight three in the default lane; the slow lane pins d = 6."""
    _cluster(pair, 3, None)


@pytest.mark.slow
@pytest.mark.parametrize("pair", PAIRS)
def test_stim_weight_six(pair: str) -> None:
    """Stim's weight-six witness cross-checks the d = 6 that PECOS proves."""
    circuit = stim.Circuit(tick_circuit_to_stim(cnot_circuit(*pair), **UNIFORM_NOISE))
    start = perf_counter()
    witness = circuit.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=PINNED_WITNESS_SET_SIZE,
        dont_explore_edges_with_degree_above=6,
        dont_explore_edges_increasing_symptom_degree=False,
        canonicalize_circuit_errors=True,
    )
    print(f"CNOT {pair}: stim weight={len(witness)}, {perf_counter() - start:.3f}s", flush=True)
    assert len(witness) == 6, str(witness)


@pytest.mark.slow
@pytest.mark.parametrize("pair", PAIRS)
def test_cluster_exact_six(pair: str) -> None:
    """PECOS proves d = 6 for all four observables."""
    _cluster(pair, 6, 6)


@pytest.mark.parametrize("pair", PAIRS)
def test_derived_sector_distance(pair: str) -> None:
    """Exact sectors prove ZZ/XX distance six and refuse mixed-sector ZX observables."""
    tc = cnot_circuit(*pair)
    dem = DetectorErrorModel.from_circuit(tc, **UNIFORM_NOISE)
    if pair == "ZX":
        with pytest.raises(ValueError, match="no exact detector sector among"):
            dem.detector_sector_reduction(circuit=tc)
    else:
        reduction = dem.detector_sector_reduction(circuit=tc)
        assert len(reduction.kept_detectors) < len(dem.detector_coordinates())
        results = reduction.dem.per_observable_fault_distances(6)
        assert [None if result is None else result.distance for result in results] == [6, 6, 6, 6]
