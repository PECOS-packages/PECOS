# Copyright 2026 The PECOS Developers
# Licensed under the Apache License, Version 2.0

"""Logical gate distance bounds under uniform p1=p2=p_meas=p_prep=0.001."""

from time import perf_counter

import pytest
import stim
from pecos.qec import DetectorErrorModel, discover_detectors
from pecos.qec.circuit_steps import CircuitStep, OpType
from pecos.qec.helix import (
    HelixAllocation,
    c4_helix_code,
    helix_result_refs,
    logic_circuit,
    logic_conjugates,
    logical_gate_steps,
    lower_steps,
    memory_conjugates,
    set_discovered_metadata,
    syndrome_round_gadgets,
)
from pecos.qec.helix.gadgets import memory_gadgets
from pecos.qec.surface.circuit_builder import tick_circuit_to_stim

from qec.helix.test_memory_distance import PINNED_WITNESS_SET_SIZE, UNIFORM_NOISE


def _witness(circuit, expected, label, max_set_size=6):
    start = perf_counter()
    witness = circuit.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=max_set_size,
        dont_explore_edges_with_degree_above=6,
        dont_explore_edges_increasing_symptom_degree=False,
        canonicalize_circuit_errors=True,
    )
    print(f"{label}: stim weight={len(witness)}, {perf_counter() - start:.3f}s", flush=True)
    assert len(witness) == expected, str(witness)


def _cluster(circuit, distance, label):
    """PECOS connected-cluster search proves `distance` exactly for both observables."""
    dem = DetectorErrorModel.from_circuit(circuit, **UNIFORM_NOISE)
    start = perf_counter()
    distances = dem.per_observable_fault_distances(distance)
    values = [None if result is None else result.distance for result in distances]
    print(f"{label}: cluster max_weight={distance}: {values}, {perf_counter() - start:.3f}s", flush=True)
    assert values == [distance, distance], str(distances)


def test_logic_gate_fault_exact_six():
    """With noise on the S0S1 gate only (other ticks noiseless), PECOS proves distance six."""
    prefix = memory_gadgets("X", 1)[0][1] + [step for _, steps in syndrome_round_gadgets("a") for step in steps]
    through_gate = [*prefix, CircuitStep(OpType.TICK), *logical_gate_steps("S0S1")]
    b0 = lower_steps(prefix, HelixAllocation.NUM_SLOTS).tick_circuit.num_ticks()
    b1 = lower_steps(through_gate, HelixAllocation.NUM_SLOTS).tick_circuit.num_ticks()
    assert (b0, b1) == (16, 24)
    steps = [*through_gate, CircuitStep(OpType.TICK)]
    steps.extend(step for _, gadget in syndrome_round_gadgets("b") for step in gadget)
    for slot in range(20):
        steps.extend(
            [
                CircuitStep(OpType.SZDG, [slot]),
                CircuitStep(OpType.H, [slot]),
                CircuitStep(OpType.MEASURE, [slot], f"data:{slot}"),
            ],
        )
    circuit = lower_steps(steps, HelixAllocation.NUM_SLOTS).tick_circuit
    code = c4_helix_code()
    x_support = {q for q in range(20) if (code.logical_x[0][q] != "I") != (code.logical_x[1][q] != "I")}
    z_support = {q for q in range(20) if (code.logical_z[0][q] != "I") != (code.logical_z[1][q] != "I")}
    assert x_support == z_support
    records = {ref: record for record, ref in enumerate(helix_result_refs(circuit))}
    observables = [[records[(f"data:{q}", 0)] for q in sorted(x_support)]]
    found = discover_detectors(circuit, observables, memory_conjugates("X")[:1])
    set_discovered_metadata(circuit, found)
    baseline = DetectorErrorModel.from_circuit(circuit, **UNIFORM_NOISE)
    for tick in range(circuit.num_ticks()):
        if not b0 <= tick < b1:
            for batch_index in range(len(circuit.get_tick(tick))):
                circuit.set_gate_meta(tick, batch_index, "noiseless", True)
    dem = DetectorErrorModel.from_circuit(circuit, **UNIFORM_NOISE)
    assert len(dem.contribution_effect_summaries()) < len(baseline.contribution_effect_summaries())
    start = perf_counter()
    distances = dem.per_observable_fault_distances(6)
    values = [None if result is None else result.distance for result in distances]
    print(f"gate only: cluster max_weight=6: {values}, {perf_counter() - start:.3f}s", flush=True)
    assert values == [6], str(distances)
    _witness(stim.Circuit(tick_circuit_to_stim(circuit, **UNIFORM_NOISE)), 6, "gate only")


@pytest.mark.slow
def test_logic_full_noise_z_exact_six():
    """For prepare, round, S0S1, round, S0S1, round, Z readout: exactly six.

    PECOS proves the distance and stim's weight-six witness cross-checks it, so both a drop
    to five and a rise fail this test.
    """
    circuit = logic_circuit("Z", ("S0S1", "S0S1"))
    _cluster(circuit, 6, "full-noise Z")
    _witness(
        stim.Circuit(tick_circuit_to_stim(circuit, **UNIFORM_NOISE)),
        6,
        "full-noise Z",
        PINNED_WITNESS_SET_SIZE,
    )


def test_logic_full_noise_x_floor():
    """Exact distance four is the owner-accepted full-noise X floor of 2026-10-29.

    This circuit has prepare, round, S0S1, round, S0S1, round, and X readout.
    The floor comes from the X-basis boundaries: X preparation gives the first
    round's Z checks no reference and X readout gives no final Z values, so X
    errors next to a boundary go undetected and S0S1 turns them into Z errors.
    It stays four with both gates noiseless; six holds with gate faults only
    (test_logic_gate_fault_exact_six). Both a drop to three and a rise fail
    this test.
    """
    circuit = logic_circuit("X", ("S0S1", "S0S1"))
    _cluster(circuit, 4, "full-noise X")
    _witness(stim.Circuit(tick_circuit_to_stim(circuit, **UNIFORM_NOISE)), 4, "full-noise X")


@pytest.mark.slow
def test_logic_full_noise_x_padded_exact_five():
    """Three rounds before the first S0S1 and two after the last give exactly five.

    Padding moves both X boundaries two Z-check rounds away from the gates.
    Five is also the most an S0S1 inside a circuit reaches: four faults in the
    two rounds before it and one in its CZ flags stay undetectable with the
    gate moved two rounds deeper and four rounds after it. Both a drop to four
    and a rise fail this test.
    """
    tokens = ("S0S1", "S0S1")
    memory = memory_gadgets("X", 3)
    steps = [step for _, gadget in memory[:-1] for step in gadget]
    for variant in "ba":
        steps.extend(logical_gate_steps("S0S1"))
        steps.extend(step for _, gadget in syndrome_round_gadgets(variant) for step in gadget)
    steps.extend(step for _, gadget in syndrome_round_gadgets("b") for step in gadget)
    steps.extend(memory[-1][1])
    circuit = lower_steps(steps, HelixAllocation.NUM_SLOTS).tick_circuit
    records = {ref: record for record, ref in enumerate(helix_result_refs(circuit))}
    observables = [
        [records[(f"data:{q}", 0)] for q, axis in enumerate(row) if axis != "I"] for row in c4_helix_code().logical_x
    ]
    set_discovered_metadata(circuit, discover_detectors(circuit, observables, logic_conjugates("X", tokens)))
    _cluster(circuit, 5, "padded full-noise X")
    _witness(
        stim.Circuit(tick_circuit_to_stim(circuit, **UNIFORM_NOISE)),
        5,
        "padded full-noise X",
        PINNED_WITNESS_SET_SIZE,
    )
