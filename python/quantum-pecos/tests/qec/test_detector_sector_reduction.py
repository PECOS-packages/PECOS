# Copyright 2026 The PECOS Developers
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the
# License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied. See the License for the specific language governing permissions and
# limitations under the License.

"""Checked detector projections preserve distance and lift logical witnesses."""

import pytest
from pecos.qec import DetectorErrorModel, DetectorSectorReduction
from pecos.qec.surface import build_memory_circuit


def tiny(effects):
    return DetectorErrorModel.from_independent_mechanisms(
        [(0.01, d, o) for d, o in effects],
        num_detectors=max((d for ds, _ in effects for d in ds), default=-1) + 1,
        num_observables=1,
    )


def example_a():
    return tiny([([0, 9], []), ([1, 5], []), ([5], []), ([5], [0]), ([9], [])])


def assert_logical(dem, witness):
    detectors, observables = set(), set()
    mechanisms = dem.independent_mechanisms()
    for i in witness.mechanism_indices:
        _, ds, obs = mechanisms[i]
        for d in ds:
            detectors.symmetric_difference_update([d])
        for o in obs:
            observables.symmetric_difference_update([o])
    assert not detectors
    assert observables
    assert witness.distance == len(witness.mechanism_indices)


@pytest.fixture(scope="module")
def surface_circuit():
    return build_memory_circuit(distance=3, rounds=3, basis="Z")


@pytest.fixture(scope="module")
def surface_dem(surface_circuit):
    return DetectorErrorModel.from_circuit(
        surface_circuit,
        p1=0.001,
        p2=0.001,
        p_meas=0.001,
        p_prep=0.001,
    )


def test_surface_memory(surface_dem):
    dem = surface_dem
    assert {label for _, label in dem.detector_fault_sectors()} == {"X", "Z"}
    with pytest.raises(ValueError, match=r"found [1-9][0-9]* hyperedge mechanism\(s\)"):
        dem.graphlike_fault_distance()
    reduction = dem.detector_sector_reduction(fault_sector="Z")
    assert isinstance(reduction, DetectorSectorReduction)
    assert reduction.dem is reduction.dem
    full = dem.connected_cluster_fault_distance(4)
    reduced = reduction.dem.connected_cluster_fault_distance(4)
    graphlike = reduction.dem.graphlike_fault_distance()
    assert full.distance == reduced.distance == graphlike.distance == 3
    assert dem.connected_cluster_fault_distance(2) is None
    assert reduction.dem.connected_cluster_fault_distance(2) is None
    lifted = reduction.lift(reduced)
    assert lifted.distance == 3
    assert_logical(dem, lifted)


def test_x_sector_refused(surface_dem):
    with pytest.raises(ValueError, match="is not an exact reduction"):
        surface_dem.detector_sector_reduction(fault_sector="X")


def test_keyword_handling(surface_dem):
    for kwargs in [{}, {"keep_detectors": [], "fault_sector": "Z"}]:
        with pytest.raises(ValueError, match=r"keep_detectors.*fault_sector"):
            surface_dem.detector_sector_reduction(**kwargs)
    with pytest.raises(ValueError, match='"Q"'):
        surface_dem.detector_sector_reduction(fault_sector="Q")
    dem = tiny([([1], [0]), ([1], []), ([], [0])])
    reduction = dem.detector_sector_reduction(keep_detectors=[])
    assert reduction.kept_detectors == []
    assert reduction.dem.connected_cluster_fault_distance(2).distance == 1


def test_tiny_distance_and_lift():
    dem = example_a()
    reduction = dem.detector_sector_reduction(keep_detectors=[9, 5, 9])
    assert reduction.kept_detectors == [5, 9]
    full = dem.connected_cluster_fault_distance(3)
    reduced = reduction.dem.connected_cluster_fault_distance(3)
    assert full.distance == reduced.distance == 2
    assert reduced.mechanism_indices == [0, 1]
    lifted = reduction.lift(reduced)
    expected = [i for i, (_, ds, obs) in enumerate(dem.independent_mechanisms()) if ds == [5] and obs in ([], [0])]
    assert lifted.mechanism_indices == expected
    assert_logical(dem, lifted)
    # Full order puts D5 and D5 L0 at indices 2 and 3; index 3 is out of range.
    assert full.mechanism_indices == expected
    assert max(full.mechanism_indices) >= len(reduction.dem.independent_mechanisms())
    with pytest.raises(ValueError, match="different DEM"):
        reduction.lift(full)
    with pytest.raises(TypeError):
        reduction.lift(None)


def test_tiny_refusal_and_unknown_detector():
    dem = tiny([([0, 1], [0]), ([0], []), ([1], [])])
    with pytest.raises(ValueError, match="is not an exact reduction"):
        dem.detector_sector_reduction(keep_detectors=[0])
    with pytest.raises(ValueError, match="unknown detector 10"):
        dem.detector_sector_reduction(keep_detectors=[10])
    with pytest.raises(OverflowError):
        dem.detector_sector_reduction(keep_detectors=[-1])


def test_circuit_derived_sector(surface_circuit, surface_dem):
    """Tick and DAG derivations keep the same exact sector with distance three."""
    reduction = surface_dem.detector_sector_reduction(circuit=surface_circuit)
    assert len(reduction.kept_detectors) < len(surface_dem.detector_coordinates())
    assert reduction.dem.connected_cluster_fault_distance(4).distance == 3
    dag_reduction = surface_dem.detector_sector_reduction(circuit=surface_circuit.to_dag_circuit())
    assert dag_reduction.kept_detectors == reduction.kept_detectors


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"keep_detectors": [], "fault_sector": "Z"},
        {"keep_detectors": [], "circuit": 42},
        {"fault_sector": "Z", "circuit": 42},
        {"keep_detectors": [], "fault_sector": "Z", "circuit": 42},
    ],
)
def test_three_keyword_exclusivity(surface_dem, kwargs):
    """Exclusivity errors precede circuit type validation."""
    with pytest.raises(ValueError, match=r"keep_detectors.*fault_sector.*circuit"):
        surface_dem.detector_sector_reduction(**kwargs)


def test_circuit_type(surface_dem):
    """Circuit selection requires a TickCircuit or DagCircuit."""
    with pytest.raises(TypeError, match=r"DagCircuit.*TickCircuit"):
        surface_dem.detector_sector_reduction(circuit=42)


def test_circuit_detector_ids_must_match(surface_dem):
    """A different circuit's detector partition is rejected before selection."""
    other = build_memory_circuit(distance=3, rounds=2, basis="Z")
    with pytest.raises(ValueError, match="circuit's detector ids do not match this DEM's"):
        surface_dem.detector_sector_reduction(circuit=other)
