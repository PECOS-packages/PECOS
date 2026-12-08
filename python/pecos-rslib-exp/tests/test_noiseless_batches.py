"""Batch metadata survives the exp bridge and selects a compatible noise path."""

import pecos_rslib_exp as exp
import pytest
from pecos.quantum import TickCircuit


def _circuit():
    circuit = TickCircuit()
    prep = circuit.tick()
    prep.pz([0]).meta("source", "prep0")
    prep.pz([1]).meta("source", "prep1")
    circuit.tick().x([0]).meta("source", "x0").x([1]).meta("source", "x1")
    circuit.tick().mz([0])
    circuit.set_gate_meta(2, 0, "source", "meas0")
    circuit.tick().mz([1])
    circuit.set_gate_meta(3, 0, "source", "meas1")
    circuit.set_meta("detectors", '[{"id":0,"records":[-2]},{"id":1,"records":[-1]}]')
    circuit.set_meta("observables", '[{"id":0,"records":[-1]}]')
    circuit.set_meta("num_measurements", "2")
    return circuit


def _rows(catalog):
    return [
        (
            loc.tick,
            loc.gate_index,
            loc.gate_type,
            loc.qubits,
            loc.channel_probability,
            [
                (
                    f.kind,
                    str(f.pauli),
                    f.measurements,
                    f.detectors,
                    f.observables,
                    f.tracked_paulis,
                    f.conditional_probability,
                    f.absolute_probability,
                    f.channel_probability,
                )
                for f in loc.faults
            ],
        )
        for loc in catalog
    ]


@pytest.mark.parametrize(("tick", "kind"), [(0, "PZ"), (1, "X"), (2, "MZ")])
def test_fault_catalog_omits_only_marked_batch(tick, kind):
    circuit = _circuit()
    noise = exp.depolarizing().p1(0.12).p_prep(0.13).p_meas(0.14)
    baseline = exp.fault_catalog(circuit, noise)
    expected = _rows(loc for loc in baseline if not (loc.gate_type == kind and loc.qubits == [0]))
    assert len(expected) == len(baseline) - 1
    circuit.set_gate_meta(tick, 0, "noiseless", True)

    # Marked batches may split from unmarked batches; location numbers can change.
    def without_batch_index(rows):
        return [(row[0], *row[2:]) for row in rows]

    assert without_batch_index(_rows(exp.fault_catalog(circuit, noise))) == without_batch_index(expected)


@pytest.mark.parametrize(("tick", "rate"), [(0, "p_prep"), (1, "p1"), (2, "p_meas")])
def test_meas_sampling_suppresses_only_marked_batch(tick, rate):
    circuit = _circuit()
    circuit.set_gate_meta(tick, 0, "noiseless", True)
    noise = getattr(exp.depolarizing(), rate)(0.3)
    result = (
        exp.sim_neo(circuit).quantum(exp.meas_sampling()).noise(noise).sampling(exp.monte_carlo(1024)).seed(1618).run()
    )
    # X prepares both ideal outputs as one. Only q1 retains noisy sources.
    assert {row[0] for row in result} == {1}
    assert {row[1] for row in result} == {0, 1}


@pytest.mark.parametrize("backend", [exp.stabilizer, exp.statevec, exp.stab_mps, None])
def test_engine_backends_reject_original_marked_coordinates(backend):
    circuit = _circuit()
    # Empty ticks disappear during compaction; diagnostics must retain source coordinates.
    circuit.tick()
    circuit.tick().x([0]).meta("noiseless", True)
    builder = exp.sim_neo(circuit)
    builder = builder.quantum(backend()) if backend else builder.auto()
    with pytest.raises(ValueError, match=r"noiseless.*tick 5 gate 0.*engine noise models.*meas_sampling.*exemptions"):
        builder.noise(exp.depolarizing().p1(0.01)).sampling(exp.monte_carlo(1)).run()


@pytest.mark.parametrize("value", [1, "bad", [True]])
@pytest.mark.parametrize("consumer", ["catalog", "meas_sampling", "stabilizer"])
def test_exp_non_boolean_uses_source_tick_and_batch(value, consumer):
    circuit = _circuit()
    circuit.set_gate_meta(1, 1, "noiseless", value)
    with pytest.raises(ValueError, match=r"noiseless.*tick 1 gate 1.*must be a boolean"):
        _consume(circuit, consumer)


def _consume(circuit, consumer):
    if consumer == "catalog":
        return exp.fault_catalog(circuit)
    backend = exp.meas_sampling() if consumer == "meas_sampling" else exp.stabilizer()
    return exp.sim_neo(circuit).quantum(backend).noise(exp.depolarizing()).sampling(exp.monte_carlo(1)).run()


@pytest.mark.parametrize(("method", "angle"), [("auto", 0.1), ("coherent", 0.1), ("coherent", 0.0)])
def test_coherent_gate_list_path_rejects_marked_batches(method, angle):
    circuit = _circuit()
    circuit.set_gate_meta(1, 0, "noiseless", True)
    with pytest.raises(ValueError, match=r"noiseless.*tick 1 gate 0.*EEG gate-list"):
        (
            exp.sim_neo(circuit)
            .quantum(exp.meas_sampling(method))
            .noise(exp.depolarizing().idle_rz(angle))
            .sampling(exp.monte_carlo(1))
            .run()
        )


EEG_ANALYSES = [
    "perturbative_dem",
    "perturbative_dem_events",
    "eeg_summary",
    "eeg_event_diagnostics",
    "eeg_per_detector",
    "exact_detection_rates",
    "exact_pairwise_rates",
    "coherent_dem_exact",
    "coherent_dem_decomposed",
    "exact_correlation_table",
    "correlation_matching_dem",
    "compress_noise",
    "noise_characterization",
]


@pytest.mark.parametrize("entry", EEG_ANALYSES)
def test_eeg_analyses_reject_marked_batches(entry):
    circuit = _circuit()
    circuit.set_gate_meta(1, 1, "noiseless", True)
    message = r"noiseless.*tick 1 gate 1.*EEG analyses.*attribute-free gate lists.*per-batch"
    with pytest.raises(ValueError, match=message):
        getattr(exp, entry)(circuit, p1=0.01)


def test_eeg_validates_all_attributes_before_rejection_and_lowering():
    circuit = _circuit()
    circuit.set_gate_meta(0, 0, "noiseless", True)
    circuit.tick().t([2])
    circuit.tick().x([2]).meta("noiseless", "bad")
    with pytest.raises(ValueError, match=r"noiseless.*tick 5 gate 0.*must be a boolean.*bad"):
        exp.exact_correlation_table(circuit, p1=0.01)


def test_eeg_unmarked_circuit_still_works():
    circuit = _circuit()
    baseline = exp.exact_correlation_table(circuit, p1=0.01)
    assert baseline
    circuit.set_gate_meta(1, 1, "noiseless", False)
    assert exp.exact_correlation_table(circuit, p1=0.01) == baseline


class _BareTick:
    """Copy source commands, exposing no batch attributes (the parent rebuild)."""

    def __init__(self, tick):
        self.gates = tick.gate_batches()

    def gate_batches(self):
        return self.gates


class _WithoutAttributes:
    def __init__(self, circuit):
        self.ticks = [_BareTick(circuit.get_tick(i)) for i in range(circuit.num_ticks())]
        self.metadata = {k: circuit.get_meta(k) for k in ("detectors", "observables", "num_measurements")}
        self.source_annotations = circuit.annotations()

    def num_ticks(self):
        return len(self.ticks)

    def get_tick(self, index):
        return self.ticks[index]

    def get_meta(self, key):
        return self.metadata.get(key)

    def annotations(self):
        return self.source_annotations


def _labelled_measurements():
    circuit = TickCircuit()
    circuit.tick().pz([0, 1, 2])
    circuit.tick().x([1])
    tick = circuit.tick()
    for qubit, label in enumerate(["a", "b", "a"]):
        tick.mz([qubit])
        circuit.set_gate_meta(2, qubit, "label", label)
    circuit.set_meta("detectors", '[{"id":0,"records":[-3]},{"id":1,"records":[-2]},{"id":2,"records":[-1]}]')
    circuit.set_meta("observables", "[]")
    circuit.set_meta("num_measurements", "3")
    assert [list(g.qubits) for g in circuit.get_tick(2).gate_batches()] == [[0], [1], [2]]
    return circuit


def _sample(circuit, noise, shots=128):
    result = (
        exp.sim_neo(circuit).quantum(exp.meas_sampling()).noise(noise).sampling(exp.monte_carlo(shots)).seed(1618).run()
    )
    return [list(row) for row in result]


@pytest.mark.parametrize("marked", [False, True])
def test_interleaved_measurements_preserve_records_and_noise(marked):
    circuit = _labelled_measurements()
    engine = exp.sim_neo(circuit).quantum(exp.stabilizer()).sampling(exp.monte_carlo(3)).run()
    expected = [list(row) for row in engine]
    assert expected == [[0, 1, 0]] * 3
    noise = exp.depolarizing().p_meas(0.3)
    baseline = [loc for loc in exp.fault_catalog(circuit, noise) if loc.gate_type == "MZ"]
    assert [(loc.qubits, [f.measurements for f in loc.faults]) for loc in baseline] == [
        ([0], [[0]]),
        ([1], [[1]]),
        ([2], [[2]]),
    ]
    if marked:
        circuit.set_gate_meta(2, 0, "noiseless", True)
        circuit.set_gate_meta(2, 2, "noiseless", True)
    assert _sample(circuit, exp.depolarizing(), 3) == expected
    locations = [loc for loc in exp.fault_catalog(circuit, noise) if loc.gate_type == "MZ"]

    def rows(locs):
        return [row[2:] for row in _rows(locs)]

    assert rows(locations) == rows([baseline[1]] if marked else baseline)
    noisy = _sample(circuit, noise)
    if marked:
        assert all(row[0] == row[2] == 0 for row in noisy)
    else:
        assert {row[0] for row in noisy} == {0, 1}
        assert {row[2] for row in noisy} == {0, 1}
    assert {row[1] for row in noisy} == {0, 1}


def _legacy_rotation():
    import math

    from test_exposure import _boundary_circuit

    circuit = _boundary_circuit([[("PZ", [0, 1])], [("CRZ", [0, 1], [math.tau])], [("MZ", [0, 1])]])
    circuit.get_meta = {"detectors": "[]", "observables": "[]", "num_measurements": "2"}.get
    for tick in circuit.ticks:
        tick.get_gate_attr = lambda _batch, key: False if key == "noiseless" else "ignored"
    return circuit


@pytest.mark.parametrize("kind", ["surface", "measurements", "crz"])
def test_unmarked_rebuild_matches_attribute_stripped_parent(kind):
    if kind == "surface":
        from pecos.qec.surface import SurfacePatch
        from pecos.qec.surface.decode import _build_surface_tick_circuit_for_native_model

        circuit = _build_surface_tick_circuit_for_native_model(SurfacePatch.create(distance=3), 3, "Z")
    elif kind == "measurements":
        circuit = _labelled_measurements()
        circuit.set_gate_meta(2, 1, "noiseless", False)
    else:
        circuit = _legacy_rotation()
    stripped = _WithoutAttributes(circuit)
    noise = exp.depolarizing().p1(0.01).p2(0.02).p_meas(0.03).p_prep(0.04)
    assert exp.neo_fallback_native_gates(circuit) == exp.neo_fallback_native_gates(stripped)
    assert _rows(exp.fault_catalog(circuit, noise)) == _rows(exp.fault_catalog(stripped, noise))
    assert _sample(circuit, noise) == _sample(stripped, noise)


@pytest.mark.parametrize("same_tick", [False, True])
@pytest.mark.parametrize("kind", ["gate", "channel"])
@pytest.mark.parametrize("entry", ["sim_neo", "fault_catalog", "neo_fallback_native_gates"])
def test_rebuild_validates_attributes_before_lowering(same_tick, kind, entry):
    from types import SimpleNamespace

    circuit = TickCircuit()
    tick = circuit.tick()
    if kind == "gate":
        tick.px([0])
    else:
        tick.x_error(0.1, 0)
    later = tick if same_tick else circuit.tick()
    later.x([1]).meta("noiseless", "bad")
    if kind == "channel":
        # Native constructors forbid invalid payloads; expose a failing converter
        # at the Python boundary to verify validation precedes conversion.
        source = circuit

        def broken_payload():
            message = "invalid channel payload"
            raise ValueError(message)

        def get_tick(index):
            original = source.get_tick(index)
            gates = original.gate_batches()
            if index == 0:
                gate = gates[0]
                gates[0] = SimpleNamespace(
                    gate_type=gate.gate_type,
                    qubits=gate.qubits,
                    channel_mixed_pauli_terms=broken_payload,
                )
            return SimpleNamespace(gate_batches=lambda: gates, get_gate_attr=original.get_gate_attr)

        circuit = SimpleNamespace(num_ticks=source.num_ticks, get_tick=get_tick, annotations=source.annotations)
    tick_idx, batch = (0, 1) if same_tick else (1, 0)
    with pytest.raises(ValueError, match=rf"noiseless.*tick {tick_idx} gate {batch}.*boolean"):
        getattr(exp, entry)(circuit)


@pytest.mark.parametrize("backend", [exp.stabilizer, exp.statevec, exp.stab_mps])
def test_marked_ideal_engine_run_is_allowed(backend):
    circuit = _circuit()
    circuit.set_gate_meta(1, 0, "noiseless", True)
    result = exp.sim_neo(circuit).quantum(backend()).sampling(exp.monte_carlo(2)).run()
    assert [list(row) for row in result] == [[1, 1], [1, 1]]


def test_marked_path_enumeration_keeps_noise_validation():
    circuit = _circuit()
    circuit.set_gate_meta(1, 0, "noiseless", True)
    builder = exp.sim_neo(circuit).quantum(exp.stabilizer()).sampling(exp.path_enumeration(4))
    assert all(list(row) == [1, 1] for row in builder.run())
    with pytest.raises(ValueError, match=r"Path enumeration.*remove .noise"):
        builder.noise(exp.depolarizing()).run()


@pytest.mark.parametrize("backend", [exp.stabilizer, exp.statevec])
@pytest.mark.parametrize("mark_channel", [False, True])
def test_inline_execution_rejects_only_marked_channels(backend, mark_channel):
    circuit = TickCircuit()
    circuit.tick().pz([0]).meta("noiseless", True)
    circuit.tick().x_error(1.0, 0)
    circuit.tick().mz([0])

    def builder():
        return exp.sim_neo(circuit).quantum(backend()).sampling(exp.monte_carlo(2))

    if mark_channel:
        circuit.set_gate_meta(1, 0, "noiseless", True)
        with pytest.raises(ValueError, match=r"noiseless.*tick 1 gate 0.*inline-channel.*remove marked channel"):
            builder().run()
    else:
        assert [list(row) for row in builder().run()] == [[1], [1]]
    with pytest.raises(ValueError, match="do not also pass"):
        builder().noise(exp.depolarizing()).run()


def test_marked_dropped_metadata_is_not_counted():
    from test_exposure import _boundary_circuit

    circuit = _boundary_circuit([[("PZ", [0])], [("TrackedPauli", [0])], [("MZ", [0])]])
    circuit.get_tick(1).get_gate_attr = lambda _batch, key: True if key == "noiseless" else None
    result = exp.sim_neo(circuit).quantum(exp.stabilizer()).noise(exp.depolarizing()).sampling(exp.monte_carlo(2)).run()
    assert [list(row) for row in result] == [[0], [0]]


def test_marked_legacy_rotation_suppresses_all_lowered_sources():
    circuit = _legacy_rotation()
    circuit.get_tick(1).get_gate_attr = lambda _batch, key: True if key == "noiseless" else None
    noise = exp.depolarizing().p1(0.3).p2(0.3)
    catalog = exp.fault_catalog(circuit, noise)
    assert all(loc.gate_type in ("PZ", "MZ") for loc in catalog)
    assert _sample(circuit, noise, 32) == [[0, 0]] * 32
