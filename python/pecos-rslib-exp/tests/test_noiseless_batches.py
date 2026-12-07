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
    assert _rows(exp.fault_catalog(circuit, noise)) == expected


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
        builder.sampling(exp.monte_carlo(1)).run()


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


def test_native_tick_enumerates_all_batch_attributes():
    circuit = _circuit()
    attributes = {
        "bool": True,
        "int": 7,
        "float": float("inf"),
        "string": "tag",
        "ints": [1, 2],
        "strings": ["x", "y"],
        "json": {"nested": [1, "x", None]},
    }
    for key, value in attributes.items():
        circuit.set_gate_meta(1, 0, key, value)
    assert circuit.get_tick(1).gate_attrs(0) == attributes | {"source": "x0"}


def test_bridge_rejects_attribute_access_without_enumeration():
    from types import SimpleNamespace

    source = _circuit()
    circuit = SimpleNamespace(
        num_ticks=source.num_ticks,
        get_tick=lambda index: SimpleNamespace(
            gate_batches=source.get_tick(index).gate_batches,
            get_gate_attr=source.get_tick(index).get_gate_attr,
        ),
        annotations=source.annotations,
    )
    with pytest.raises(ValueError, match="provide gate_attrs"):
        exp.fault_catalog(circuit)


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
