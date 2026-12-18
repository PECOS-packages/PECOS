# Copyright 2026 The PECOS Developers
# Licensed under the Apache License, Version 2.0

"""Tests for analysis helpers with DEM-backed sampling backends."""

import pytest
from pecos.qec.analysis import empirical_correlation_table, fit_dem_from_simulation
from pecos.qec.surface import SurfacePatch
from pecos.qec.surface.decode import _build_surface_tick_circuit_for_native_model
from pecos_rslib_exp import depolarizing


@pytest.fixture
def d3_circuit_and_noise():
    patch = SurfacePatch.create(distance=3)
    tc = _build_surface_tick_circuit_for_native_model(patch, 6, "Z", circuit_source="abstract")
    noise = depolarizing().p1(0.005).p2(0.005).p_meas(0.005).p_prep(0.005)
    return tc, noise


class TestEmpiricalCorrelationTable:
    def test_meas_sampling_returns_nonempty(self, d3_circuit_and_noise):
        tc, noise = d3_circuit_and_noise
        table = empirical_correlation_table(
            tc,
            noise,
            shots=5000,
            max_order=1,
            backend="meas_sampling",
            seed=42,
        )
        assert len(table) > 0, "Should return at least one rate entry"

    def test_meas_sampling_label_shape(self, d3_circuit_and_noise):
        tc, noise = d3_circuit_and_noise
        table = empirical_correlation_table(
            tc,
            noise,
            shots=5000,
            max_order=1,
            backend="meas_sampling",
            seed=42,
        )
        # Each entry is (detector_indices_tuple, probability)
        for indices, prob in table:
            assert isinstance(indices, tuple)
            assert len(indices) >= 1
            assert isinstance(prob, float)
            assert 0.0 <= prob <= 1.0

    def test_meas_sampling_rates_close_to_stabilizer(self, d3_circuit_and_noise):
        tc, noise = d3_circuit_and_noise
        shots = 20000

        meas_table = empirical_correlation_table(
            tc,
            noise,
            shots=shots,
            max_order=1,
            backend="meas_sampling",
            seed=42,
        )
        stab_table = empirical_correlation_table(
            tc,
            noise,
            shots=shots,
            max_order=1,
            backend="stabilizer",
            seed=42,
        )

        # Both should have the same entries (same detectors)
        meas_dict = dict(meas_table)
        stab_dict = dict(stab_table)

        assert set(meas_dict.keys()) == set(stab_dict.keys()), "Same detector indices should appear in both"

        # Rates should be statistically close (within 20% relative for active detectors)
        close_count = 0
        active_count = 0
        for key, d in meas_dict.items():
            s = stab_dict[key]
            if s > 0.005:
                active_count += 1
                if abs(d - s) / s < 0.20:
                    close_count += 1

        assert active_count > 0, "Should have active detectors"
        assert close_count >= active_count * 0.8, f"Only {close_count}/{active_count} rates within 20% of stabilizer"


class TestFitDemFromSimulation:
    def test_meas_sampling_returns_dem_string(self, d3_circuit_and_noise):
        tc, noise = d3_circuit_and_noise
        dem_str = fit_dem_from_simulation(
            tc,
            noise,
            shots=10000,
            backend="meas_sampling",
            seed=42,
        )
        assert isinstance(dem_str, str)
        assert "error(" in dem_str, "DEM string should contain error(...) lines"

    def test_meas_sampling_has_multiple_mechanisms(self, d3_circuit_and_noise):
        tc, noise = d3_circuit_and_noise
        dem_str = fit_dem_from_simulation(
            tc,
            noise,
            shots=10000,
            backend="meas_sampling",
            seed=42,
        )
        error_lines = [line for line in dem_str.strip().split("\n") if line.strip().startswith("error(")]
        assert len(error_lines) > 10, f"Expected many mechanisms, got {len(error_lines)}"


class TestInvalidBackend:
    def test_empirical_correlation_table_rejects_unknown(self, d3_circuit_and_noise):
        tc, noise = d3_circuit_and_noise
        with pytest.raises(ValueError, match=r"Unknown backend.*'bogus'"):
            empirical_correlation_table(tc, noise, shots=10, backend="bogus")

    def test_fit_dem_from_simulation_rejects_unknown(self, d3_circuit_and_noise):
        tc, noise = d3_circuit_and_noise
        with pytest.raises(ValueError, match=r"Unknown backend.*'nope'"):
            fit_dem_from_simulation(tc, noise, shots=10, backend="nope")


def test_empirical_absolute_records_keep_declared_ids():
    """An explicit zero reference turns the measured one at position zero into a flip labeled by id."""
    from pecos_rslib.quantum import TickCircuit

    tc = TickCircuit()
    tc.tick().pz([0])
    tc.tick().x([0])
    tc.tick().mz_with_ids([0], [17])
    tc.set_meta("detectors", '[{"id":5,"records":[0]}]')
    tc.set_meta("observables", '[{"id":3,"records":[0],"reference":0}]')
    tc.set_meta("num_measurements", "1")
    assert empirical_correlation_table(tc, depolarizing(), shots=4) == [
        (("D5",), 1.0),
        (("D5", "L3"), 1.0),
        (("L3",), 1.0),
    ]


def test_fit_empirical_marginals_use_positions_and_ids(monkeypatch):
    """Sparse, unordered detector ids index the fitter's dense marginal vector."""
    import pecos_rslib.qec as qec
    from pecos_rslib.quantum import TickCircuit

    tc = TickCircuit()
    tc.tick().pz([0, 1])
    tc.tick().x([1])
    tc.tick().mz_with_ids([0, 1], [17, 9])
    tc.set_meta("detectors", '[{"id":5,"records":[1]},{"id":2,"records":[0]}]')
    tc.set_meta("observables", "[]")
    tc.set_meta("num_measurements", "2")
    marginals_seen = []

    def capture_marginals(mechanisms, marginals):
        marginals_seen.append(marginals)
        return mechanisms, []

    monkeypatch.setattr(qec, "fit_dem_to_marginals", capture_marginals)
    fit_dem_from_simulation(tc, depolarizing(), shots=4)
    assert marginals_seen == [[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]


def _noiseless_memory(value):
    from pecos.quantum import TickCircuit

    circuit = TickCircuit()
    circuit.tick().pz([0, 1])
    circuit.tick().x([0]).meta("noiseless", value).x([1])
    circuit.tick().x([0]).meta("noiseless", value).x([1])
    circuit.tick().mz([0, 1])
    circuit.set_meta("detectors", '[{"id":0,"records":[-2]},{"id":1,"records":[-1]}]')
    circuit.set_meta("observables", '[{"id":0,"records":[-1]}]')
    circuit.set_meta("num_measurements", "2")
    return circuit


@pytest.mark.parametrize("backend", ["stabilizer", "statevec"])
def test_fit_rejects_engine_data_for_marked_structure(backend):
    with pytest.raises(ValueError, match=r"noiseless.*tick 1 gate 0.*engine noise models"):
        fit_dem_from_simulation(_noiseless_memory(True), depolarizing().p1(0.2), 32, backend=backend)


def test_fit_meas_sampling_retains_only_unmarked_data():
    import stim

    fitted = fit_dem_from_simulation(
        _noiseless_memory(True),
        depolarizing().p1(0.2),
        2048,
        backend="meas_sampling",
    )
    # The marked X on q0 owns no noise; the unmarked q1 still has positive mass.
    assert "D1" in fitted
    active = [
        instruction
        for instruction in stim.DetectorErrorModel(fitted)
        if instruction.type == "error" and instruction.args_copy()[0] > 0
    ]
    assert active
    assert all("D0" not in [str(target) for target in instruction.targets_copy()] for instruction in active)


@pytest.mark.parametrize("entry", ["fit", "adaptive"])
@pytest.mark.parametrize("idle_rz", [0.0, 0.1])
def test_analysis_validates_tick_attributes_before_dag(entry, idle_rz):
    from pecos.qec.analysis import build_adaptive_dem

    circuit = _noiseless_memory("bad")
    # A structural constructor would report this unsupported gate first.
    circuit.tick().t([0])
    if entry == "fit":
        with pytest.raises(ValueError, match=r"noiseless.*tick 1 gate 0.*boolean"):
            fit_dem_from_simulation(circuit, depolarizing(), 1, backend="meas_sampling")
    else:
        with pytest.raises(ValueError, match=r"noiseless.*tick 1 gate 0.*boolean"):
            build_adaptive_dem(circuit, {"idle_rz": idle_rz})


@pytest.mark.parametrize("idle_rz", [0.0, 0.1])
def test_adaptive_rejects_noiseless_blind_eeg_targets(idle_rz, monkeypatch):
    import pecos_rslib_exp as exp
    from pecos.qec.analysis import build_adaptive_dem

    def forbidden(*_args, **_kwargs):
        pytest.fail("build_adaptive_dem must reject before calling EEG")

    monkeypatch.setattr(exp, "exact_correlation_table", forbidden)
    monkeypatch.setattr(exp, "noise_characterization", forbidden)
    with pytest.raises(ValueError, match=r"noiseless.*tick 1 gate 0.*build_adaptive_dem.*EEG"):
        build_adaptive_dem(_noiseless_memory(True), {"p1": 0.2, "idle_rz": idle_rz})
