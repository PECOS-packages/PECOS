# Copyright 2026 The PECOS Developers
# Licensed under the Apache License, Version 2.0

"""Caller input errors retain their category across decoder entry points."""

import sys

import pytest
from pecos_rslib import TickCircuit
from pecos_rslib.decoders import (
    CheckMatrix,
    DemAwareDecoder,
    FusionBlossomDecoder,
    PyMatchingDecoder,
    bp_osd,
    pymatching,
    tesseract,
    tesseract_trellis,
)
from pecos_rslib.qec import (
    DemSampler,
    DetectorErrorModel,
    LogicalAlgorithmDecoder,
    LogicalCircuitDecoder,
    LogicalSubgraphDecoder,
    SampleBatch,
    WindowedLogicalSubgraphDecoder,
)

pytest_plugins = ("pytester",)

DEM = "error(0.1) D0 L0\ndetector D1"


@pytest.mark.parametrize(
    ("spec", "message"),
    [(bp_osd(max_iter=2**31), "max_iter"), (bp_osd(error_rate=0.0), "no uncertain error mechanism")],
)
def test_spec_build_input_error(spec, message):
    with pytest.raises(ValueError, match=message):
        SampleBatch([[0, 0]], [0]).decode(DEM, spec, workers=1)


@pytest.mark.parametrize("workers", [1, 2])
def test_batch_dead_detector(workers):
    with pytest.raises(ValueError, match="shot 0:.*detector 1 fired"):
        SampleBatch([[0, 1]], [0]).decode(DEM, bp_osd(), workers=workers)


@pytest.mark.parametrize("workers", [1, 2])
def test_sampler_dead_detector(workers):
    sampler = DemSampler.from_dem_string("error(1) D1\nerror(0.1) D0 L0")
    with pytest.raises(ValueError, match="shot 0:.*detector 1 fired"):
        sampler.decode(DEM, 4, bp_osd(), seed=1, workers=workers)


def test_logical_dead_detector():
    decoder = LogicalSubgraphDecoder.from_membership("error(0.1) D1 L0", [[0, 1]], "bp_osd")
    with pytest.raises(ValueError, match="detector 0 fired"):
        decoder.decode(bytes([1, 0]))


def test_structured_wrong_length():
    circuit = TickCircuit()
    circuit.tick().pz([0])
    circuit.tick().mz([0])
    circuit.add_detector([-1], detector_id=2)
    dem = DetectorErrorModel.from_circuit(circuit, p1=0, p2=0, p_meas=0.1, p_prep=0)
    decoder = dem.build_decoder(bp_osd())
    with pytest.raises(ValueError, match="expected 3, got 1"):
        decoder.decode_syndrome([0])


@pytest.mark.parametrize("rate", [0.1, 0.0, 1.0, float("nan"), float("inf")])
def test_union_find_rejects_prior(rate):
    with pytest.raises(ValueError, match="error_rate.*no priors"):
        DemAwareDecoder.from_dem(DEM, "union_find", error_rate=rate)


def test_logical_decode_count_dead_detector():
    decoder = LogicalSubgraphDecoder.from_membership("error(0.1) D1 L0", [[0, 1]], "bp_osd")
    with pytest.raises(ValueError, match="detector 0 fired"):
        decoder.decode_count(SampleBatch([[1, 0]], [0]))


def test_logical_constructor_preserves_inner_parse_error():
    with pytest.raises(ValueError, match="Unsupported decoder_type"):
        LogicalSubgraphDecoder.from_membership(DEM, [[0]], "unknown_decoder")


def test_comparison_build_input_error():
    with pytest.raises(ValueError, match="no uncertain error mechanism"):
        SampleBatch([[0]], [0]).compare_decoders("error(0) D0 L0", "bp_osd", "bp_osd")


@pytest.mark.parametrize("width", [1, 3])
def test_comparison_rejects_detector_count_mismatch(width):
    # DEM has two detectors. Without the run-level check every shot would be
    # counted as a decode error on both sides instead of raising.
    with pytest.raises(ValueError, match=f"SampleBatch has {width} detectors, but the DUT decoder model has 2"):
        SampleBatch([[0] * width], [0]).compare_decoders(DEM, "pecos_uf", "bp_osd")


def test_comparison_counts_dead_detector_errors():
    result = SampleBatch([[0, 1]], [0]).compare_decoders(DEM, "bp_osd", "bp_osd")
    assert result.dut_error_reference_error == 1


@pytest.mark.parametrize(
    ("spec", "length"),
    [
        pytest.param(pymatching(correlated=False), 1, id="pymatching-short"),
        pytest.param(pymatching(correlated=False), 4, id="pymatching-long"),
        pytest.param(tesseract(), 1, id="tesseract-short"),
        pytest.param(tesseract(), 4, id="tesseract-long"),
        pytest.param(tesseract_trellis(), 1, id="tesseract-trellis-short"),
        pytest.param(tesseract_trellis(), 4, id="tesseract-trellis-long"),
    ],
)
def test_structured_backend_wrong_length(spec, length):
    circuit = TickCircuit()
    circuit.tick().pz([0])
    circuit.tick().mz([0])
    circuit.add_detector([-1], detector_id=2)
    dem = DetectorErrorModel.from_circuit(circuit, p1=0, p2=0, p_meas=0.1, p_prep=0)
    decoder = dem.build_decoder(spec)
    with pytest.raises(ValueError, match=f"expected 3, got {length}"):
        decoder.decode_syndrome([0] * length)


def test_spec_tesseract_rejects_wide_observables():
    with pytest.raises(ValueError, match="at most 64"):
        SampleBatch([[0]], [0]).decode("error(0.1) D0 L64", tesseract(), workers=1)


@pytest.mark.parametrize("length", [1, 4])
@pytest.mark.parametrize(
    "family",
    [
        "pymatching",
        "tesseract",
        "tesseract_trellis",
        "k_mwpm",
        "astar",
        "astar_full",
        "fusion_blossom",
        "perturbed_fb_corr",
        "bp_osd",
        "bp_lsd",
        "belief_find",
        "union_find",
        "relay_bp",
        "min_sum_bp",
        "pecos_uf",
        "belief_matching",
        "windowed:step=5,buf=5,inner=pecos_uf",
        "mwpf",
        "perturbed",
        "beamsearch",
        "ensemble:pecos_uf,bp_osd",
    ],
)
def test_all_spec_families_reject_wrong_length(family, length):
    from pecos_rslib.decoders import DecoderSpec

    circuit = TickCircuit()
    circuit.tick().pz([0, 1, 2])
    circuit.tick().mz([0, 1, 2])
    for detector in range(3):
        circuit.add_detector([detector - 3], coords=[detector, 0, 0], detector_id=detector, fault_sector="Z")
    dem = DetectorErrorModel.from_circuit(circuit, p1=0, p2=0, p_meas=0.1, p_prep=0)
    decoder = dem.build_decoder(DecoderSpec.parse(family))
    with pytest.raises(ValueError, match=f"expected 3, got {length}"):
        decoder.decode_syndrome([0] * length)


@pytest.mark.parametrize("family", ["tesseract", "tesseract_trellis", "bp_osd", "mwpf"])
def test_logical_subdem_preserves_unconnected_detector(family):
    decoder = LogicalSubgraphDecoder.from_membership("error(0.1) D1 L0", [[1, 0]], family)
    assert decoder.decode(bytes([0, 0])) == 0
    assert decoder.decode(bytes([0, 1])) == 1


@pytest.mark.parametrize(("x_length", "z_length"), [(0, 2), (2, 2), (1, 1), (1, 3)])
@pytest.mark.parametrize("batch", [False, True])
def test_css_wrong_lengths(x_length, z_length, batch):
    from pecos_rslib.qec import CssUfDecoder

    decoder = CssUfDecoder("error(0.1) D0 L0", "error(0.1) D0 L0\ndetector D1")
    if batch:
        message = "Invalid input dimensions" if x_length == 1 else f"x_num_detectors is {x_length}"
        with pytest.raises(ValueError, match=message):
            decoder.decode_count_batch([[0] * (x_length + z_length)], [0], x_length)
    else:
        with pytest.raises(ValueError, match="Invalid input dimensions"):
            decoder.decode_css(bytes(x_length), bytes(z_length))


def test_css_batch_does_not_ignore_unpaired_syndromes():
    from pecos_rslib.qec import CssUfDecoder

    decoder = CssUfDecoder("error(0.1) D0 L0", "error(0.1) D0 L0")
    with pytest.raises(ValueError, match="true_obs_masks has 1 entries, but syndromes has 2"):
        decoder.decode_count_batch([[0, 0], [0]], [0], 1)


def test_css_empty_batch_still_validates_split():
    from pecos_rslib.qec import CssUfDecoder

    decoder = CssUfDecoder("error(0.1) D0 L0", "error(0.1) D0 L0")
    with pytest.raises(ValueError, match="x_num_detectors is 0, but the decoder's X DEM has 1 detectors"):
        decoder.decode_count_batch([], [], 0)


@pytest.mark.parametrize(("x_length", "z_length"), [(0, 2), (2, 2), (1, 1), (1, 3)])
def test_css_count_erasures_wrong_lengths(x_length, z_length):
    from pecos_rslib.qec import CssUfDecoder

    decoder = CssUfDecoder("error(0.1) D0 L0", "error(0.1) D0 L0\ndetector D1")
    with pytest.raises(ValueError, match="Invalid input dimensions"):
        decoder.count_erasures(bytes(x_length), bytes(z_length))
    assert decoder.count_erasures(bytes(1), bytes(2)) == 0


_EDGELESS_DEM = "error(0.1) D3 L1\ndetector(3,0,0) D3\nerror(0) D0 L0\ndetector(1,0,0) D0"
_EDGELESS_COORDS = [{"X": [(1.0, 0.0)], "Z": []}, {"X": [(3.0, 0.0)], "Z": []}]
# The impossible D1 boundary mechanism establishes the observing region.
_PARITY_DEM = (
    "error(0.1) D0 L0\nerror(0.1) D1 D2 L1\ndetector(1,0,0) D0\n"
    "detector(2,0,0) D1\ndetector(2,0,0) D2\nerror(0) D1 L1"
)
_PARITY_COORDS = [{"X": [(1.0, 0.0)], "Z": []}, {"X": [(2.0, 0.0)], "Z": []}]

# A two-detector model whose logical subgraph holds only D0, so a zero-padded short
# syndrome or a truncated long one would decode without error.
_LOGICAL_DEM = """error(0.1) D0 L0
error(0.1) D0 D1
error(0.1) D1
detector(1, 0, 0) D0
detector(1, 0, 1) D1
"""
_LOGICAL_STAB_COORDS = [{"X": [(1.0, 0.0)], "Z": []}]


def _logical_descriptor(dem=_LOGICAL_DEM, coords=_LOGICAL_STAB_COORDS, detectors=2, observables=1):
    segment = {"num_detectors": detectors, "dem": dem, "stab_coords": coords}
    return {
        "full_dem": dem,
        "segments": [segment],
        "num_observables": observables,
        "num_frame_slots": 2,
        "boundary_gates": [],
    }


def _logical_decoders():
    return [
        LogicalSubgraphDecoder(_LOGICAL_DEM, _LOGICAL_STAB_COORDS, "pymatching"),
        WindowedLogicalSubgraphDecoder(_LOGICAL_DEM, _LOGICAL_STAB_COORDS, 1, 1),
        LogicalAlgorithmDecoder(_logical_descriptor(), "pymatching"),
        LogicalCircuitDecoder(_logical_descriptor(), "unlimited", "pymatching"),
        LogicalCircuitDecoder(_logical_descriptor(), "windowed", "pymatching"),
    ]


@pytest.mark.parametrize("length", [1, 3])
def test_logical_decoders_reject_wrong_length(length):
    for decoder in _logical_decoders():
        assert decoder.decode(bytes(2)) == 0
        with pytest.raises(ValueError, match=f"expected 2, got {length}"):
            decoder.decode(bytes(length))


@pytest.mark.parametrize("length", [1, 3])
def test_logical_decode_count_rejects_wrong_length(length):
    batch = SampleBatch([[0] * length], [0])
    for decoder in _logical_decoders():
        with pytest.raises(ValueError, match=f"expected 2, got {length}"):
            decoder.decode_count(batch)


def test_logical_algorithm_short_syndrome_does_not_reuse_previous_shot():
    decoder = LogicalAlgorithmDecoder(_logical_descriptor(), "pymatching")
    decoder.feed_dense([1, 0])
    with pytest.raises(ValueError, match="expected 2, got 1"):
        decoder.feed_dense([0])
    with pytest.raises(ValueError, match="node index 2"):
        decoder.feed_sparse([(0, 0), (2, 1)])
    # Neither rejected call touched the buffer fed by the first shot.
    assert decoder.flush() == 1
    assert decoder.rounds_fed() == 0


def test_logical_algorithm_rejects_descriptor_decoder_width_mismatch():
    descriptor = _logical_descriptor()
    descriptor["segments"][0]["num_detectors"] = 3
    with pytest.raises(ValueError, match="segments total 3 detectors, but the full-circuit decoder expects 2"):
        LogicalAlgorithmDecoder(descriptor, "pymatching")


@pytest.mark.parametrize("budget", ["unlimited", "windowed"])
@pytest.mark.parametrize("segment_detectors", [1, 3])
def test_logical_circuit_rejects_descriptor_strategy_width_mismatch(budget, segment_detectors):
    # Below the DEM width, the windowed strategy used to zero-pad the missing
    # tail instead of rejecting the descriptor.
    descriptor = _logical_descriptor()
    descriptor["segments"][0]["num_detectors"] = segment_detectors
    with pytest.raises(
        ValueError,
        match=f"segments total {segment_detectors} detectors, but the decode strategy expects 2",
    ):
        LogicalCircuitDecoder(descriptor, budget, "pymatching")


# D1 is used by a mechanism but sits at coordinates no stabilizer claims, so
# partitioning this model fails before any inner decoder could be built.
_UNPARTITIONABLE_DEM = "error(0.1) D0 L0\nerror(0.1) D0 D1\ndetector(1, 0, 0) D0\ndetector(9, 9, 0) D1\n"


def test_logical_constructor_rejects_bad_inner_spec_before_building():
    with pytest.raises(ValueError, match="could not be classified against stab_coords"):
        LogicalSubgraphDecoder(_UNPARTITIONABLE_DEM, _LOGICAL_STAB_COORDS, "pymatching")
    # The spec is parsed before the model is partitioned, so its error wins.
    with pytest.raises(ValueError, match="Unsupported decoder_type: unknown_decoder"):
        LogicalSubgraphDecoder(_UNPARTITIONABLE_DEM, _LOGICAL_STAB_COORDS, "unknown_decoder")


# The p = 0.7 mechanism's matching weight is negative. Logical-subgraph extraction checks the
# caller's prior before the sub-DEM merges it with the projected D0 D1 mechanism.
_HIGH_PRIOR_DEM = _LOGICAL_DEM.replace("error(0.1) D0 L0", "error(0.7) D0 L0")
_MECHANISM_PRIOR = r"DEM error probability 0\.7 is above 0\.5, which gives a negative matching weight"
_EDGE_PRIOR = r"DEM edge probability 0\.7 is above 0\.5"
_CORRELATED_PM_PRIOR = r"DEM error probability 0\.7 is above 0\.5, which correlated PyMatching"


@pytest.mark.parametrize(
    ("family", "message"),
    [
        ("fusion_blossom", _MECHANISM_PRIOR),
        ("k_mwpm", _MECHANISM_PRIOR),
        ("perturbed_fb_corr", _EDGE_PRIOR),
        ("pymatching", _CORRELATED_PM_PRIOR),
        ("perturbed", _CORRELATED_PM_PRIOR),
        ("belief_matching", _MECHANISM_PRIOR),
        ("belief_matching_correlated", _MECHANISM_PRIOR),
        ("belief_matching_mgbp", _MECHANISM_PRIOR),
        pytest.param(f"belief_matching_hybrid:{_HIGH_PRIOR_DEM}", _MECHANISM_PRIOR, id="belief_matching_hybrid"),
    ],
)
def test_logical_subdem_prior_above_half_is_input_error(family, message):
    from pecos_rslib.decoders import DecoderSpec

    with pytest.raises(ValueError, match=_MECHANISM_PRIOR):
        LogicalSubgraphDecoder(_HIGH_PRIOR_DEM, _LOGICAL_STAB_COORDS, family)
    # Building the same backend directly classifies the prior the same way.
    with pytest.raises(ValueError, match=message):
        SampleBatch([[0, 0]], [0]).decode(_HIGH_PRIOR_DEM, DecoderSpec.parse(family), workers=1)


# Each prior is above 0.5, though their independent combination, 0.42, is not.
_PARALLEL_HIGH_PRIOR_DEM = _LOGICAL_DEM.replace("error(0.1) D0 D1", "error(0.7) D0 D1\nerror(0.7) D0 D1")


@pytest.mark.parametrize("family", ["fusion_blossom", "belief_matching"])
def test_parallel_priors_above_half_are_input_errors(family):
    from pecos_rslib.decoders import DecoderSpec

    with pytest.raises(ValueError, match=_MECHANISM_PRIOR):
        SampleBatch([[0, 0]], [0]).decode(_PARALLEL_HIGH_PRIOR_DEM, DecoderSpec.parse(family), workers=1)
    with pytest.raises(ValueError, match=_MECHANISM_PRIOR):
        LogicalSubgraphDecoder(_PARALLEL_HIGH_PRIOR_DEM, _LOGICAL_STAB_COORDS, family)


def test_windowed_union_find_rejects_parallel_priors_above_half():
    from pecos_rslib.decoders import DecoderSpec

    # Commit windows build their matching graphs from the raw columns, so they check
    # each mechanism's prior themselves.
    spec = DecoderSpec.parse("windowed:step=1,buf=1,inner=pecos_uf")
    with pytest.raises(ValueError, match=_MECHANISM_PRIOR):
        SampleBatch([[0, 0]], [0]).decode(_PARALLEL_HIGH_PRIOR_DEM, spec, workers=1)


# A certain mechanism gives a zero weight that the BP stage accepts, so only the matching
# prior check rejects it.
_CERTAIN_PRIOR_DEM = _LOGICAL_DEM.replace("error(0.1) D0 L0", "error(1) D0 L0")


@pytest.mark.parametrize(
    "family",
    [
        "belief_matching",
        "belief_matching_correlated",
        "belief_matching_mgbp",
        pytest.param(f"belief_matching_hybrid:{_CERTAIN_PRIOR_DEM}", id="belief_matching_hybrid"),
    ],
)
def test_belief_matching_certain_prior_is_input_error(family):
    from pecos_rslib.decoders import DecoderSpec

    with pytest.raises(ValueError, match=r"DEM error probability 1 is above 0\.5"):
        SampleBatch([[0, 0]], [0]).decode(_CERTAIN_PRIOR_DEM, DecoderSpec.parse(family), workers=1)


def test_raw_pymatching_invalid_error_probability():
    with pytest.raises(ValueError, match="error_probability"):
        PyMatchingDecoder.from_dem(DEM, error_probability=1.1)


@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize(
    ("decoder_class", "message"),
    [
        (PyMatchingDecoder, "Invalid syndrome: expected length 2, got {length}$"),
        (FusionBlossomDecoder, "Invalid input dimensions: expected 2, got {length}$"),
    ],
)
def test_raw_matching_wrong_length(decoder_class, message, length):
    decoder = decoder_class.from_dem(DEM)
    decoder.decode_syndrome([1, 0])
    with pytest.raises(ValueError, match=message.format(length=length)):
        decoder.decode_syndrome([0] * length)


# PyMatching rejects a decomposed error with an undetectable component while it
# builds the correlated graph from DEM text.
_UNDETECTABLE_COMPONENT_DEM = "error(0.1) D0 ^ L0\ndetector D0"


@pytest.mark.parametrize("workers", [1, 2])
def test_correlated_pymatching_dem_rejection_is_input_error(workers):
    from pecos_rslib.decoders import DecoderSpec

    with pytest.raises(ValueError, match="undetectable component"):
        SampleBatch([[0]], [0]).decode(
            _UNDETECTABLE_COMPONENT_DEM, DecoderSpec.parse("pymatching_correlated"), workers=workers
        )


def test_raw_correlated_pymatching_dem_rejection_is_input_error():
    with pytest.raises(ValueError, match="undetectable component"):
        PyMatchingDecoder.from_dem_with_correlations(_UNDETECTABLE_COMPONENT_DEM)


# Every caller mechanism's prior is checked before projection, so the membership
# cannot hide a prior above 0.5.
@pytest.mark.parametrize(
    ("dem", "membership"),
    [
        pytest.param("error(0.1) D0 L0\nerror(0.9) D1", [[0]], id="projected-away"),
        pytest.param("error(0.1) D0 L0\nerror(0.9) D1", [[]], id="empty-membership"),
        pytest.param("error(0.1) D0 L0\nerror(0.9) D1 D2 D3", [[0, 1, 2, 3]], id="three-detectors"),
    ],
)
def test_logical_membership_does_not_hide_a_prior_above_half(dem, membership):
    with pytest.raises(ValueError, match=r"DEM error probability 0\.9 is above 0\.5"):
        LogicalSubgraphDecoder.from_membership(dem, membership, "pymatching")


# PyMatching classifies upstream failures by phase: anything that fails while it
# parses DEM text or builds the graph or matcher is a rejection of the graph
# (`ValueError`); out-of-span syndromes are also rejected before FFI.
# Other decode-phase exceptions retain their `RuntimeError` mapping.
@pytest.mark.parametrize(
    "dem",
    [
        pytest.param("repeat 2 {\nerror(0.1) D0", id="unterminated-repeat"),
        pytest.param("error(0.1) D0\n}", id="uninitiated-repeat"),
        # The largest index the grammar accepts; its node vector exceeds the
        # allocation size limit at once (`length_error`). A smaller index such as
        # D4294967295 asks for about 137 GB, which may succeed or be OOM-killed
        # depending on the machine.
        pytest.param("error(0.1) D0 D1152921504606846975", id="huge-detector"),
    ],
)
def test_pymatching_graph_phase_rejection_is_input_error(dem):
    with pytest.raises(ValueError, match="Failed to parse DEM"):
        PyMatchingDecoder.from_dem(dem)


def test_pymatching_weight_rejection_happens_when_the_matcher_is_built():
    # The graph builds; upstream rejects the infinite weight when the matcher is
    # first built for decoding, which is still a rejection of the graph.
    with pytest.raises(ValueError, match="decoder failed on shot 0:.*maximum absolute edge weight"):
        SampleBatch([[1]], [0]).decode("error(1) D0", pymatching(correlated=False), workers=1)
    decoder = PyMatchingDecoder.from_dem("error(1) D0")
    with pytest.raises(ValueError, match="Failed to build the matcher: maximum absolute edge weight"):
        decoder.decode_syndrome([1])


def test_pymatching_error_probability_override_replaces_an_out_of_range_dem_weight():
    decoder = PyMatchingDecoder.from_dem("error(1) D0", error_probability=0.1)
    decoder.decode_syndrome([1])
    SampleBatch([[1]], [0]).decode("error(1) D0", pymatching(correlated=False, error_probability=0.1), workers=1)


def test_pymatching_graph_size_rejection_is_input_error():
    # 2**62 nodes and node 2**63 fail the allocation size check at once.
    with pytest.raises(ValueError, match="Failed to create the graph"):
        PyMatchingDecoder(2**62)
    decoder = PyMatchingDecoder(2)
    with pytest.raises(ValueError, match="Failed to add edge"):
        decoder.add_edge(2**63, 1, [])


def test_pymatching_matcher_build_rejection_is_input_error():
    # add_edge stores any finite weight; upstream rejects it when it builds the
    # matcher for the first decode.
    decoder = PyMatchingDecoder(2)
    decoder.add_edge(0, 1, [0], weight=1e12)
    with pytest.raises(ValueError, match="Failed to build the matcher: maximum absolute edge weight"):
        decoder.decode_syndrome([1, 1])


def test_pymatching_no_perfect_matching_is_invalid_syndrome():
    # Exact graph parity rejects a no-perfect-matching syndrome before FFI.
    decoder = PyMatchingDecoder.from_dem("error(0.1) D0 D1")
    with pytest.raises(ValueError, match="detector 0 is set.*set of 2 detectors that must have even parity"):
        decoder.decode_syndrome([1, 0])


def _value_error_in_subprocess(pytester, call, setup=""):
    """Run `call` in a fresh interpreter, since before #1771 it ended the process."""
    script = (
        "from pecos_rslib.decoders import PyMatchingDecoder, FusionBlossomDecoder\n"
        f"{setup}"
        "try:\n"
        f"    {call}\n"
        "except ValueError as error:\n"
        "    print('ValueError:', error)\n"
        "else:\n"
        "    print('no error')\n"
    )
    result = pytester.run(sys.executable, "-c", script, timeout=60)
    assert result.ret == 0, result.stderr.str()
    return result.stdout.str()


# Upstream sizes its node list as `node + 1`, which wraps for 2**64 - 1, and then
# indexes past the end.
@pytest.mark.parametrize(
    "call",
    [
        "PyMatchingDecoder(4).add_edge(2**64 - 1, 1, [0], 1.0)",
        "PyMatchingDecoder(4).add_edge(0, 2**64 - 1, [0], 1.0)",
        "PyMatchingDecoder(4).add_boundary_edge(2**64 - 1, [0], 1.0)",
    ],
)
def test_pymatching_boundary_node_marker_is_not_an_edge_node(pytester, call):
    output = _value_error_in_subprocess(pytester, call)
    assert "ValueError: node 18446744073709551615 is out of range: BOUNDARY_NODE_MARKER" in output


@pytest.mark.parametrize("add", ["add_edge", "add_boundary_edge"])
def test_pymatching_observable_usize_max_is_rejected_before_the_edge_is_added(add):
    decoder = PyMatchingDecoder(4)
    nodes = (0, 1) if add == "add_edge" else (0,)
    with pytest.raises(ValueError, match="observable 18446744073709551615 is out of range"):
        getattr(decoder, add)(*nodes, [2**64 - 1], 1.0)
    assert decoder.num_edges == 0


# Observable 2**63 gives an observable count no buffer can hold, on any machine
# and with any overcommit setting; the output is sized by the graph, so it is a
# rejection of the graph. Before #1771 decode_batch aborted the process.
@pytest.mark.parametrize("decode", ["decode_syndrome([1, 1, 0, 0])", "decode_batch([1, 1, 0, 0], num_shots=1)"])
def test_pymatching_unallocatable_observable_output_is_an_input_error(pytester, decode):
    output = _value_error_in_subprocess(
        pytester, f"d = PyMatchingDecoder(4); d.add_edge(0, 1, [2**63], 1.0); d.{decode}"
    )
    assert "ValueError: cannot allocate one row of" in output
    assert "sized by the graph's observable count" in output


def test_pymatching_batch_too_large_for_num_shots_is_an_input_error(pytester):
    # No detectors, so the empty shot buffer matches any num_shots.
    output = _value_error_in_subprocess(pytester, "PyMatchingDecoder(0).decode_batch([], num_shots=2**62)")
    assert "ValueError: Configuration error: cannot allocate" in output
    assert "pass a smaller num_shots" in output


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="limits the address space with RLIMIT_AS")
def test_pymatching_batch_rows_too_many_for_memory_are_an_input_error(pytester):
    # The flat output fits under the limit, but splitting it into one row per
    # shot does not; every row allocation must fail as an error, not abort.
    setup = (
        "import os, resource\n"
        "from pathlib import Path\n"
        "used = int(Path('/proc/self/statm').read_text().split()[0]) * os.sysconf('SC_PAGE_SIZE')\n"
        "limit = used + 600 * 1024 * 1024\n"
        "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
        "resource.setrlimit(resource.RLIMIT_AS, (limit, limit))\n"
    )
    output = _value_error_in_subprocess(
        pytester, "PyMatchingDecoder(0).decode_batch([], num_shots=4_000_000)", setup=setup
    )
    assert (
        "ValueError: Configuration error: cannot allocate the contents of 4000000 output rows; pass a smaller num_shots"
        in output
    )


@pytest.mark.parametrize(
    ("repetitions", "message"),
    [
        (0, "repetitions must be at least 1, got 0"),
        (2**63, f"2 rows times {2**63} repetitions overflows usize; pass fewer repetitions"),
    ],
)
def test_pymatching_check_matrix_repetitions_are_input_errors(repetitions, message):
    matrix = CheckMatrix.from_dense([[1, 1, 0], [0, 1, 1]])
    with pytest.raises(ValueError, match=message):
        PyMatchingDecoder.from_check_matrix_with_repetitions(
            matrix, repetitions=repetitions, use_virtual_boundary=False
        )


def test_pymatching_unallocatable_node_names_the_node():
    decoder = PyMatchingDecoder(4)
    with pytest.raises(
        ValueError,
        match=(
            f"Failed to add edge: node {2**64 - 2} needs a graph of {2**64 - 1} nodes, " "which cannot be allocated"
        ),
    ):
        decoder.add_edge(2**64 - 2, 1, [0], 1.0)
    with pytest.raises(ValueError, match=f"Failed to add boundary edge: node {2**64 - 2} needs a graph"):
        decoder.add_boundary_edge(2**64 - 2, [0], 1.0)
    assert (decoder.num_nodes, decoder.num_edges) == (4, 0)


@pytest.mark.parametrize("add", ["add_edge", "add_boundary_edge"])
@pytest.mark.parametrize(
    ("weight", "probability", "message"),
    [
        (None, float("nan"), "error_probability NaN"),
        (None, -0.1, "error_probability -0.1"),
        (None, 1.5, "error_probability 1.5"),
        (None, 0.0, "weight cannot be derived"),
        (None, 1.0, "weight cannot be derived"),
        (float("nan"), 0.1, "weight NaN"),
        (float("inf"), None, "weight inf"),
        (float("-inf"), None, "weight -inf"),
    ],
)
def test_pymatching_edge_values_are_configuration_errors(add, weight, probability, message):
    decoder = PyMatchingDecoder(2)
    nodes = (0, 1) if add == "add_edge" else (0,)
    with pytest.raises(ValueError, match=message) as exc:
        getattr(decoder, add)(*nodes, [0], weight=weight, error_probability=probability)
    if weight is not None:
        assert "pass a finite weight" in str(exc.value)
    elif probability in (0.0, 1.0):
        assert "a weight cannot be derived" in str(exc.value)
    else:
        assert "pass a probability in [0, 1] or omit it" in str(exc.value)
    assert decoder.num_edges == 0


def test_pymatching_probability_only_matches_explicit_weight():
    import math

    results = []
    for explicit in (False, True):
        decoder = PyMatchingDecoder(2, num_observables=3)
        for nodes, observable, p in (((0,), 0, 0.0001), ((0, 1), 1, 0.3), ((1,), 2, 0.3)):
            add = decoder.add_edge if len(nodes) == 2 else decoder.add_boundary_edge
            arguments = {"weight": math.log((1 - p) / p)} if explicit else {"error_probability": p}
            add(*nodes, [observable], **arguments)
        result = decoder.decode_syndrome([1, 0])
        assert list(result.observable_flips) == [False, True, True]
        assert result.weight == pytest.approx(2 * math.log(0.7 / 0.3), abs=1e-5)
        results.append(result.weight)
    assert results[0] == pytest.approx(results[1], abs=1e-10)


@pytest.mark.parametrize("probability", [0.0, 0.1, 1.0])
def test_pymatching_explicit_weight_survives_probability(probability):
    decoder = PyMatchingDecoder(2, num_observables=1)
    decoder.add_edge(0, 1, [0], weight=2.75, error_probability=probability)
    result = decoder.decode_syndrome([1, 1])
    assert list(result.observable_flips) == [True]
    assert result.weight == pytest.approx(2.75, abs=1e-6)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_pymatching_check_matrix_nonfinite_weights(value):
    matrix = CheckMatrix.from_dense([[1, 1, 0], [0, 1, 1]]).with_weights([1.0, value, 1.0])
    with pytest.raises(ValueError, match="weight .* is not finite; pass a finite weight"):
        PyMatchingDecoder.from_check_matrix(matrix)
    matrix = CheckMatrix.from_dense([[1, 1, 0], [0, 1, 1]])
    with pytest.raises(ValueError, match="weight .* is not finite; pass a finite weight"):
        PyMatchingDecoder.from_check_matrix_with_repetitions(matrix, repetitions=3, timelike_weights=[1.0, value])


def test_pymatching_shared_boundary_count_overflow():
    matrix = CheckMatrix.from_dense([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    repetitions = (2**64 - 1) // 3
    with pytest.raises(ValueError, match=f"3 rows times {repetitions} repetitions plus one boundary node overflows"):
        PyMatchingDecoder.from_check_matrix_with_repetitions(
            matrix, repetitions=repetitions, use_virtual_boundary=False
        )


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ("FusionBlossomDecoder(2**64 - 1)", "num_nodes 18446744073709551615"),
        (
            "FusionBlossomDecoder(2, num_observables=2**64 - 1).decode_from_defects([])",
            "num_observables 18446744073709551615",
        ),
        (
            "d = FusionBlossomDecoder(2, num_observables=2**64 - 1); d.add_edge(0, 1, [0]); d.decode_from_defects([0, 1])",
            "num_observables 18446744073709551615",
        ),
        ("d = FusionBlossomDecoder(2); d.add_edge(0, 1, [0]); d.decode_from_defects([2])", "defect index 2"),
        (
            "d = FusionBlossomDecoder(2); d.add_edge(0, 1, [0]); d.decode_from_defects([0, 0])",
            "duplicate defect index 0",
        ),
        (
            "d = FusionBlossomDecoder(2); d.add_edge(0, 1, [0]); d.decode_from_defects([0, 1], erasures=[1])",
            "erasure edge index 1",
        ),
        (
            "d = FusionBlossomDecoder(2); d.add_edge(0, 1, [0]); d.decode_from_defects([], erasures=[1])",
            "erasure edge index 1",
        ),
        ("FusionBlossomDecoder.from_standard_code('phenomenological_planar', 0, 0.1)", "distance d 0"),
        ("FusionBlossomDecoder.from_standard_code('code_capacity_rotated', 4, 0.1)", "distance d 4"),
        ("FusionBlossomDecoder.from_standard_code('code_capacity_planar', 3, 0.5)", "error probability p 0.5"),
        ("FusionBlossomDecoder.from_standard_code('circuit_level_planar', 3, float('nan'))", "error probability p NaN"),
        (
            "FusionBlossomDecoder.from_standard_code('code_capacity_planar', 3, 0.1, max_half_weight=-1)",
            "max_half_weight -1",
        ),
        ("FusionBlossomDecoder.from_check_matrix([[1, 1], [1]], weights=[1.0, 1.0])", "row 1 has 1 columns"),
        ("FusionBlossomDecoder.from_check_matrix([[1, 1], [1, 1, 1]])", "row 1 has 3 columns"),
        ("FusionBlossomDecoder.from_check_matrix([[1, 1, 0], [0, 1, 1]], weights=[1.0])", "weights length 1"),
    ],
)
def test_fusion_size_and_indices_fail_as_value_errors(pytester, call, message):
    output = _value_error_in_subprocess(pytester, call)
    assert "ValueError:" in output
    assert message in output


@pytest.mark.parametrize("family", ["fusion_blossom", "k_mwpm"])
@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    ("dem", "syndrome", "detectors"),
    [
        ("error(0.1) D0 D1 L0\nerror(0.1) D1 D2\n", [1, 0, 0], "[0]"),
        ("error(0.1) D0 D1 L0\nerror(0.1) D1 D2\n", [1, 1, 1], "[0, 1, 2]"),
        ("error(0.02) D0\nerror(0.03) D1\ndetector D2\n", [0, 0, 1], "[2]"),
    ],
)
def test_fusion_boundaryless_odd_syndrome_is_value_error(family, workers, dem, syndrome, detectors):
    from pecos_rslib.decoders import DecoderSpec

    with pytest.raises(ValueError, match="decoder failed on shot 0:.*odd number of detection events") as error:
        SampleBatch([syndrome], [0]).decode(dem, DecoderSpec.parse(family), workers=workers)
    assert f"fired detectors: {detectors}" in str(error.value)
    assert "no boundary edge, so no matching exists" in str(error.value)


@pytest.mark.parametrize("defects", [[0, 2], [0, 2, 3, 6, 7, 10, 11]])
@pytest.mark.parametrize("sparse", [False, True])
def test_fusion_standard_code_virtual_defects_are_value_errors(pytester, defects, sparse):
    setup = "d = FusionBlossomDecoder.from_standard_code('code_capacity_planar', 3, 0.1)\n"
    if sparse:
        call = f"d.decode_from_defects({defects!r})"
    else:
        call = f"d.decode_syndrome([int(i in {defects!r}) for i in range(d.num_nodes)])"
    output = _value_error_in_subprocess(pytester, call, setup=setup)
    assert "ValueError:" in output
    assert f"virtual defect indices: {defects[1:]}" in output
    assert "virtual (boundary) vertices cannot be detection events" in output


def test_parallel_fusion_error_names_caller_detector():
    from pecos_rslib.decoders import DecoderSpec

    dem = "detector(0,0,0) D0\ndetector(0,0,1) D1\ndetector(0,0,1) D2\nerror(0.1) D0\nerror(0.1) D1 D2\n"
    with pytest.raises(ValueError, match=r"decoder failed on shot 0:.*fired detectors: \[1\]"):
        SampleBatch([[0, 1, 0]], [0]).decode(dem, DecoderSpec.parse("fusion_blossom_parallel"), workers=1)


def test_fusion_constructor_does_not_allocate_unused_node_buffer(pytester):
    script = (
        "from pecos_rslib.decoders import FusionBlossomDecoder\n"
        "decoder = FusionBlossomDecoder(2**63)\n"
        "assert decoder.num_nodes == 2**63\n"
    )
    result = pytester.run(sys.executable, "-c", script, timeout=60)
    assert result.ret == 0, result.stderr.str()


@pytest.mark.parametrize(
    "spec",
    [
        "astar",
        "astar_full",
        "tesseract",
        "tesseract_trellis",
        "pecos_uf",
        "pecos_uf:balanced",
        "pecos_uf:accurate",
        "pecos_uf_correlated",
        "pecos_uf:bp",
        "pecos_uf:bp_serial",
        "union_find",
        "ensemble:astar,pecos_uf",
        "pymatching",
        "pymatching_uncorrelated",
    ],
)
def test_unflippable_detector_names_shot(pytester, spec):
    dem = "error(0.02) D0\nerror(0.03) D1\ndetector D2\n"
    if spec == "union_find":
        output = _value_error_in_subprocess(
            pytester,
            f"SampleBatch([[0, 0, 1]], [0]).decode({dem!r}, {spec!r}, predictions=True)",
            setup="from pecos.qec import SampleBatch\n",
        )
        assert "shot 0:" in output
        assert "detector 2 fired" in output
    else:
        with pytest.raises(ValueError, match="shot 0:.*detector 2 fired"):
            SampleBatch([[0, 0, 1]], [0]).decode(dem, spec, predictions=True)


@pytest.mark.parametrize("family", ["pecos_uf", "pecos_uf_correlated", "tesseract", "tesseract_trellis"])
@pytest.mark.parametrize("membership", [[[3, 4]], [[0], [3, 4]]])
def test_logical_projection_rejects_unflippable_detectors(family, membership):
    dem = (
        "error(0.1) D0 L0\nerror(0.02) D3 L1\ndetector D4" if len(membership) == 2 else "error(0.02) D3 L0\ndetector D4"
    )
    decoder = LogicalSubgraphDecoder.from_membership(dem, membership, family)
    with pytest.raises(ValueError, match="detector 4 fired"):
        decoder.decode(bytes([0, 0, 0, 0, 1]))
    assert decoder.decode(bytes([0, 0, 0, 1, 0])) == (2 if len(membership) == 2 else 1)
    with pytest.raises(ValueError, match="shot 1:.*detector 4 fired"):
        decoder.decode_count(SampleBatch([[0] * 5, [0, 0, 0, 0, 1]], [0, 0]))


@pytest.mark.parametrize("sector", [0, 1])
def test_css_unflippable_detector(sector):
    from pecos_rslib.qec import CssUfDecoder

    dem = "error(0.02) D0 L0\nerror(0.03) D1\ndetector D2"
    decoder = CssUfDecoder(dem, dem)
    syndromes = [bytes([0, 0, 0]), bytes([0, 0, 0])]
    syndromes[sector] = bytes([0, 0, 1])
    with pytest.raises(ValueError, match="detector 2 fired"):
        decoder.decode_css(*syndromes)
    with pytest.raises(ValueError, match=f"shot 1:.*detector {2 + sector * 3} fired"):
        decoder.decode_count_batch([[0] * 6, list(syndromes[0] + syndromes[1])], [0, 0], 3)
    assert decoder.decode_css(bytes([1, 0, 0]), bytes([0, 0, 0])) == (1, 0)


def test_beam_rejects_zero_width_spec():
    with pytest.raises(ValueError, match="beamsearch k must be at least 1, got 0"):
        SampleBatch([[0, 0]], [0]).decode(DEM, "beamsearch:k=0", predictions=True)


def test_beam_defers_to_pymatching():
    dem = """error(0.1) D0 D1 L0
error(0) D2 D4 L0 L1
error(0.1) D2 D3 L0
error(0.1) D2 D3 L0 L1
error(0.1) D2 D3 L0
error(0.1) D2 D3
error(0.1) D2 D3 L0 L1
error(0.1) D2 D3 ^ D3 D4 ^ D2 D4 L1
detector(0,0,0) D0
detector(1,0,0) D1
detector(2,0,0) D2
detector(3,0,0) D3
detector(4,0,0) D4
detector(5,0,0) D5"""
    batch = SampleBatch([[0, 0, 1, 0, 1, 0]], [0])
    expected = batch.decode(dem, "pymatching", predictions=True).predictions
    assert batch.decode(dem, "beamsearch", predictions=True).predictions == expected


@pytest.mark.parametrize("spec", ["beamsearch", "beamsearch:step=3", "beamsearch:step=2,buf=1"])
def test_beam_unflippable_global_detector(spec):
    dem = "error(0.1) D0 L0\n"
    dem += "".join(f"error(0.1) D{d} D{d + 1}\n" for d in range(11))
    dem += "".join(f"detector(0,0,{d}) D{d}\n" for d in range(13))
    with pytest.raises(ValueError, match="detector 12 fired"):
        SampleBatch([[0] * 12 + [1]], [0]).decode(dem, spec, predictions=True)


@pytest.mark.parametrize("workers", [1, 2])
def test_logical_parallel_batch_names_shot(workers):
    dem = "error(0.1) D3 L0\nerror(0.1) D0 L1\n"
    dem += "detector(1,0,0) D3\ndetector(1,0,0) D4\ndetector(2,0,0) D0\n"
    coords = [{"X": [(1.0, 0.0)], "Z": []}, {"X": [(2.0, 0.0)], "Z": []}]
    decoder = LogicalSubgraphDecoder(dem, coords, "pecos_uf")
    assert decoder.observing_regions() == [[3, 4], [0]]
    batch = SampleBatch([[0] * 5] * 3 + [[0, 0, 0, 0, 1]], [0] * 4)
    with pytest.raises(ValueError, match="shot 3:.*detector 4 fired"):
        decoder.decode_count_parallel(batch, dem, coords, num_workers=workers)


def test_logical_batch_routes_name_first_bad_shot():
    dem = "error(0.1) D3 L0\ndetector(1,0,0) D3\ndetector(1,0,0) D4"
    coords = [{"X": [(1.0, 0.0)], "Z": []}]
    decoder = LogicalSubgraphDecoder(dem, coords, "pecos_uf")
    with pytest.raises(ValueError, match="shot 1:.*detector 4"):
        decoder.decode_batch([[0] * 5, [0, 0, 0, 0, 1]])
    with pytest.raises(ValueError, match="shot 1:.*expected 5, got 4"):
        decoder.decode_batch([[0] * 5, [0] * 4])


def test_logical_parallel_names_first_failing_chunk_shot():
    """Pin the result, not the scheduling race in the old try_reduce implementation."""
    dem = "error(0.1) D3 L0\ndetector(1,0,0) D3\ndetector(1,0,0) D4"
    coords = [{"X": [(1.0, 0.0)], "Z": []}]
    decoder = LogicalSubgraphDecoder(dem, coords, "pecos_uf")
    batch = SampleBatch([[0] * 5] * 50 + [[0, 0, 0, 0, 1]] * 50, [0] * 100)
    for _ in range(10):
        with pytest.raises(ValueError, match="shot 50:.*detector 4"):
            decoder.decode_count_parallel(batch, dem, coords, num_workers=4)


def test_logical_parallel_parity_error_names_global_shot():
    dem, coords = _PARITY_DEM, _PARITY_COORDS
    decoder = LogicalSubgraphDecoder(dem, coords, "fusion_blossom")
    batch = SampleBatch([[0, 0, 0]] * 3 + [[0, 1, 0]], [0] * 4)
    with pytest.raises(ValueError, match="shot 3:.*detector 1 is set.*must have even parity"):
        decoder.decode_count_parallel(batch, dem, coords, num_workers=2)


@pytest.mark.timeout(15, method="thread")
@pytest.mark.parametrize(
    "spec",
    [
        "astar",
        "astar_full",
        "pecos_uf",
        "pecos_uf:balanced",
        "pecos_uf:accurate",
        "pecos_uf:bp",
        "pecos_uf:bp_serial",
        "pecos_uf_correlated",
        "tesseract",
        "tesseract_trellis",
        "union_find",
        "bp_lsd",
        "bp_osd",
        "belief_find",
        "relay_bp",
        "min_sum_bp",
        "mwpf",
        "pymatching",
        "pymatching_uncorrelated",
        "perturbed",
        "beamsearch",
        "belief_matching",
        "belief_matching_correlated",
        "belief_matching_mgbp",
        "k_mwpm",
        "fusion_blossom",
        "fusion_blossom_serial",
        "fusion_blossom_parallel",
        "fusion_blossom_correlated",
        "perturbed_fb_corr",
        "belief_matching_hybrid:error(0.1) D0 D1 L0\nerror(0.1) D2",
    ],
)
def test_parity_issue_received_syndrome(spec):
    dem = "error(0.1) D0 D1 L0\nerror(0.1) D2"
    # Fusion-based routes retain their existing component-parity diagnostic.
    message = (
        "odd number of detection events"
        if spec.startswith(("belief_matching", "fusion_blossom", "k_mwpm", "perturbed_fb_corr"))
        else "must have even parity"
    )
    with pytest.raises(ValueError, match=message):
        SampleBatch([[1, 0, 0]], [0]).decode(dem, spec, workers=1)


@pytest.mark.timeout(15, method="thread")
def test_direct_lsd_parity_and_untouched():
    from pecos_rslib.decoders import BpLsdBuilder, SparseMatrix

    for matrix, syndrome, message in [
        ([[1], [1]], [1, 0], "must have even parity"),
        ([[1], [1]], [2, 1], "must be 0 or 1"),
        ([[1], [0]], [0, 1], "detector 1 fired"),
    ]:
        decoder = BpLsdBuilder(SparseMatrix(matrix), error_rate=0.1).build()
        with pytest.raises(ValueError, match=message):
            decoder.decode(syndrome)


@pytest.mark.timeout(15, method="thread")
@pytest.mark.parametrize("family", ["bp_lsd", "bp_osd", "union_find", "relay_bp", "min_sum_bp"])
def test_dem_aware_parity(family):
    decoder = DemAwareDecoder.from_dem("error(0.1) D0 D1 L0\nerror(0.1) D2", family)
    with pytest.raises(ValueError, match="must have even parity"):
        decoder.decode_syndrome([1, 0, 0])


@pytest.mark.timeout(15, method="thread")
@pytest.mark.parametrize("family", ["bp_lsd", "bp_osd", "union_find", "relay_bp", "min_sum_bp"])
def test_dem_aware_explains_certain_mechanism_bias(family):
    plain = DemAwareDecoder.from_dem("error(0.1) D0 D1\ndetector D2", family)
    with pytest.raises(ValueError, match="must have even parity") as rejection:
        plain.decode_syndrome([1, 0, 0])
    parity = str(rejection.value)
    assert "shot XOR" not in parity
    with pytest.raises(ValueError, match="detector 2 fired") as rejection:
        plain.decode_syndrome([0, 0, 1])
    dead = str(rejection.value)
    assert "shot XOR" not in dead

    for certain in ["error(1) L0", "error(1) D0\nerror(1) D0 L0"]:
        unchanged = DemAwareDecoder.from_dem(f"{certain}\nerror(0.1) D0 D1\ndetector D2", family)
        with pytest.raises(ValueError, match="must have even parity") as rejection:
            unchanged.decode_syndrome([1, 0, 0])
        assert str(rejection.value) == parity

    decoder = DemAwareDecoder.from_dem("error(1) D0 D2\nerror(0.1) D0 D1", family)
    for shot, original, detail in [
        ([0, 0, 1], parity, "must have even parity"),
        ([1, 0, 0], dead, "detector 2 fired"),
    ]:
        with pytest.raises(ValueError, match=detail) as exc:
            decoder.decode_syndrome(shot)
        message = str(exc.value)
        assert message.startswith(f"{original}. The checked syndrome is the shot XOR")
        assert "certain (p=1) mechanisms" in message
        assert "may be inconsistent" in message
        assert message.endswith("Check the DEM's p=1 lines.")


@pytest.mark.timeout(15, method="thread")
@pytest.mark.parametrize("family", ["bp_lsd", "bp_osd", "union_find", "relay_bp", "min_sum_bp"])
@pytest.mark.parametrize(
    ("mechanisms", "shot", "detail"),
    [
        ("error(0.1) D2 D3\nerror(1) D2", [1, 0, 0, 0], "detector 0 is set"),
        ("error(1) D0 D1 L0", [1, 0], "detector 1 is set"),
        ("error(1) D3", [0, 0, 1, 1], "detector 2 fired"),
    ],
    ids=["later-rule", "even-flips", "dead-detector"],
)
def test_dem_aware_unrelated_bias(family, mechanisms, shot, detail):
    decoder = DemAwareDecoder.from_dem(f"error(0.1) D0 D1\n{mechanisms}", family)
    with pytest.raises(ValueError, match=detail) as rejection:
        decoder.decode_syndrome(shot)
    assert "shot XOR" not in str(rejection.value)


@pytest.mark.timeout(15, method="thread")
@pytest.mark.parametrize("family", ["bp_lsd", "bp_osd", "union_find", "relay_bp", "min_sum_bp"])
def test_dem_aware_later_dead_detector_bias(family):
    # D2 fires first with no fixed flip; D3 fires only because of its fixed flip.
    decoder = DemAwareDecoder.from_dem("error(0.1) D0 D1\nerror(1) D3", family)
    with pytest.raises(ValueError, match=r"detector 2 fired.*\(2 dead detectors fired\)") as rejection:
        decoder.decode_syndrome([0, 0, 1, 0])
    assert "shot XOR" in str(rejection.value)


@pytest.mark.timeout(15, method="thread")
@pytest.mark.parametrize("inner", ["union_find", "bp_osd"])
def test_edgeless_first_logical_subgraph_keeps_observable_slots(inner):
    dem, coords = _EDGELESS_DEM, _EDGELESS_COORDS
    decoder = LogicalSubgraphDecoder(dem, coords, inner)
    batch = SampleBatch([[0, 0, 0, 1]], [2])
    assert decoder.decode_count(batch) == 0


@pytest.mark.timeout(15, method="thread")
@pytest.mark.parametrize("inner", ["union_find", "bp_osd"])
def test_bounded_logical_checked_plan(inner):
    decoder = LogicalCircuitDecoder(
        _logical_descriptor(_EDGELESS_DEM, _EDGELESS_COORDS, 4, 2),
        budget="windowed",
        inner_decoder=inner,
    )
    assert decoder.actual_num_windows == [0, 1]
    assert decoder.decode([0, 0, 0, 1]) == 2
    dem, coords = _PARITY_DEM, _PARITY_COORDS
    decoder = LogicalCircuitDecoder(_logical_descriptor(dem, coords, 3, 2), budget="windowed", inner_decoder=inner)
    with pytest.raises(ValueError, match="detector 1 is set"):
        decoder.decode([0, 1, 0])


@pytest.mark.timeout(15, method="thread")
def test_dem_aware_union_find_reduced_support():
    decoder = DemAwareDecoder.from_dem("error(1) D0 L0\nerror(0.1) D0 L1", "union_find")
    assert list(decoder.decode_syndrome([0]).observable_flips) == [True, True]
    decoder = DemAwareDecoder.from_dem("error(1) D0\nerror(0.1) D0 D1 L0", "union_find")
    for shot in ([0, 0], [1, 1]):
        with pytest.raises(ValueError, match="even parity"):
            decoder.decode_syndrome(shot)
    with pytest.raises(ValueError, match="no uncertain"):
        DemAwareDecoder.from_dem("error(1) D0\nerror(0) D1", "union_find")
    with pytest.raises(ValueError, match="0 or 1"):
        decoder.decode_syndrome([2, 0])


@pytest.mark.timeout(15, method="thread")
def test_logical_membership_rejects_repeated_detector():
    with pytest.raises(ValueError, match="observable 0.*detector 3"):
        LogicalSubgraphDecoder.from_membership("error(0.1) D3 D4 L0", [[3, 3, 4]], "pecos_uf")
