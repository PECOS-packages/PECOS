# Copyright 2026 The PECOS Developers
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
# the License.You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""Regression tests for the decoder surface defects from issue #431."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
from pecos.decoders import (
    MWPM2D,
    BpLsdDecoder,
    BpOsdBuilder,
    BpOsdDecoder,
    DemAwareDecoder,
    DemAwareResult,
    DummyDecoder,
    FusionBlossomDecoder,
    MinSumBpDecoder,
    PyMatchingDecoder,
    RelayBpDecoder,
    SparseMatrix,
    TesseractDecoder,
    TesseractTrellisDecoder,
    UnionFindBuilder,
    UnionFindDecoder,
    tesseract_trellis,
)
from pecos_rslib.qec import decoder_dem_requirement

if TYPE_CHECKING:
    from collections.abc import Callable

_DEM = """error(0.1) D0 D1 L0
error(0.1) D1 L0
detector D0
detector D1
logical_observable L0"""

_ENCODING_DEM = """detector D0
detector D1
logical_observable L0
error(0.1) D0
error(0.1) D1 L0
"""

_SYNDROMES = ([0, 0], [1, 0], [0, 1], [1, 1])
_OBSERVABLE_MASKS_BEFORE = [0, 0, 1, 1]
_FAMILY_RESULTS_BEFORE = [(0, True, 1), (0, True, 1), (1, True, 1), (1, True, 1)]
_FAMILY_DECODERS = [
    (BpOsdDecoder, "bp_osd"),
    (BpLsdDecoder, "bp_lsd"),
    (UnionFindDecoder, "union_find"),
    (RelayBpDecoder, "relay_bp"),
    (MinSumBpDecoder, "min_sum_bp"),
]
_ITERATIVE_FAMILY_DECODERS = [BpOsdDecoder, BpLsdDecoder, MinSumBpDecoder]


def test_dem_aware_result_is_importable() -> None:
    # Decoding returns this type, so users must be able to name it.
    assert DemAwareResult.__name__ == "DemAwareResult"


def test_fusion_blossom_builds_from_a_dem() -> None:
    assert FusionBlossomDecoder.from_dem(_DEM) is not None
    assert FusionBlossomDecoder.from_dem(_DEM, correlated=True) is not None


def test_dense_and_sparse_names_disambiguate_the_same_list() -> None:
    decoder = TesseractDecoder.from_dem(_ENCODING_DEM)
    dense_result = decoder.decode_syndrome([1, 0])
    sparse_result = decoder.decode_from_defects([1, 0])

    assert dense_result.observable_flips.mask == 0
    assert dense_result.cost == pytest.approx(2.197224577336219)
    assert not dense_result.low_confidence
    assert sparse_result.observable_flips.mask == 1
    assert sparse_result.cost == pytest.approx(4.394449154672438)
    assert not sparse_result.low_confidence


def test_renamed_methods_preserve_captured_results() -> None:
    pymatching = PyMatchingDecoder.from_dem(_ENCODING_DEM)
    pymatching_result = pymatching.decode_syndrome([1, 0])
    assert list(pymatching_result.observable_flips) == [False]
    # #1628 corrects the previously doubled weight to one boundary edge's cost.
    assert pymatching_result.weight == pytest.approx(math.log(9))
    explicit = PyMatchingDecoder(2, num_observables=1)
    explicit.add_boundary_edge(0, [], weight=math.log(9))
    explicit.add_boundary_edge(1, [0], weight=math.log(9))
    explicit_result = explicit.decode_syndrome([1, 0])
    assert explicit_result.observable_flips == pymatching_result.observable_flips
    assert explicit_result.weight == pytest.approx(pymatching_result.weight)

    fusion_blossom = FusionBlossomDecoder.from_dem(_ENCODING_DEM)
    fusion_blossom_result = fusion_blossom.decode_syndrome([1, 0])
    assert list(fusion_blossom_result.observable_flips) == [False]
    assert fusion_blossom_result.weight == pytest.approx(2.196)

    parity_check_matrix = SparseMatrix([[1, 0], [0, 1]])
    bp_osd = BpOsdBuilder(parity_check_matrix, error_rate=0.1).build()
    bp_osd_result = bp_osd.decode_syndrome([1, 0])
    assert (bp_osd_result.decoding, bp_osd_result.converged, bp_osd_result.iterations) == ([1, 0], True, 1)

    union_find = UnionFindBuilder(parity_check_matrix).build()
    union_find_result = union_find.decode_syndrome([1, 0])
    assert (union_find_result.decoding, union_find_result.converged, union_find_result.iterations) == ([1, 0], True, 1)


def test_affected_decoder_classes_do_not_expose_bare_decode() -> None:
    parity_check_matrix = SparseMatrix([[1, 0], [0, 1]])
    decoders = [
        PyMatchingDecoder.from_dem(_ENCODING_DEM),
        TesseractDecoder.from_dem(_ENCODING_DEM),
        FusionBlossomDecoder.from_dem(_ENCODING_DEM),
        BpOsdBuilder(parity_check_matrix, error_rate=0.1).build(),
        UnionFindBuilder(parity_check_matrix).build(),
    ]

    for decoder in decoders:
        assert not hasattr(decoder, "decode")
        with pytest.raises(AttributeError, match=r"decode_syndrome.*decode_from_defects"):
            decoder.decode()


@pytest.mark.parametrize(("decoder_class", "decoder_type"), _FAMILY_DECODERS)
def test_family_from_dem_matches_existing_wrapper(decoder_class: type, decoder_type: str) -> None:
    named_decoder = decoder_class.from_dem(_ENCODING_DEM)
    existing_decoder = DemAwareDecoder.from_dem(_ENCODING_DEM, decoder_type=decoder_type)

    named_results = [named_decoder.decode_syndrome(list(syndrome)) for syndrome in _SYNDROMES]
    existing_results = [existing_decoder.decode_syndrome(list(syndrome)) for syndrome in _SYNDROMES]

    assert all(isinstance(result, DemAwareResult) for result in named_results)
    named_masks = [result.observable_flips.mask for result in named_results]
    existing_masks = [result.observable_flips.mask for result in existing_results]
    assert named_masks == existing_masks == _OBSERVABLE_MASKS_BEFORE
    assert [(result.observable_flips.mask, result.converged, result.iterations) for result in named_results] == (
        _FAMILY_RESULTS_BEFORE
    )
    assert isinstance(named_decoder, DemAwareDecoder)
    assert named_decoder.num_detectors == existing_decoder.num_detectors == 2
    assert named_decoder.num_mechanisms == existing_decoder.num_mechanisms == 2
    assert named_decoder.num_observables == existing_decoder.num_observables == 1
    assert f"type={decoder_type}" in repr(named_decoder)
    assert not hasattr(named_decoder, "decode")


@pytest.mark.parametrize("decoder_class", _ITERATIVE_FAMILY_DECODERS)
def test_iterative_family_from_dem_accepts_tuning(decoder_class: type) -> None:
    named_decoder = decoder_class.from_dem(_ENCODING_DEM, error_rate=0.2, max_iter=1)
    named_result = named_decoder.decode_syndrome([0, 1])
    assert named_result.observable_flips.mask == 1


def test_each_family_accepts_only_its_real_tuning_surface() -> None:
    assert BpOsdDecoder.from_dem(
        _ENCODING_DEM,
        max_iter=5,
        bp_schedule="serial",
        ms_scaling_factor=0.75,
        osd_order=1,
        random_schedule_seed=42,
    )
    assert BpLsdDecoder.from_dem(
        _ENCODING_DEM,
        max_iter=5,
        bp_schedule="serial_relative",
        ms_scaling_factor=0.625,
        random_schedule_seed=43,
    )
    assert UnionFindDecoder.from_dem(_ENCODING_DEM, method="peeling")
    assert RelayBpDecoder.from_dem(_ENCODING_DEM, alpha=0.8, seed=44)
    assert MinSumBpDecoder.from_dem(_ENCODING_DEM, max_iter=5, alpha=0.7)


@pytest.mark.parametrize(
    ("build", "parameter"),
    [
        (lambda: TesseractDecoder.from_dem(_ENCODING_DEM, preset="quick"), "preset"),
        (lambda: TesseractTrellisDecoder.from_dem(_ENCODING_DEM, ranking_mode="best"), "ranking_mode"),
        (lambda: TesseractTrellisDecoder.from_dem(_ENCODING_DEM, beam_width=0), "beam_width"),
        (lambda: TesseractTrellisDecoder.from_dem(_ENCODING_DEM, beam_width=-1), "beam_width"),
        (lambda: TesseractTrellisDecoder.from_dem(_ENCODING_DEM, beam_eps=-0.1), "beam_eps"),
        (lambda: TesseractTrellisDecoder.from_dem(_ENCODING_DEM, beam_eps=float("nan")), "beam_eps"),
        (
            lambda: TesseractTrellisDecoder.from_dem(_ENCODING_DEM, future_detcost_scale=float("inf")),
            "future_detcost_scale",
        ),
        (lambda: TesseractDecoder.from_dem(_ENCODING_DEM, det_beam=0), "det_beam"),
        (lambda: TesseractDecoder.from_dem(_ENCODING_DEM, det_beam=2**16), "det_beam"),
        (lambda: TesseractDecoder.from_dem(_ENCODING_DEM, pqlimit=-1), "pqlimit"),
        (lambda: TesseractDecoder.from_dem(_ENCODING_DEM, pqlimit=0), "pqlimit"),
        (lambda: TesseractDecoder.from_dem(_ENCODING_DEM, det_penalty=-0.1), "det_penalty"),
        (lambda: TesseractDecoder.from_dem(_ENCODING_DEM, det_penalty=float("nan")), "det_penalty"),
        (lambda: BpOsdDecoder.from_dem(_ENCODING_DEM, max_iter=-1), "max_iter"),
        (lambda: BpOsdDecoder.from_dem(_ENCODING_DEM, max_iter=2**31), "max_iter"),
        (lambda: BpOsdDecoder.from_dem(_ENCODING_DEM, bp_schedule="random"), "bp_schedule"),
        (lambda: BpOsdDecoder.from_dem(_ENCODING_DEM, ms_scaling_factor=-0.1), "ms_scaling_factor"),
        (lambda: BpOsdDecoder.from_dem(_ENCODING_DEM, ms_scaling_factor=float("nan")), "ms_scaling_factor"),
        (lambda: BpOsdDecoder.from_dem(_ENCODING_DEM, osd_order=-1), "osd_order"),
        (lambda: BpOsdDecoder.from_dem(_ENCODING_DEM, osd_order=2**31), "osd_order"),
        (
            lambda: BpOsdDecoder.from_dem(_ENCODING_DEM, random_schedule_seed=2**31),
            "random_schedule_seed",
        ),
        (lambda: BpLsdDecoder.from_dem(_ENCODING_DEM, max_iter=-1), "max_iter"),
        (
            lambda: BpLsdDecoder.from_dem(_ENCODING_DEM, random_schedule_seed=-(2**31) - 1),
            "random_schedule_seed",
        ),
        (lambda: UnionFindDecoder.from_dem(_ENCODING_DEM, method="fast"), "method"),
        (lambda: RelayBpDecoder.from_dem(_ENCODING_DEM, alpha=-0.1), "alpha"),
        (lambda: RelayBpDecoder.from_dem(_ENCODING_DEM, alpha=float("nan")), "alpha"),
        (lambda: RelayBpDecoder.from_dem(_ENCODING_DEM, seed=-1), "seed"),
        (lambda: MinSumBpDecoder.from_dem(_ENCODING_DEM, max_iter=-1), "max_iter"),
        (lambda: MinSumBpDecoder.from_dem(_ENCODING_DEM, alpha=-0.1), "alpha"),
        (lambda: PyMatchingDecoder.from_dem(_ENCODING_DEM, error_probability=0.0), "error_probability"),
        (lambda: PyMatchingDecoder.from_dem(_ENCODING_DEM, error_probability=1.0), "error_probability"),
        (lambda: PyMatchingDecoder.from_dem(_ENCODING_DEM, error_probability=1.1), "error_probability"),
        (lambda: FusionBlossomDecoder.from_dem(_ENCODING_DEM, solver_type="parallel"), "solver_type"),
        (lambda: FusionBlossomDecoder.from_dem(_ENCODING_DEM, solver_type="fast"), "solver_type"),
    ],
)
def test_invalid_dem_tuning_names_parameter(build: Callable[[], object], parameter: str) -> None:
    with pytest.raises(ValueError, match=parameter):
        build()


@pytest.mark.parametrize("decoder_type", [decoder_type for _, decoder_type in _FAMILY_DECODERS])
def test_decoder_type_still_accepts_all_five_family_values(decoder_type: str) -> None:
    decoder = DemAwareDecoder.from_dem(_ENCODING_DEM, decoder_type=decoder_type)
    assert decoder.decode_syndrome([0, 1]).observable_flips.mask == 1


def test_legacy_measurement_protocol_decoders_keep_decode() -> None:
    assert callable(MWPM2D.decode)
    assert callable(DummyDecoder.decode)


# Every name `create_observable_decoder` accepts must also classify here. Add to
# both places when adding a decoder; the two lists drifted apart before.
@pytest.mark.parametrize(
    ("decoder_type", "requirement"),
    [
        ("pymatching", "graphlike"),
        ("fusion_blossom", "graphlike"),
        ("k_mwpm", "graphlike"),
        ("windowed", "graphlike"),
        ("beamsearch", "graphlike"),
        ("belief_matching", "graphlike"),
        ("belief_matching_correlated", "graphlike"),
        ("belief_matching_mgbp", "graphlike"),
        ("belief_matching_hybrid:inner=pymatching", "graphlike"),
        ("tesseract", "any"),
        ("tesseract_trellis", "any"),
        ("guided-frontier-rust", "any"),
        ("astar", "any"),
        ("bp_osd", "any"),
        ("bp_lsd", "any"),
        ("belief_find", "any"),
        ("union_find", "any"),
        ("relay_bp", "any"),
        ("min_sum_bp", "any"),
        ("mwpf", "any"),
        ("pecos_uf:bp", "graphlike"),
    ],
)
def test_registry_names_have_a_dem_requirement(decoder_type: str, requirement: str) -> None:
    assert decoder_dem_requirement(decoder_type) == requirement


@pytest.mark.parametrize(
    ("spec", "requirement"),
    [
        pytest.param("perturbed", "graphlike", id="default-inner-pymatching"),
        pytest.param("perturbed:K=5,inner=pymatching", "graphlike", id="matching-inner"),
        pytest.param("perturbed:K=5,inner=tesseract", "any", id="hyperedge-inner"),
        pytest.param("perturbed:K=5,inner=bp_osd", "any", id="check-matrix-inner"),
    ],
)
def test_perturbed_requirement_follows_its_inner_decoder(spec: str, requirement: str) -> None:
    # "perturbed" wraps an arbitrary inner decoder, so a fixed classification
    # would be wrong for half its uses.
    assert decoder_dem_requirement(spec) == requirement


def test_unknown_decoder_still_raises() -> None:
    with pytest.raises(ValueError, match="Unknown decoder type"):
        decoder_dem_requirement("not_a_decoder")


@pytest.mark.parametrize("ranking_mode", ["mass", "future_detcost", "future_active_detcost"])
def test_tesseract_trellis_probability_and_decoding_paths(ranking_mode: str) -> None:
    """All decoding paths retain the upstream posterior and input order."""
    decoder = TesseractTrellisDecoder.from_dem(
        "error(0.1) D0\nerror(0.2) D0 L0\n",
        ranking_mode=ranking_mode,
    )
    fired = decoder.decode_from_defects([0])
    assert fired.observable_flips.mask == 1
    assert fired.observable_probability == pytest.approx(0.18 / 0.26, abs=1e-12)
    assert fired.low_confidence is False
    quiet = decoder.decode_from_defects([])
    assert quiet.observable_flips.mask == 0
    assert quiet.observable_probability == pytest.approx(0.02 / 0.74, abs=1e-12)
    assert quiet.low_confidence is False
    dense = decoder.decode_syndrome([1])
    assert dense.observable_flips == fired.observable_flips
    assert dense.observable_probability == fired.observable_probability
    assert dense.low_confidence == fired.low_confidence
    for name in ("num_states_expanded", "num_states_merged", "max_beam_size_seen", "max_frontier_width_seen"):
        assert getattr(dense, name) == getattr(fired, name)
    syndromes = [[1], [0], [0], [1], [0], [1]]
    fields = (
        "observable_probability",
        "low_confidence",
        "num_states_expanded",
        "num_states_merged",
        "max_beam_size_seen",
        "max_frontier_width_seen",
    )
    expected = [decoder.decode_syndrome(row) for row in syndromes]
    for workers in (None, 1, 2):
        results = decoder.decode_batch(syndromes, num_workers=workers)
        assert [r.observable_flips.mask for r in results] == [e.observable_flips.mask for e in expected]
        for result, sequential in zip(results, expected, strict=True):
            for name in fields:
                assert getattr(result, name) == getattr(sequential, name), name
    assert decoder.num_detectors == 1
    assert decoder.num_errors == 2
    assert decoder.num_observables == 1
    assert "TesseractTrellisDecoder" in repr(decoder)
    assert "TesseractTrellisResult" in repr(fired)
    with pytest.raises(AttributeError, match="decode_syndrome"):
        decoder.decode([1])


def test_tesseract_argument_errors_are_value_errors_on_both_paths() -> None:
    """A rejected tuning value is a ValueError whether it is caught at the
    binding or by the engine, for the class and the spec factory alike."""
    dem = "error(0.1) D0 L0\n"
    for build, parameter in (
        (lambda: TesseractTrellisDecoder.from_dem(dem, beam_width=0), "beam_width"),
        (lambda: TesseractTrellisDecoder.from_dem(dem, beam_eps=-0.1), "beam_eps"),
        (lambda: TesseractTrellisDecoder.from_dem(dem, beam_eps=1.0), "beam_eps"),
        (
            lambda: TesseractTrellisDecoder.from_dem(dem, future_detcost_scale=float("nan")),
            "future_detcost_scale",
        ),
        (lambda: TesseractDecoder.from_dem(dem, det_beam=0), "det_beam"),
        (lambda: TesseractDecoder.from_dem(dem, det_penalty=-0.1), "det_penalty"),
        (lambda: tesseract_trellis(beam_eps=1.0), "beam_eps"),
    ):
        with pytest.raises(ValueError, match=parameter):
            build()
    # A repeated detector index is malformed input for both decoders, on the
    # single-shot path and on the batch path alike.
    for decoder in (
        TesseractTrellisDecoder.from_dem("error(0.1) D0\nerror(0.2) D0 L0\n"),
        TesseractDecoder.from_dem("error(0.1) D0\nerror(0.2) D0 L0\n"),
    ):
        with pytest.raises(ValueError, match="repeated"):
            decoder.decode_from_defects([0, 0])
    trellis = TesseractTrellisDecoder.from_dem("error(0.1) D0 L0\n")
    with pytest.raises(ValueError, match="out of range"):
        trellis.decode_syndrome([0, 1])
    with pytest.raises(ValueError, match="out of range"):
        trellis.decode_batch([[0, 1]], num_workers=1)


def test_tesseract_trellis_surfaces_observable_limit() -> None:
    """Syntax errors use ValueError; upstream observable limits use RuntimeError."""
    with pytest.raises(ValueError, match="Invalid DEM syntax:"):
        TesseractDecoder.from_dem("not a detector error model")
    with pytest.raises(RuntimeError, match="at most one observable"):
        TesseractTrellisDecoder.from_dem("error(0.1) D0 L0\nerror(0.2) D1 L1\n")


def test_tesseract_merge_errors_override() -> None:
    """Disabling merging preserves duplicate nonzero mechanisms."""
    dem = "error(0.1) D0 L0\nerror(0.1) D0 L0\n"
    # Both wraps count flattened-DEM mechanisms, so merging shows in the
    # decode, not the count: one trellis layer instead of two expands fewer
    # states, and the A* cost is -ln(p / (1 - p)) with p = 0.18 merged
    # versus a single p = 0.1 mechanism unmerged.
    trellis_merged = TesseractTrellisDecoder.from_dem(dem)
    trellis_unmerged = TesseractTrellisDecoder.from_dem(dem, merge_errors=False)
    assert trellis_merged.num_errors == trellis_unmerged.num_errors == 2
    assert (
        trellis_unmerged.decode_from_defects([0]).num_states_expanded
        > trellis_merged.decode_from_defects([0]).num_states_expanded
    )
    merged = TesseractDecoder.from_dem(dem)
    unmerged = TesseractDecoder.from_dem(dem, merge_errors=False)
    assert merged.num_errors == unmerged.num_errors == 2
    assert merged.decode_from_defects([0]).cost == pytest.approx(math.log(0.82 / 0.18), abs=1e-12)
    assert unmerged.decode_from_defects([0]).cost == pytest.approx(math.log(0.9 / 0.1), abs=1e-12)


def test_relay_dem_max_iter_removed() -> None:
    from pecos_rslib.decoders import DemAwareDecoder

    with pytest.raises(TypeError, match="max_iter"):
        RelayBpDecoder.from_dem(_ENCODING_DEM, max_iter=5)
    with pytest.raises(ValueError, match=r"no max_iter.*pre_iter / set_max_iter"):
        DemAwareDecoder.from_dem(_ENCODING_DEM, "relay_bp", max_iter=5)
    assert DemAwareDecoder.from_dem(_ENCODING_DEM, "relay_bp")


@pytest.mark.parametrize("decoder_class", [RelayBpDecoder, MinSumBpDecoder])
def test_relay_family_dem_tuning_is_keyword_only(decoder_class) -> None:
    with pytest.raises(TypeError):
        decoder_class.from_dem(_ENCODING_DEM, None, 100)
    assert decoder_class.from_dem(_ENCODING_DEM, error_rate=0.1, alpha=0.8)


@pytest.mark.parametrize(("decoder_class", "family"), [(RelayBpDecoder, "relay_bp"), (MinSumBpDecoder, "min_sum_bp")])
@pytest.mark.parametrize("rate", [-0.1, 1.1, float("nan"), float("inf")])
def test_relay_family_dem_rate_errors_name_error_rate(decoder_class, family: str, rate: float) -> None:
    from pecos_rslib.decoders import DemAwareDecoder

    with pytest.raises(ValueError, match="error_rate"):
        decoder_class.from_dem(_ENCODING_DEM, error_rate=rate)
    with pytest.raises(ValueError, match="error_rate"):
        DemAwareDecoder.from_dem(_ENCODING_DEM, family, error_rate=rate)


@pytest.mark.parametrize(("decoder_class", "family"), [(RelayBpDecoder, "relay_bp"), (MinSumBpDecoder, "min_sum_bp")])
def test_relay_family_dem_syndrome_errors_are_value_errors(decoder_class, family: str) -> None:
    from pecos_rslib.decoders import DemAwareDecoder

    dem = "error(0.1) D0 L0\n"
    for decoder in [decoder_class.from_dem(dem), DemAwareDecoder.from_dem(dem, family)]:
        with pytest.raises(ValueError, match=r"syndrome.*2"):
            decoder.decode_syndrome([2])


def test_min_sum_dem_zero_iterations_is_value_error() -> None:
    from pecos_rslib.decoders import DemAwareDecoder

    with pytest.raises(ValueError, match=r"max_iter.*0"):
        MinSumBpDecoder.from_dem(_ENCODING_DEM, max_iter=0)
    with pytest.raises(ValueError, match=r"max_iter.*0"):
        DemAwareDecoder.from_dem(_ENCODING_DEM, "min_sum_bp", max_iter=0)


def test_union_find_dem_rejects_unused_max_iter() -> None:
    from pecos_rslib.decoders import DemAwareDecoder

    with pytest.raises(ValueError, match=r"union_find.*max_iter.*5"):
        DemAwareDecoder.from_dem(_ENCODING_DEM, "union_find", max_iter=5)
    assert DemAwareDecoder.from_dem(_ENCODING_DEM, "union_find")
