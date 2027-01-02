# Copyright 2026 The PECOS Developers

"""Typed decoder-spec factory tests."""

from collections.abc import Callable

import pytest
from pecos_rslib.decoders import (
    DecoderSpec,
    astar,
    astar_full,
    beamsearch,
    belief_find,
    belief_matching,
    bp_lsd,
    bp_osd,
    ensemble,
    fusion_blossom,
    guided_frontier_rust,
    k_mwpm,
    min_sum_bp,
    mwpf,
    pecos_uf,
    perturbed,
    perturbed_fb_corr,
    pymatching,
    relay_bp,
    tesseract,
    tesseract_trellis,
    union_find,
    windowed,
)

FactoryCase = tuple[str, Callable[[], DecoderSpec]]


FACTORY_CASES: list[FactoryCase] = [
    ("pymatching", lambda: pymatching(correlated=False, error_probability=0.1)),
    (
        "tesseract",
        lambda: tesseract(
            preset="accurate",
            det_beam=32,
            beam_climbing=True,
            verbose=False,
            no_revisit_dets=True,
            pqlimit=1000,
            det_penalty=0.25,
            merge_errors=False,
        ),
    ),
    (
        "tesseract_trellis",
        lambda: tesseract_trellis(
            beam_width=32,
            beam_eps=0.01,
            future_detcost_scale=1.5,
            verbose=True,
            merge_errors=False,
            ranking_mode="future_active_detcost",
        ),
    ),
    (
        "bp_osd",
        lambda: bp_osd(
            error_rate=0.05,
            max_iter=50,
            bp_schedule="serial_relative",
            ms_scaling_factor=0.75,
            osd_order=2,
            random_schedule_seed=7,
        ),
    ),
    (
        "bp_lsd",
        lambda: bp_lsd(
            error_rate=0.04,
            max_iter=60,
            bp_schedule="serial",
            ms_scaling_factor=0.8,
            lsd_order=3,
            bits_per_step=2,
            random_schedule_seed=9,
        ),
    ),
    ("fusion_blossom", lambda: fusion_blossom(correlated=True, solver="serial")),
    (
        "relay_bp",
        lambda: relay_bp(
            error_rate=0.03,
            alpha=0.9,
            alpha_iteration_scaling_factor=0.95,
            gamma0=0.6,
            pre_iter=40,
            num_sets=20,
            set_max_iter=30,
            gamma_dist_interval=(-0.1, 0.4),
            stopping_criterion=2,
            seed=11,
        ),
    ),
    ("min_sum_bp", lambda: min_sum_bp(error_rate=0.02, max_iter=80, alpha=0.7)),
    ("pecos_uf", lambda: pecos_uf(preset="balanced")),
    ("belief_matching", lambda: belief_matching(mode="matching_graph_bp")),
    (
        "windowed",
        lambda: windowed(
            step=5,
            buffer=7,
            inner=pymatching(correlated=False),
        ),
    ),
    (
        "mwpf",
        lambda: mwpf(
            solver="bp_hybrid",
            cluster_node_limit=75,
            timeout=0.5,
            only_solve_primal_once=True,
        ),
    ),
    (
        "perturbed",
        lambda: perturbed(inner=pecos_uf(preset="fast"), k=7, sigma=0.3, seed=12),
    ),
    (
        "beamsearch",
        lambda: beamsearch(
            beam_width=8,
            sigma=0.2,
            seed=13,
            step=3,
            buffer=4,
            commit_weight_max=1.5,
            phase2=pecos_uf(preset="balanced"),
        ),
    ),
    (
        "ensemble",
        lambda: ensemble(pymatching(correlated=True), pecos_uf(preset="fast")),
    ),
    ("k_mwpm", lambda: k_mwpm(k=4)),
    ("astar", astar),
    ("astar_full", astar_full),
    ("union_find", union_find),
    ("belief_find", belief_find),
    ("perturbed_fb_corr", lambda: perturbed_fb_corr(k=8, sigma=0.25, seed=14)),
]


@pytest.mark.parametrize(("family", "factory"), FACTORY_CASES)
def test_every_factory_is_an_equal_immutable_value(family: str, factory: Callable[[], DecoderSpec]) -> None:
    """Each factory preserves its knobs in equality and a useful representation."""
    first = factory()
    second = factory()

    assert isinstance(first, DecoderSpec)
    assert first.family == family
    assert first == second
    assert family in repr(first)
    with pytest.raises(AttributeError):
        first.extra_attribute = True


def test_pymatching_requires_correlated_argument() -> None:
    """The ambiguous correlated-matching default is deliberately forbidden."""
    with pytest.raises(TypeError, match="correlated"):
        pymatching()


@pytest.mark.parametrize(
    ("factory", "parameter", "bad_value"),
    [
        (lambda: tesseract(preset="turbo"), "preset", "turbo"),
        (lambda: tesseract_trellis(ranking_mode="best"), "ranking_mode", "best"),
        (lambda: bp_osd(bp_schedule="random"), "bp_schedule", "random"),
        (lambda: fusion_blossom(solver="distributed"), "solver", "distributed"),
        (lambda: pecos_uf(preset="slow"), "preset", "slow"),
        (lambda: belief_matching(mode="hybrid"), "mode", "hybrid"),
        (lambda: mwpf(solver="exact"), "solver", "exact"),
        (
            lambda: relay_bp(stopping_criterion="eventually"),
            "stopping_criterion",
            "eventually",
        ),
    ],
)
def test_enum_validation_names_parameter_and_bad_value(
    factory: Callable[[], DecoderSpec], parameter: str, bad_value: str
) -> None:
    """Enum validation errors identify both the input and its accepted domain."""
    with pytest.raises(ValueError, match="accepted") as error:
        factory()
    message = str(error.value)
    assert parameter in message
    assert bad_value in message
    assert "accepted" in message


@pytest.mark.parametrize(
    "factory",
    [
        lambda: pymatching(correlated=True, error_probability=1.5),
        lambda: k_mwpm(k=0),
        lambda: tesseract_trellis(beam_width=0),
        lambda: tesseract_trellis(beam_width=-1),
        lambda: tesseract_trellis(beam_eps=-0.1),
        lambda: tesseract_trellis(beam_eps=float("nan")),
        lambda: tesseract_trellis(future_detcost_scale=float("inf")),
        lambda: perturbed(sigma=-0.1),
        lambda: windowed(step=-1, buffer=1, inner=pecos_uf()),
        lambda: relay_bp(stopping_criterion=0),
    ],
)
def test_numeric_domain_errors_are_value_errors(
    factory: Callable[[], DecoderSpec],
) -> None:
    """Correctly typed but out-of-domain values do not leak conversion errors."""
    with pytest.raises(ValueError, match="accepted|must be"):
        factory()


def test_nested_specs_require_decoder_spec_values() -> None:
    """PyO3 extraction reports wrong nested-object types as TypeError."""
    with pytest.raises(TypeError):
        windowed(inner="pecos_uf", buffer=1, step=1)
    with pytest.raises(TypeError):
        ensemble(pymatching(correlated=True), "relay_bp")


@pytest.mark.parametrize(
    ("legacy", "typed"),
    [
        ("pymatching", pymatching(correlated=True)),
        ("pymatching_uncorrelated", pymatching(correlated=False)),
        ("tesseract", tesseract(preset="fast")),
        ("tesseract_trellis", tesseract_trellis()),
        ("k_mwpm:K=4", k_mwpm(k=4)),
        ("astar", astar()),
        ("astar_full", astar_full()),
        ("fusion_blossom", fusion_blossom()),
        ("fusion_blossom_serial", fusion_blossom(solver="serial")),
        ("fusion_blossom_parallel", fusion_blossom(solver="parallel")),
        (
            "fusion_blossom_correlated",
            fusion_blossom(correlated=True, solver="serial"),
        ),
        (
            "perturbed_fb_corr:K=8,sigma=0.25,seed=14",
            perturbed_fb_corr(k=8, sigma=0.25, seed=14),
        ),
        ("bp_osd", bp_osd()),
        ("bp_lsd", bp_lsd()),
        ("belief_find", belief_find()),
        ("union_find", union_find()),
        ("guided-frontier-rust", guided_frontier_rust()),
        ("relay_bp", relay_bp()),
        ("min_sum_bp", min_sum_bp()),
        ("pecos_uf", pecos_uf()),
        ("pecos_uf:balanced", pecos_uf(preset="balanced")),
        ("pecos_uf:accurate", pecos_uf(preset="accurate")),
        ("pecos_uf:bp", pecos_uf(preset="bp")),
        ("pecos_uf:bp_serial", pecos_uf(preset="bp_serial")),
        ("belief_matching", belief_matching()),
        ("belief_matching_correlated", belief_matching(mode="correlated")),
        (
            "belief_matching_mgbp",
            belief_matching(mode="matching_graph_bp"),
        ),
        (
            "windowed:step=5,buf=5,inner=pecos_uf",
            windowed(step=5, buffer=5, inner=pecos_uf()),
        ),
        ("mwpf", mwpf()),
        (
            "mwpf:c=25,t=0.5,once=true,solver=bp",
            mwpf(
                solver="bp_hybrid",
                cluster_node_limit=25,
                timeout=0.5,
                only_solve_primal_once=True,
            ),
        ),
        ("perturbed", perturbed()),
        (
            "perturbed:K=7,sigma=0.3,seed=12,inner=pecos_uf",
            perturbed(inner=pecos_uf(), k=7, sigma=0.3, seed=12),
        ),
        ("beamsearch", beamsearch()),
        (
            "beamsearch:K=8,sigma=0.2,seed=13,step=3,buf=4,wmax=1.5",
            beamsearch(
                beam_width=8,
                sigma=0.2,
                seed=13,
                step=3,
                buffer=4,
                commit_weight_max=1.5,
            ),
        ),
        (
            "ensemble:pymatching,relay_bp",
            ensemble(pymatching(correlated=True), relay_bp()),
        ),
    ],
)
def test_legacy_parse_matches_typed_factory(legacy: str, typed: DecoderSpec) -> None:
    """Factories construct the same Rust values as counterpart legacy strings."""
    assert DecoderSpec.parse(legacy) == typed


def test_parse_errors_preserve_rust_messages() -> None:
    """The static adapter exposes the strict Rust parser as ValueError."""
    with pytest.raises(ValueError, match="unknown parameter 'unknown'"):
        DecoderSpec.parse("windowed:unknown=1")


@pytest.mark.parametrize(
    ("spec", "history_dependent", "wall_clock_dependent"),
    [
        (relay_bp(), False, False),
        (mwpf(timeout=0.5), False, True),
        (mwpf(), False, False),
        (ensemble(pymatching(correlated=True), bp_osd(bp_schedule="serial")), True, False),
        (bp_osd(bp_schedule="serial"), True, False),
    ],
)
def test_execution_traits(spec: DecoderSpec, history_dependent: bool, wall_clock_dependent: bool) -> None:
    """Execution-trait properties reflect the recursively computed Rust values."""
    assert spec.history_dependent is history_dependent
    assert spec.wall_clock_dependent is wall_clock_dependent


def test_nested_composite_propagates_wall_clock_dependency() -> None:
    """Nested composite factories preserve transitive execution traits."""
    spec = windowed(inner=perturbed(inner=mwpf(timeout=1.0)), buffer=1, step=1)

    assert spec.history_dependent is False
    assert spec.wall_clock_dependent is True


def test_equal_specs_are_usable_as_dict_keys() -> None:
    first = pymatching(correlated=True)
    second = pymatching(correlated=True)
    assert first == second
    assert hash(first) == hash(second)
    assert len({first, second}) == 1
    assert {first: "value"}[second] == "value"


def test_repr_names_the_real_factory_callable() -> None:
    spec = pymatching(correlated=True)
    assert repr(spec) == "pymatching(correlated=True)"
    assert "DecoderSpec." not in repr(spec)
    nested = ensemble(pymatching(correlated=False), relay_bp())
    assert "DecoderSpec." not in repr(nested)


def test_hybrid_repr_does_not_inline_the_embedded_dem() -> None:
    dem = "error(0.1) D0 L0\n" * 200
    spec = DecoderSpec.parse(f"belief_matching_hybrid:{dem}")
    assert "error(0.1)" not in repr(spec)
    assert "bytes>" in repr(spec)


def test_guided_frontier_sectors() -> None:
    auto = guided_frontier_rust()
    all_target = guided_frontier_rust(helper_detectors=[])
    explicit = guided_frontier_rust(helper_detectors=[0, 2])
    assert auto.family == "guided-frontier-rust"
    assert auto != all_target
    assert explicit != all_target
    assert repr(explicit) == "guided_frontier_rust(helper_detectors=[0, 2])"


def test_seed_accepts_the_full_u64_range() -> None:
    spec = perturbed(seed=2**64 - 1)
    assert f"seed={2**64 - 1}" in repr(spec)
    with pytest.raises(OverflowError):
        relay_bp(seed=-1)


def test_stopping_criterion_rejects_bool() -> None:
    with pytest.raises(ValueError, match="stopping_criterion"):
        relay_bp(stopping_criterion=True)


@pytest.mark.parametrize(
    "keyword",
    [
        "mode",
        "seam",
        "ext",
        "core_extend",
        "wmax",
        "commit_weight_max",
        "sandwich_phase2",
    ],
)
def test_11_windowed_rejects_removed_keywords(keyword: str) -> None:
    """Removed options fail at the Python call boundary."""
    with pytest.raises(TypeError, match="unexpected keyword"):
        windowed(inner=pecos_uf(), buffer=1, step=1, **{keyword: 1})


def test_11_windowed_requires_inner_buffer_and_step() -> None:
    """The inner decoder, forward context, and commit step have no defaults."""
    with pytest.raises(TypeError, match="inner"):
        windowed(buffer=1, step=1)
    with pytest.raises(TypeError, match="buffer"):
        windowed(inner=pecos_uf(), step=1)
    with pytest.raises(TypeError, match="step"):
        windowed(inner=pecos_uf(), buffer=1)
    with pytest.raises(ValueError, match="step.*positive integers"):
        windowed(inner=pecos_uf(), buffer=1, step=0)
    with pytest.raises(ValueError, match="windowed requires step"):
        DecoderSpec.parse("windowed:buffer=1,inner=pecos_uf")
    with pytest.raises(ValueError, match="step must be at least 1"):
        DecoderSpec.parse("windowed:step=0,buffer=1,inner=pecos_uf")
    assert beamsearch(phase2=pecos_uf(), commit_weight_max=2.5).family == "beamsearch"


def test_windowed_logical_subgraph_requires_positive_step() -> None:
    """The standalone wrapper rejects omitted and zero steps, even for empty models."""
    from pecos_rslib.qec import WindowedLogicalSubgraphDecoder

    with pytest.raises(TypeError, match="step"):
        WindowedLogicalSubgraphDecoder("", [], buffer=1)
    with pytest.raises(TypeError, match="buffer"):
        WindowedLogicalSubgraphDecoder("", [], step=1)
    with pytest.raises(ValueError, match="step must be at least 1"):
        WindowedLogicalSubgraphDecoder("", [], step=0, buffer=1)


@pytest.mark.parametrize("probability", [0.005, 0.001])
@pytest.mark.parametrize("inner", [pecos_uf(), pymatching(correlated=False), pymatching(correlated=True)])
def test_8_windowed_paired_acceptance(probability: float, inner: DecoderSpec) -> None:
    """At buffer=d, paired excess failures stay within three counting deviations."""
    import math

    import stim
    from pecos_rslib.qec import ParsedDem

    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=18,
        after_clifford_depolarization=probability,
        before_round_data_depolarization=probability,
        before_measure_flip_probability=probability,
        after_reset_flip_probability=probability,
    )
    dem = str(circuit.detector_error_model(decompose_errors=True).flattened())
    sampler = ParsedDem.from_string(dem).to_dem_sampler()
    batch = sampler.sample_batch(20000, seed=1234)
    repeated = sampler.sample_batch(20000, seed=1234)
    assert batch.detector_events() == repeated.detector_events(), "seeded detector samples must repeat"
    assert batch.observable_flips() == repeated.observable_flips(), "seeded observable samples must repeat"
    truth = [batch.get_observable_flips(i).mask for i in range(batch.num_shots)]
    monolithic = batch.decode(dem, inner, workers=1, predictions=True)
    sequential = batch.decode(dem, windowed(inner=inner, step=5, buffer=5), workers=1, predictions=True)
    # The batch API raises on any decode error, so reaching scoring requires zero errors.
    assert monolithic.predictions is not None
    assert sequential.predictions is not None
    a = b = 0
    for expected, full, partial in zip(truth, monolithic.predictions, sequential.predictions, strict=True):
        a += partial != expected and full == expected
        b += full != expected and partial == expected
    print(f"window acceptance: p={probability}, inner={inner!r}, a={a}, b={b}, decode_errors=0")
    assert a - b <= 3 * math.sqrt(a + b + 1), f"p={probability}, inner={inner!r}, a={a}, b={b}"


def test_tesseract_trellis_defaults_and_repr() -> None:
    """Omitted options and explicit upstream defaults describe the same decoder."""
    defaults = tesseract_trellis()
    assert defaults == tesseract_trellis(
        beam_width=1024,
        beam_eps=0.0,
        future_detcost_scale=2.0,
        verbose=False,
        merge_errors=True,
        ranking_mode="mass",
    )
    assert defaults == tesseract_trellis(
        beam_width=None,
        beam_eps=None,
        future_detcost_scale=None,
        verbose=None,
        merge_errors=None,
        ranking_mode=None,
    )
    assert repr(defaults) == "tesseract_trellis()"
    assert repr(tesseract_trellis(merge_errors=False)) == "tesseract_trellis(merge_errors=False)"
    assert not defaults.history_dependent
    assert not defaults.wall_clock_dependent


# contract: typed graph policy matches the string grammar and appears only when non-default.
def test_graph_irreducible_policy() -> None:
    spec = pymatching(correlated=True, irreducible="drop")
    assert spec == DecoderSpec.parse("pymatching:irreducible=drop")
    assert repr(spec) == 'pymatching(correlated=True, irreducible="drop")'
    assert "irreducible" not in repr(pymatching(correlated=True))


# contract: every graph builder validates the policy at construction.
@pytest.mark.parametrize(
    "builder",
    [
        lambda **kw: pymatching(correlated=True, **kw),
        fusion_blossom,
        pecos_uf,
        belief_matching,
        k_mwpm,
        astar,
        perturbed_fb_corr,
    ],
)
def test_graph_builders_validate_irreducible(builder: Callable[..., DecoderSpec]) -> None:
    assert 'irreducible="drop"' in repr(builder(irreducible="drop"))
    assert "irreducible" not in repr(builder(irreducible="refuse"))
    with pytest.raises(ValueError, match=r"refuse\|drop"):
        builder(irreducible="unknown")


@pytest.mark.parametrize("factor", [0.0, -1.0, float("nan"), float("inf")])
def test_relay_alpha_iteration_scaling_factor_is_positive(factor: float) -> None:
    with pytest.raises(ValueError, match="alpha_iteration_scaling_factor"):
        relay_bp(alpha_iteration_scaling_factor=factor)


def test_relay_rejects_max_iter_and_is_history_independent() -> None:
    with pytest.raises(TypeError, match="max_iter"):
        relay_bp(max_iter=20)
    spec = relay_bp(pre_iter=8, gamma0=None)
    assert not spec.history_dependent


def test_relay_gamma0_default_matches_parser_and_explicit_value() -> None:
    """The Python factory and feature-independent Rust spec share the default."""
    assert relay_bp() == DecoderSpec.parse("relay_bp")
    assert relay_bp() == relay_bp(gamma0=0.35)
    assert relay_bp() != relay_bp(gamma0=None)
    assert relay_bp() != relay_bp(gamma0=0.65)


def test_relay_gamma0_signature_shows_the_default() -> None:
    """The displayed signature default is the value the factory actually uses."""
    from inspect import signature

    shown = signature(relay_bp).parameters["gamma0"].default
    assert shown == 0.35
    assert relay_bp() == relay_bp(gamma0=shown)
