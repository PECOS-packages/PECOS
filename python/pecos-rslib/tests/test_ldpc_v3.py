# Copyright 2026 The PECOS Developers
# Licensed under the Apache License, Version 2.0

"""Contracts for the optional native LDPC 3 matrix decoders."""

import os

import pytest
from pecos_rslib import decoders

if not hasattr(decoders, "LdpcV3Decoder"):
    if os.environ.get("PECOS_BUILD_LDPC_V3") == "1":
        pytest.fail("LDPC 3 was requested but the native bindings are missing")
    pytest.skip("requires the ldpc-v3 build feature", allow_module_level=True)

ALGORITHMS = ("vibe", "bp", "bp_osd", "bp_lsd")


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_matrix_single_and_batch(algorithm: str) -> None:
    matrix = decoders.SparseMatrix.from_coo(2, 3, [1, 0, 1, 0], [2, 1, 1, 0])
    decoder = decoders.LdpcV3Decoder(matrix, [0.1, 0.1, 0.1], algorithm=algorithm)
    shots = [[1, 0], [0, 0], [0, 1], [1, 1]]
    expected = [[1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 1, 0]]
    assert decoder.decode_batch(shots) == expected
    assert decoder.decode_batch([]) == []
    result = decoder.decode_syndrome(shots[0])
    assert isinstance(result, decoders.LdpcV3Result)
    assert result.decoding == expected[0]
    assert result.converged
    assert result.bp_converged
    assert result.iterations > 0


@pytest.mark.parametrize("algorithm", ["bp_osd", "bp_lsd"])
def test_repair_without_bp(algorithm: str) -> None:
    matrix = decoders.SparseMatrix([[1, 1]])
    decoder = decoders.LdpcV3Decoder(
        matrix, [0.1, 0.01], algorithm=algorithm, max_iterations=0
    )
    result = decoder.decode_syndrome([1])
    assert result.decoding == [1, 0]
    assert result.converged
    assert not result.bp_converged
    assert result.iterations == 0
    dem = "error(0.1) D0 L0\nerror(0.01) D0"
    decoded = decoders.LdpcV3Decoder.from_dem(
        dem, algorithm=algorithm, max_iterations=0
    ).decode_syndrome([1])
    assert list(decoded.observable_flips) == [True]
    assert not decoded.converged  # DEM results retain the pre-repair convention.


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_dem_support_and_wide_observables(algorithm: str) -> None:
    dem = "error(1) D0 L0\nerror(0.1) D1 L65\nerror(0.1) D1 L65\nerror(0) D2"
    decoder = decoders.LdpcV3Decoder.from_dem(dem, algorithm=algorithm)
    assert (decoder.num_detectors, decoder.num_mechanisms, decoder.num_observables) == (
        3,
        4,
        66,
    )
    result = decoder.decode_syndrome([1, 1, 0])
    assert [i for i, bit in enumerate(result.observable_flips) if bit] == [0, 65]
    with pytest.raises(ValueError, match="detector 0"):
        decoder.decode_syndrome([0, 1, 0])


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_dem_checks_parity_after_certain_flips(algorithm: str) -> None:
    dem = "error(1) D0 L0\nerror(0.1) D0 D1 L1"
    decoder = decoders.LdpcV3Decoder.from_dem(dem, algorithm=algorithm)
    with pytest.raises(ValueError, match="must have even parity.*shot XOR"):
        decoder.decode_syndrome([0, 0])
    assert list(decoder.decode_syndrome([1, 0]).observable_flips) == [True, False]


def test_vibe_options_and_bad_inputs() -> None:
    matrix = decoders.SparseMatrix([[1, 1, 0], [0, 1, 1]])
    decoder = decoders.LdpcV3Decoder(
        matrix, 0.1, ensemble_size=2, seed=73, refinement=32
    )
    with pytest.raises(ValueError, match="dimensions"):
        decoder.decode_syndrome([1])
    with pytest.raises(ValueError, match="0 or 1"):
        decoder.decode_batch([[1, 1], [0, 2]])
    assert decoder.decode_syndrome([1, 0]).decoding == [1, 0, 0]
    with pytest.raises(ValueError, match="algorithm"):
        decoders.LdpcV3Decoder(matrix, 0.1, algorithm="unknown")
    with pytest.raises(ValueError, match="Vibe"):
        decoders.LdpcV3Decoder(matrix, 0.1, algorithm="bp_lsd", seed=0)
    with pytest.raises(ValueError, match="refinement"):
        decoders.LdpcV3Decoder(matrix, 0.1, refinement=65536)
    with pytest.raises(ValueError, match="finite"):
        decoders.LdpcV3Decoder(matrix, float("nan"))
