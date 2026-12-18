# Copyright 2026 The PECOS Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exact coherent detector instruments for ideal odd-distance repetition memory.

This experimental generator is specific to single-axis rotations and ideal
commuting parity extraction. A syndrome increment has two complementary error
strings. Keeping their complex amplitudes preserves conditional logical
coherence across rounds. Bit/Rx/ZZ and phase/Rz/XX experiments are Hadamard duals.
"""

from __future__ import annotations

import cmath
import json
import math
from dataclasses import asdict, dataclass, fields
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import pecos as pc
from pecos.experimental.detector_models._numeric import json_digest
from pecos.experimental.detector_models.process import (
    DetectorDef,
    DetectorProcess,
    InstrumentFactor,
    SystemSpec,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

SCHEMA_VERSION = 2


def _distance(distance: int) -> None:
    if type(distance) is not int or not 3 <= distance <= 15 or distance % 2 == 0:
        message = "distance must be odd and between 3 and 15"
        raise ValueError(message)


def _real_angle(value: object) -> float:
    if isinstance(value, (bool, str, bytes, complex)):
        message = "angles must be real radian values"
        raise TypeError(message)
    return float(value)


@dataclass(frozen=True)
class RepetitionConfig:
    """Declare an ideal repetition memory with one rotation per data site/round.

    Angles are radians. ``bit`` means Rx noise, ZZ checks, and Z readout;
    ``phase`` means Rz noise, XX checks, and X readout. These are separate
    protected bases, rather than simultaneous correction of both error axes.
    """

    distance: int = 3
    rounds: int = 3
    basis: str = "bit"
    angles: tuple[float, ...] = (0.6, 0.9, 0.94)

    def __post_init__(self) -> None:
        """Reject unsupported schedules and nonfinite or mismatched angles."""
        _distance(self.distance)
        if type(self.rounds) is not int or self.rounds < 1:
            message = f"rounds must be a positive integer, got {self.rounds!r}"
            raise ValueError(message)
        if self.basis not in ("bit", "phase"):
            message = "basis must be bit or phase"
            raise ValueError(message)
        try:
            angles = tuple(_real_angle(angle) for angle in self.angles)
        except (TypeError, ValueError, OverflowError) as error:
            message = "angles must be real radian values"
            raise ValueError(message) from error
        if len(angles) != self.distance or not all(math.isfinite(angle) for angle in angles):
            message = "provide one finite radian angle per data qubit"
            raise ValueError(message)
        object.__setattr__(self, "angles", angles)

    @property
    def num_detectors(self) -> int:
        """Return the number of increments plus known-zero terminal checks."""
        return (self.distance - 1) * (self.rounds + 1)


def base_angles(distance: int) -> tuple[float, ...]:
    """Interpolate the illustrative (0.6, 0.9, 0.94) spatial angle profile.

    This profile is a reproducible benchmark choice, not a hardware calibration.
    """
    _distance(distance)
    values = []
    for site in range(distance):
        fraction = site / (distance - 1)
        values.append(0.6 + 0.6 * fraction if fraction <= 0.5 else 0.9 + 0.08 * (fraction - 0.5))
    return tuple(values)


def _flatten(values: object) -> Iterator[object]:
    if isinstance(values, (list, tuple)):
        for value in values:
            yield from _flatten(value)
    else:
        yield values


def _binary_array(value: object, dimensions: int) -> pc.Array:
    try:
        result = pc.asarray(value)
    except (TypeError, ValueError) as error:
        message = f"expected a binary array with {dimensions} dimensions"
        raise ValueError(message) from error
    if len(result.shape) != dimensions or any(
        isinstance(bit, (str, bytes, complex)) or bit not in (0, 1) for bit in _flatten(result.tolist())
    ):
        message = f"expected a binary array with {dimensions} dimensions"
        raise ValueError(message)
    return result


def detector_history(checks: object, final_data: object | None = None) -> pc.Array:
    """Convert ordinary checks to round-major binary detector increments.

    The initial syndrome is zero. Ideal final extraction makes the terminal
    boundary zero. Optional final data only verify parity consistency: the raw
    logical readout never affects these detectors or the inferred posterior.
    """
    array = _binary_array(checks, 3)
    shots, rounds, width = array.shape
    if rounds < 1 or width < 1:
        message = "checks require at least one round and one adjacent parity"
        raise ValueError(message)
    histories = array.tolist()
    if final_data is not None:
        final = _binary_array(final_data, 2)
        if final.shape != (shots, width + 1):
            message = "final data must have one value per data qubit and shot"
            raise ValueError(message)
        for history, final_row in zip(histories, final.tolist(), strict=True):
            parity = [int(left) ^ int(right) for left, right in pairwise(final_row)]
            if parity != history[-1]:
                message = "final parity disagrees with ideal extraction; extra final noise is unsupported"
                raise ValueError(message)
    rows = []
    for history in histories:
        previous, row = [0] * width, []
        for syndrome in history:
            row.extend(int(left) ^ int(right) for left, right in zip(syndrome, previous, strict=True))
            previous = syndrome
        rows.append(row + [0] * width)
    if not rows:
        return pc.zeros((0, (rounds + 1) * width), dtype=pc.dtypes.u8)
    return pc.array(rows, dtype=pc.dtypes.u8)


def _log_abs(value: float) -> float:
    return math.log(abs(value)) if value else -math.inf


def _log_add(left: float, right: float) -> float:
    """Return ``log(exp(left) + exp(right))`` without leaving the float range."""
    high, low = max(left, right), min(left, right)
    if high == -math.inf:
        return -math.inf
    return high + math.log1p(math.exp(low - high))


def _round_terms(angles: tuple[float, ...], code: int) -> tuple[tuple[complex, float], ...]:
    """Return the two error alternatives of one increment as (phase, log magnitude).

    Each alternative is a product of ``cos`` and ``-i sin`` factors. The
    magnitude is accumulated in log space so that a product below the float
    range stays distinguishable from an impossible alternative.
    """
    representative = [0]
    for site in range(len(angles) - 1):
        representative.append(representative[-1] ^ ((code >> site) & 1))
    terms = []
    for flipped in (1, 0):
        phase, log_magnitude = 1 + 0j, 0.0
        for angle, bit in zip(angles, representative, strict=True):
            if bit == flipped:
                value, phase = math.sin(angle / 2), phase * -1j
            else:
                value = math.cos(angle / 2)
            phase *= math.copysign(1.0, value)
            log_magnitude += _log_abs(value)
        terms.append((phase, log_magnitude))
    return tuple(terms)


def _log_sum(terms: tuple[tuple[complex, float], ...]) -> tuple[complex, float]:
    """Add complex numbers given as (unit phase, log magnitude), returning the same form."""
    scale = max(log for _, log in terms)
    if scale == -math.inf:
        return 1 + 0j, -math.inf
    total = sum(phase * math.exp(log - scale) for phase, log in terms)
    if not total:
        return 1 + 0j, -math.inf
    return total / abs(total), scale + math.log(abs(total))


def _round_update(
    terms: tuple[tuple[complex, float], ...],
) -> tuple[float, tuple[complex, float], tuple[complex, float], float, float] | None:
    """Return the log probability, normalized alternatives and twirled log weights, or None if impossible.

    The normalized alternatives stay in (phase, log magnitude) form, so their
    ratio survives even when it is below the float range.
    """
    (first_phase, first_log), (complement_phase, complement_log) = terms
    log_probability = _log_add(2 * first_log, 2 * complement_log)
    if log_probability == -math.inf:
        return None
    half = log_probability / 2
    return (
        log_probability,
        (first_phase, first_log - half),
        (complement_phase, complement_log - half),
        2 * first_log - log_probability,
        2 * complement_log - log_probability,
    )


class RepetitionModel:
    """Store a compact round instrument and condition it on ordinary checks.

    Each round has ``2**(distance-1)`` maps on a two-dimensional logical
    reference system, independent of the number of rounds. Queries propagate
    complex logical amplitudes; the canonical comparison propagates twirled
    probabilities. No logical target or initial preparation label is an input.
    Public array properties return copies of the immutable scalar cache.
    """

    __slots__ = ("_amplitudes", "_canonical", "_config", "_probabilities", "_rounds")

    def __init__(self, config: RepetitionConfig) -> None:
        """Construct the exact per-round maps from the declared rotations."""
        self._config = config
        terms = tuple(_round_terms(config.angles, code) for code in range(1 << (config.distance - 1)))
        self._amplitudes = tuple(tuple(phase * math.exp(log) for phase, log in pair) for pair in terms)
        self._rounds = tuple(_round_update(pair) for pair in terms)
        self._refresh_probabilities()

    def _refresh_probabilities(self) -> None:
        probabilities = []
        for first, complement in self._amplitudes:
            probabilities.append(abs(first) ** 2 + abs(complement) ** 2)
            if abs(first.conjugate() * complement + complement.conjugate() * first) > 1e-12:
                message = "round maps are not proportional to isometries"
                raise ValueError(message)
        if not math.isclose(sum(probabilities), 1, abs_tol=1e-12):
            message = "round instrument must preserve trace"
            raise ValueError(message)
        canonical = (
            (0.0, 0.0) if update is None else (math.exp(update[3]), math.exp(update[4])) for update in self._rounds
        )
        self._probabilities, self._canonical = tuple(probabilities), tuple(canonical)

    @property
    def config(self) -> RepetitionConfig:
        """Return the frozen physical and detector configuration."""
        return self._config

    @property
    def delta_operators(self) -> pc.Array:
        """Return the unnormalized maps ``K_delta = a I + b X``."""
        return pc.array(
            [[[first, complement], [complement, first]] for first, complement in self._amplitudes],
            dtype=pc.dtypes.complex128,
        )

    @property
    def syndrome_probabilities(self) -> pc.Array:
        """Return the common coherent and twirled syndrome-increment law."""
        return pc.array(self._probabilities, dtype=pc.dtypes.f64)

    @property
    def canonical_conditional(self) -> pc.Array:
        """Return the twirled logical alternatives conditioned on each increment."""
        return pc.array(self._canonical, dtype=pc.dtypes.f64)

    @property
    def normalized_operators(self) -> pc.Array:
        """Return conditional unitary maps, or zero for impossible increments."""
        operators = []
        for update in self._rounds:
            first, complement = (0j, 0j) if update is None else (phase * math.exp(log) for phase, log in update[1:3])
            operators.append([[first, complement], [complement, first]])
        return pc.array(operators, dtype=pc.dtypes.complex128)

    def query(self, checks: object, final_data: object | None = None) -> dict[str, pc.Array]:
        """Return coherent/twirled logical posteriors and original log evidence.

        ``checks`` has shape ``(shots, rounds, distance-1)``. The logical event
        is the protected-basis final readout at data site zero, XOR the initial
        logical bit, under a syndrome representative whose first bit is zero.
        Only scoring needs that initial bit. The optional final data are used
        solely for parity validation. Impossible histories raise ``ValueError``.
        """
        array = _binary_array(checks, 3)
        expected = (self.config.rounds, self.config.distance - 1)
        if array.shape[1:] != expected:
            message = f"checks must have shape (shots, {expected[0]}, {expected[1]})"
            raise ValueError(message)
        detectors = detector_history(array, final_data)
        enhanced, canonical, joint, canonical_joint, evidence = [], [], [], [], []
        for increments in detectors.tolist():
            # The coherent state is tracked as (phase, log magnitude) per logical
            # alternative and the twirled one as log probabilities.
            coherent, classical = ((1 + 0j, 0.0), (1 + 0j, -math.inf)), (0.0, -math.inf)
            log_evidence = 0.0
            for round_index in range(self.config.rounds):
                start = round_index * expected[1]
                code = sum(bit << site for site, bit in enumerate(increments[start : start + expected[1]]))
                update = self._rounds[code]
                if update is None:
                    message = "observed syndrome has zero probability under the declared model"
                    raise ValueError(message)
                log_probability, first, complement, log_keep, log_flip = update
                log_evidence += log_probability
                (first_phase, first_log), (other_phase, other_log) = first, complement
                (zero_phase, zero_log), (one_phase, one_log) = coherent
                left = _log_sum(
                    ((first_phase * zero_phase, first_log + zero_log), (other_phase * one_phase, other_log + one_log)),
                )
                right = _log_sum(
                    ((other_phase * zero_phase, other_log + zero_log), (first_phase * one_phase, first_log + one_log)),
                )
                norm = _log_add(2 * left[1], 2 * right[1]) / 2
                coherent = ((left[0], left[1] - norm), (right[0], right[1] - norm))
                classical = (
                    _log_add(log_keep + classical[0], log_flip + classical[1]),
                    _log_add(log_flip + classical[0], log_keep + classical[1]),
                )
                total = _log_add(*classical)
                classical = (classical[0] - total, classical[1] - total)
            log_coherent = [2 * log for _, log in coherent]
            total = _log_add(*log_coherent)
            log_posterior = [value - total for value in log_coherent]
            enhanced.append([math.exp(value) for value in log_posterior])
            canonical.append([math.exp(value) for value in classical])
            joint.append([value + log_evidence for value in log_posterior])
            canonical_joint.append([value + log_evidence for value in classical])
            evidence.append(log_evidence)
        outputs = {
            name: pc.array(values, dtype=pc.dtypes.f64) if values else pc.zeros((0, 2), dtype=pc.dtypes.f64)
            for name, values in (
                ("posterior", enhanced),
                ("canonical_posterior", canonical),
                ("log_joint", joint),
                ("canonical_log_joint", canonical_joint),
            )
        }
        outputs["log_evidence"] = pc.array(evidence, dtype=pc.dtypes.f64)
        outputs["detectors"] = detectors
        return outputs

    def canonical_dem(self) -> str:
        """Render the independent Pauli-twirled baseline in ordinary DEM text."""
        config, width = self.config, self.config.distance - 1
        lines = [f"# Independent Pauli twirl: {config.basis} repetition d={config.distance}, rounds={config.rounds}"]
        lines.extend(
            f"detector({round_index}, {site}) D{round_index * width + site}"
            for round_index in range(config.rounds + 1)
            for site in range(width)
        )
        for round_index in range(config.rounds):
            for site, angle in enumerate(config.angles):
                targets = [f"D{round_index * width + check}" for check in (site - 1, site) if 0 <= check < width]
                if site == 0:
                    targets.append("L0")
                lines.append(f"error({math.sin(angle / 2) ** 2:.17g}) {' '.join(targets)}")
        return "\n".join(lines) + "\n"

    def as_detector_process(self) -> DetectorProcess:
        """Export the full logical quantum instrument in the generic schema.

        The reference frame is virtual: no conditional correction or sensor is
        added to the physical experiment. The output keeps the complete logical
        density operator, including off-diagonal coherence, for arbitrary inputs.
        """
        config, width = self.config, self.config.distance - 1
        labels = [format(index, f"0{width}b")[::-1] for index in range(1 << width)]
        outcomes = {
            label: [[[first, complement], [complement, first]]]
            for label, (first, complement) in zip(labels, self._amplitudes, strict=True)
        }
        factors, detectors = [], []
        for round_index in range(config.rounds):
            record = f"increment_{round_index}"
            factors.append(InstrumentFactor(f"quantum_round_{round_index}", ("logical_reference",), outcomes, record))
            detectors.extend(
                DetectorDef(
                    f"D{round_index * width + site}",
                    (record,),
                    {label: int(label[site]) for label in labels},
                    expected_parity=0,
                )
                for site in range(width)
            )
        detectors.extend(
            DetectorDef(f"D{config.rounds * width + site}", (), expected_parity=0) for site in range(width)
        )
        return DetectorProcess(
            (SystemSpec("logical_reference", ("0L", "1L"), {"computational": (0, 1)}, role="memory"),),
            tuple(factors),
            tuple(detectors),
            (),
            {
                "kind": "exact repetition detector instrument in a virtual Pauli reference frame",
                "config": asdict(config),
                "reference": "syndrome representative has first bit zero; no physical correction",
                "validity": "odd distance, single-axis rotations, ideal commuting parity extraction",
                "output": "logical quantum state in the declared syndrome reference frame",
                "measurement_records": "derived adjacent-check changes; no additional sensors",
            },
        )

    def save(self, path: str | Path) -> dict[str, object]:
        """Save a self-contained JSON snapshot with exact complex amplitudes.

        Existing files are never overwritten. Complex numbers are explicit
        ``[real, imag]`` pairs; a SHA256 over the whole canonical manifest
        detects corruption.
        This experimental format does not require NumPy or pickle.
        """
        path = Path(path)
        amplitudes = [[[value.real, value.imag] for value in sector] for sector in self._amplitudes]
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "kind": "repetition_quantum_detector_instrument",
            "config": asdict(self.config),
            "round_amplitudes": amplitudes,
            "model_size": {
                "round_instrument_outcomes": len(amplitudes),
                "logical_dimension": 2,
                "full_history_table_materialized": False,
            },
            "channel_semantics": "K_delta=a_delta I + b_delta X in the logical reference basis",
            "detector_order": "round-major adjacent parity increments, then known-zero terminal boundary",
            "basis_duality": "bit/Rx/ZZ/Zreadout <-> phase/Rz/XX/Xreadout",
            "inference_inputs": ["ordinary check history", "optional final parity consistency check"],
            "no_input": ["preparation label", "target logical-flip label", "leakage flags"],
            "approximations": [],
        }
        manifest["payload_sha256"] = json_digest(manifest)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        return manifest

    @classmethod
    def load(cls, path: str | Path) -> RepetitionModel:
        """Load and validate a snapshot, preserving its saved complex phases.

        Saved amplitudes must match the declared parameters to a relative
        tolerance of 1e-12. Queries use the log-space form of the same maps.
        """
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            message = f"{path}: expected a JSON object at the top level"
            raise ValueError(message)  # noqa: TRY004 - malformed file content, like every other load error
        if (
            manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("kind") != "repetition_quantum_detector_instrument"
        ):
            message = "unsupported compact model schema"
            raise ValueError(message)
        claimed = manifest.pop("payload_sha256", None)
        if claimed is None or json_digest(manifest) != claimed:
            message = f"{path}: compact model payload hash mismatch; the file was modified or truncated after saving"
            raise ValueError(message)
        try:
            amplitudes, config = manifest["round_amplitudes"], manifest["config"]
        except KeyError as error:
            message = f"{path}: compact model is missing field {error.args[0]!r}"
            raise ValueError(message) from error
        if not isinstance(config, dict):
            message = f"{path}: compact model config must be a JSON object"
            raise ValueError(message)  # noqa: TRY004 - malformed file content, like every other load error
        names = {item.name for item in fields(RepetitionConfig)}
        missing, unknown = sorted(names - config.keys()), sorted(config.keys() - names)
        if missing or unknown:
            message = f"{path}: compact model config is missing fields {missing} or has unknown fields {unknown}"
            raise ValueError(message)
        result = cls(RepetitionConfig(**config))
        try:
            saved = tuple(tuple(complex(*value) for value in sector) for sector in amplitudes)
        except (TypeError, ValueError, OverflowError) as error:
            message = "malformed complex amplitude payload"
            raise ValueError(message) from error
        if len(saved) != len(result._amplitudes) or any(len(sector) != 2 for sector in saved):
            message = "compiled amplitude shape differs from declared parameters"
            raise ValueError(message)
        for expected, actual in zip(result._amplitudes, saved, strict=True):
            for left, right in zip(expected, actual, strict=True):
                # Relative, so that tiny amplitudes are compared as strictly as ordinary ones.
                if not cmath.isfinite(right) or not cmath.isclose(left, right, rel_tol=1e-12, abs_tol=0):
                    message = "compiled instrument differs from declared parameters"
                    raise ValueError(message)
        result._amplitudes = saved
        result._refresh_probabilities()
        return result


def build_model(config: RepetitionConfig) -> RepetitionModel:
    """Construct the exact compact model for a supported repetition experiment."""
    return RepetitionModel(config)
