# Copyright 2026 The PECOS Developers
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.

"""Tests for the PECOS Mast Selene plugin."""

import re

import numpy as np
import pytest
from guppylang import guppy
from guppylang.std.angles import pi
from guppylang.std.builtins import result
from guppylang.std.quantum import h, measure, qubit, rz
from pecos_selene_mast import MastPlugin
from selene_sim.build import build
from selene_sim.exceptions import SelenePanicError


def test_mast_init_args() -> None:
    """Only an explicit injection budget is passed to the Rust factory."""
    assert MastPlugin().get_init_args() == []
    assert MastPlugin(random_seed=42).get_init_args() == []
    assert MastPlugin(max_non_clifford=0).get_init_args() == ["0"]
    assert MastPlugin(random_seed=42, max_non_clifford=7).get_init_args() == ["7"]


@pytest.mark.parametrize("value", [True, False, np.bool_(True), 1.5, np.float64(7.0), "7"])
def test_mast_rejects_non_integer_capacity(value: object) -> None:
    """Reject booleans and other non-integers before starting Selene."""
    with pytest.raises(TypeError, match=rf"max_non_clifford must be an integer, got {re.escape(repr(value))}"):
        MastPlugin(max_non_clifford=value)


@pytest.mark.parametrize("value", [np.int64(7), np.uint8(7)])
def test_mast_accepts_numpy_integers(value: object) -> None:
    """NumPy integers are normalized to int."""
    plugin = MastPlugin(max_non_clifford=value)
    assert type(plugin.max_non_clifford) is int
    assert plugin.get_init_args() == ["7"]


@pytest.mark.parametrize("value", [-1, np.int64(-1)])
def test_mast_rejects_negative_capacity(value: object) -> None:
    """The injection budget cannot be negative."""
    with pytest.raises(ValueError, match="max_non_clifford must be non-negative, got -1"):
        MastPlugin(max_non_clifford=value)


def test_mast_injection_capacity_through_selene() -> None:
    """A single non-Clifford RZ needs one injection slot."""

    @guppy
    def main() -> None:
        q = qubit()
        h(q)
        rz(q, pi / 4)
        h(q)
        result("outcome", measure(q).read())

    runner = build(main.compile())
    results = dict(runner.run(MastPlugin(max_non_clifford=1), n_qubits=1))
    assert results["outcome"] in (0, 1)
    # The plugin prints the capacity error to stderr. SelenePanicError.__str__
    # appends that captured stderr to the exception message.
    with pytest.raises(SelenePanicError, match=r"RZ exceeds injection capacity .*max_non_clifford=0.*MastPlugin"):
        list(runner.run(MastPlugin(max_non_clifford=0), n_qubits=1))
