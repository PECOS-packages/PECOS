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
    # Selene reports a failed operation through its shot error channel.
    with pytest.raises(SelenePanicError, match=r"RZ exceeds injection capacity .*max_non_clifford=0.*MastPlugin"):
        list(runner.run(MastPlugin(max_non_clifford=0), n_qubits=1))
