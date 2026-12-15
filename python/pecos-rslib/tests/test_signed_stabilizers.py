# Copyright 2026 The PECOS Developers
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.

"""Sparse generator snapshots in X-before-Z order."""

from copy import deepcopy

import pytest
from pecos_rslib import SparseStab


def check_rows(state: SparseStab) -> None:
    """Check alignment with the four-field API and Hermiticity of every row."""
    _, _, xs, zs = state.stabs.get_gens_data()
    rows = state.signed_stabilizers()
    assert len(rows) == state.num_qubits
    for (x, z, phase), old_x, old_z in zip(rows, xs, zs, strict=True):
        assert x == old_x == sorted(set(x))
        assert z == old_z == sorted(set(z))
        assert phase in (0, 1, 2, 3)
        # Taking the adjoint introduces a minus sign per X/Z overlap.
        assert phase % 2 == len(set(x).intersection(z)) % 2


def test_signed_paulis_and_snapshot_independence() -> None:
    state = SparseStab(2)
    for gate, z, phase in (
        ("Init +X", [], 0),
        ("Z", [], 2),
        ("S", [0], 3),
        ("Z", [0], 1),
    ):
        state.run_gate_internal(gate, (0,))
        check_rows(state)
        assert state.signed_stabilizers() == [([0], z, phase), ([], [1], 0)]

    snapshot = state.signed_stabilizers()
    clone = deepcopy(state)
    state.run_gate_internal("Init +Z", (0,))
    assert state.signed_stabilizers() == [([], [0], 0), ([], [1], 0)]
    assert snapshot == clone.signed_stabilizers() == [([0], [0], 1), ([], [1], 0)]
    clone_rows = clone.signed_stabilizers()
    clone_rows[0][0].clear()
    assert clone.signed_stabilizers()[0] == ([0], [0], 1)
    clone.reset()
    assert clone.signed_stabilizers() == state.signed_stabilizers()


@pytest.mark.parametrize("outcome", [0, 1])
def test_signed_bell_and_forced_measurement(outcome: int) -> None:
    state = SparseStab(4)
    state.run_gate_internal("H", (2,))
    state.run_gate_internal("CX", (2, 0))
    state.run_gate_internal("Z", (0,))
    state.run_gate_internal("X", (2,))
    assert state.signed_stabilizers() == [
        ([], [0, 2], 2),
        ([], [1], 0),
        ([0, 2], [], 2),
        ([], [3], 0),
    ]
    check_rows(state)
    state.run_gate_internal("S", (0,))
    assert state.signed_stabilizers()[2] == ([0, 2], [0], 3)
    check_rows(state)
    state.run_gate_internal("S", (2,))
    # -YY = +X(0)X(2)Z(0)Z(2).
    assert state.signed_stabilizers()[2] == ([0, 2], [0, 2], 0)
    check_rows(state)
    assert (
        state.run_gate_internal("MZForced", (0,), {"forced_outcome": outcome})
        == outcome
    )
    check_rows(state)
    assert state.signed_stabilizers()[::2] == [([], [0, 2], 2), ([], [0], 2 * outcome)]


def test_large_sparse_snapshot() -> None:
    size = 16_384
    state = SparseStab(size)
    state.run_gate_internal("H", (size - 1,))
    state.run_gate_internal("CX", (size - 1, 0))
    state.run_gate_internal("Z", (0,))
    rows = state.signed_stabilizers()
    assert len(rows) == size
    assert rows[0] == ([], [0, size - 1], 0)
    assert rows[-1] == ([0, size - 1], [], 2)
    assert all(rows[i] == ([], [i], 0) for i in range(1, size - 1))
