"""Syndrome extraction reports a misplaced ancilla before it changes the state."""

import pecos_rslib_exp as exp
import pytest

GENERATORS = [[(0, "Z"), (1, "Z")], [(2, "Z"), (3, "Z")]]


@pytest.mark.parametrize(("ancillas", "overlap"), [([0, 4], 0), ([2, 4], 2), ([4, 1], 1)])
def test_ancilla_must_not_be_a_data_qubit_of_any_generator(ancillas, overlap):
    sim = exp.StabMps(5)
    sim.run_1q_gate("X", 0)
    with pytest.raises(ValueError, match=f"ancilla {overlap} is also a data qubit of a generator"):
        sim.extract_syndromes(GENERATORS, ancillas)
    assert sim.extract_syndromes(GENERATORS, [4, 4]) == [True, False]
