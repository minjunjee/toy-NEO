"""Replacing codes of a program (scripts/arc/mdl_program_use.py): only the named steps change, the blank never does, nobody gets its own program."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/arc"))
import mdl_program_use as m  # noqa: E402


def test_nobody_gets_itself_and_everybody_gives_once():
    tasks = [f"t{i}" for i in range(17)]
    for seed in range(20):
        to = m.dealt(tasks, np.random.default_rng(seed))
        assert sorted(to) == sorted(to.values()) == sorted(tasks) and all(a != b for a, b in to.items())


def test_the_other_order_moves_every_step():
    for seed in range(20):
        order = m.moved(6, np.random.default_rng(seed))
        assert sorted(order) == list(range(6)) and all(s != i for i, s in enumerate(order))


def test_only_the_named_steps_change():
    own, other = torch.arange(3 * 7 * 2.).view(3, 7, 2), -1 - torch.arange(2 * 7 * 2.).view(2, 7, 2)
    for name, keep in m.conditions(6).items():
        got = m.mixed(own, other, keep)
        assert torch.equal(got[:, 0], own[:, 0]), name
        for s in range(6):
            assert torch.equal(got[:, 1 + s], own[:, 1 + s] if keep[s] else other[[0, 1, 0], 1 + s]), name
    assert m.conditions(6)["step 1 replaced"] == [False] + [True] * 5 and m.conditions(6)["first 0 kept"] == [False] * 6 and m.conditions(6)["first 5 kept"] == m.conditions(6)["step 6 replaced"]


def test_later_codes_are_guessed_from_code_one():
    chosen = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [4, 4, 4], [4, 4, 4], [4, 4, 4]])
    got = m.followers(chosen, 5)
    assert got[0].tolist() == [0, 1, 2, 3, 4] and got[1].tolist() == [1, 4, 4, 4, 4] and got[2].tolist() == [3, 4, 4, 4, 4]
