"""Where answers go wrong (scripts/arc/mdl_mask.py): the colours the demonstrations show, and answers put together from cells and colours."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "arc"))
import mdl_mask as m  # noqa: E402


def task(*pairs):
    return {"train": [{"input": x, "output": y} for x, y in pairs]}


def test_colours_the_demonstrations_show():
    assert m.colours_of(task(([[0, 1]], [[4, 1]]), ([[2, 0]], [[2, 4]]))) == ("one", 4)
    assert m.colours_of(task(([[1, 2, 5]], [[3, 4, 5]]), ([[1, 0, 0]], [[3, 0, 0]]))) == ("map", {1: 3, 2: 4})
    assert m.colours_of(task(([[1, 1]], [[3, 4]]))) is None and m.colours_of(task(([[1, 1]], [[1, 1]]))) is None
    assert m.keeps_size(task(([[1]], [[2]]))) and not m.keeps_size(task(([[1]], [[2, 2]])))


def test_answers_that_change_the_same_cells_vote_together():
    x = np.array([[0, 1, 2]])
    a, b, c, d = (np.array([g]) for g in ([5, 1, 2], [6, 1, 2], [0, 7, 7], [0, 1, 9]))
    first, second = m.divided(x, [c, a, b, d], [3, 2, 2, 1], ("one", 4))
    assert first.tolist() == [[4, 1, 2]] and second.tolist() == [[0, 4, 4]]
    first, second = m.divided(x, [c, a, b, d], [3, 2, 2, 1], ("map", {1: 8, 2: 9}))
    assert first.tolist() == a.tolist() and second.tolist() == [[0, 8, 9]]    # the map says nothing about 0: the model's own colour stays
    assert [g.tolist() for g in m.divided(x, [c, np.array([[1]])], [3, 9], None)] == [c.tolist()]
