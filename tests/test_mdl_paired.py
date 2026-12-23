"""Scores paired by task (scripts/arc/mdl_paired.py): shares of test inputs, either answer counts, and the interval covers a known difference."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/arc"))
import mdl_paired as m  # noqa: E402


def test_a_task_counts_its_test_inputs_and_either_answer():
    two = lambda a, b: {"attempt_1": a, "attempt_2": b}  # noqa: E731
    got = m.by_task({"b": [two([[1]], [[2]])], "a": [two([[1]], [[2]]), two([[3]], [[4]])]}, {"a": [[[2]], [[5]]], "b": [[[1]]]})
    assert got.tolist() == [0.5, 1.0]
    with pytest.raises(ValueError):
        m.by_task({"a": [two([[1]], [[2]])]}, {"a": [[[2]], [[5]]]})


def test_the_interval_is_paired():
    rng = np.random.default_rng(0)
    b = (rng.random(400) < 0.5).astype(float)
    a = np.where(rng.random(400) < 0.1, 1.0, b)
    mean, low, high = m.difference(a, b)
    assert low > 0 and low < mean < high and high - low < 6 and m.difference(a, a) == [0, 0, 0]
