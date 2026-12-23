"""Programs of a NEO on ARC (scripts/arc/mdl_programs.py): the counts are exact, and shared codes count as meaning only when the tasks that
share them are alike."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/arc"))
import mdl_programs as m  # noqa: E402


def test_functions_are_what_a_program_calls_or_hands_on():
    got = m.functions_of("def verify_ab(I: Grid) -> Grid:\n    x0 = lbind(colorcount, I)\n    x1 = fork(add, x0, ONE)\n    O = x1(I)\n    return O\n\ndef other(I):\n    return I\n")
    assert got == {"ab": frozenset({"lbind", "colorcount", "fork", "add"})}
    if m.VERIFIERS.exists():
        real = m.functions_of(m.VERIFIERS.read_text())
        assert len(real) == 400 and all(real.values()) and not any(w.startswith("x") and w[1:].isdigit() for f in real.values() for w in f)


def test_agreement_equals_counting_every_two_pairs():
    rng = np.random.default_rng(0)
    groups = [rng.integers(0, 5, (int(n), 3)) for n in rng.integers(1, 6, 12)]
    same, other = m.agreement(groups)
    slow = [np.mean([(a == b).mean() for i, a in enumerate(g) for b in g[i + 1:]]) for g in groups if len(g) > 1]
    cross = [[np.mean([a[s] == b[s] for i, g in enumerate(groups) for h in groups[i + 1:] for a in g for b in h])] for s in range(3)]
    assert np.isclose(same, np.mean(slow)) and np.isclose(other, np.mean(cross))


def test_most_given_and_likeness():
    assert m.most_given(np.array([[3, 1], [3, 2], [0, 2], [5, 1]])).tolist() == [3, 1]
    a = m.likeness(["x", "y", "z"], {"x": {"f", "g"}, "y": {"f", "g"}, "z": {"g", "h"}})
    assert np.allclose(a, [[1, 1, 1 / 3], [1, 1, 1 / 3], [1 / 3, 1 / 3, 1]])


def test_meaning_is_seen_when_there_and_not_when_the_codes_are_names():
    rng = np.random.default_rng(1)
    kinds = [frozenset(f"k{k}_{i}" for i in range(4)) for k in range(6)]
    functions = {f"t{n}": kinds[n % 6] | {f"own{n}"} for n in range(120)}
    meant = {f"t{n}": np.repeat(np.array([[n % 6, 6 + n % 6, 12 + n % 6, rng.integers(18, 40)]]), 3, 0) for n in range(120)}
    names = {f"t{n}": np.repeat(rng.integers(0, 6, (1, 4)), 3, 0) for n in range(120)}
    vectors = {n: c.astype(float) for n, c in meant.items()}
    good = m.summary(meant, vectors, functions, 3, 200, 40, None)["sharing at least 3 steps"]
    bad = m.summary(names, vectors, functions, 3, 200, 40, None)["sharing at least 3 steps"]
    assert good["times"] > 3 and good["share of deals as high"] == 0.0 and good["task pairs"] == 6 * 20 * 19 // 2
    assert bad["task pairs"] > 20 and bad["times"] < 1.5 and bad["share of deals as high"] > 0.02
    assert m.against_dealt(np.eye(3), np.eye(3, dtype=bool), 5) == {"task pairs": 0}
