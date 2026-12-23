"""Programs of a NEO on ARC (scripts/arc/mdl_programs.py): the counts are exact, shared codes count as meaning only when the tasks that share
them are alike, and codes put afterwards by k-means are compared at the same number of task pairs."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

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


def test_the_best_view_of_either_task_counts():
    programs = np.array([[[1, 2, 3], [9, 9, 9]], [[7, 7, 7], [1, 2, 8]], [[4, 5, 6], [4, 5, 6]]])            # (tasks, views, steps)
    got = m.steps_shared(programs)
    assert got.tolist() == [[3, 2, 0], [2, 3, 0], [0, 0, 3]]
    assert m.steps_shared(programs[:, :1]).tolist() == [[3, 0, 0], [0, 3, 0], [0, 0, 3]]


def test_copies_are_one_group_also_through_others():
    angle = np.deg2rad([0, 5, 10, 90, 180])
    group = m.groups_of_copies(np.stack([np.cos(angle), np.sin(angle)], 1), 0.99)                             # 5 degrees: 0.996, 10 degrees: 0.985
    assert group.tolist() == [0, 0, 0, 3, 4]


def world(meaning: bool, rng):
    """120 tasks of 6 kinds with 3 pairs each; the vectors of 6 steps say the kind, or only which task it is."""
    kinds = [frozenset(f"k{k}_{i}" for i in range(4)) for k in range(6)]
    functions = {f"t{n:03d}": kinds[n % 6] | {f"own{n}"} for n in range(120)}
    places = rng.standard_normal((6 if meaning else 60, 6, 16))
    which = [n % 6 if meaning else int(rng.integers(60)) for n in range(120)]
    vectors = np.stack([places[which[n]] + 0.05 * rng.standard_normal((6, 16)) for n in range(120) for _ in range(3)])[None]
    return functions, vectors.astype(np.float32), np.arange(0, 361, 3)


def test_meaning_is_seen_when_there_and_not_when_the_codes_are_names(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(1)
    got = {}
    for meaning in (True, False):
        functions, vectors, starts = world(meaning, rng)
        monkeypatch.setattr(m, "functions_of", lambda source, functions=functions: functions)
        unit = vectors - vectors[0].mean(0); unit = unit / np.linalg.norm(unit, axis=-1, keepdims=True)
        codes = m.k_means(unit[0].reshape(-1, 16), 40, 0)
        np.savez(tmp_path / "run.npz", names=np.array(sorted(functions)), starts=starts, vectors=vectors, chosen=(unit @ codes.T).argmax(-1), codes=codes)
        np.savez(tmp_path / "free.npz", names=np.array(sorted(functions)), starts=starts, vectors=vectors)
        m.compare(SimpleNamespace(run=tmp_path / "run.npz", without=[tmp_path / "free.npz"], shared=3, deals=200, copies=0.99, sizes=[20, 40, 80], seeds=2, out=tmp_path / "out.json"))
        got[meaning] = json.loads((tmp_path / "out.json").read_text())
    capsys.readouterr()
    good, bad = (got[k]["every code, as they are"]["3 steps"] for k in (True, False))
    assert good["times"] > 3 and good["share of deals as high"] == 0.0
    assert bad["task pairs"] > 20 and bad["times"] < 1.5
    # the codes of the "run" are themselves k-means codes, so the contrast without a codebook has to come out as high
    beside = got[True]["without book"]["free.npz"]["every code, as they are"]
    assert abs(beside["times at as many task pairs"] - beside["the run"]["times"]) < 0.35 * beside["the run"]["times"]
    assert got[True]["use"]["agreement of two pairs of a task %"] > 80                                   # 40 codes for 36 places split a few


def test_read_at_joins_the_points_over_log_pairs():
    points = [(32, 0, 1000, 1.0), (32, 1, 1000, 1.2), (128, 0, 10, 3.0), (128, 1, 10, 3.2), (512, 0, 0, None)]
    got = m.read_at(points, 100)
    assert np.isclose(got["times at as many task pairs"], (1.1 + 3.1) / 2) and got["inside the range measured"] and set(got["by number of codes"]) == {32, 128}
    assert not m.read_at(points, 5)["inside the range measured"] and m.against_dealt(np.eye(3), np.eye(3, dtype=bool), 5) == {"task pairs": 0}


def test_shared_bits_equal_counting_by_hand():
    rng = np.random.default_rng(3)
    programs = rng.integers(0, 4, (6, 2, 3))
    worth = -np.log2(np.bincount(programs.ravel(), minlength=5).clip(1e-9) / programs.size)
    for later in (False, True):
        def one(a, b):
            return max(sum(worth[a[0][s]] for s in range(1 if later else 0, 3) if a[0][s] == view[s]) * (not later or a[0][0] != view[0]) for view in b)
        slow = [[max(one(a, b), one(b, a)) for b in programs] for a in programs]
        assert np.allclose(m.bits_shared(programs, 5, later), slow)


def test_ranked_tells_codes_that_mean_something_from_names(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(1)
    functions, vectors, starts = world(True, rng)
    monkeypatch.setattr(m, "functions_of", lambda source: functions)
    unit = vectors - vectors[0].mean(0); unit = unit / np.linalg.norm(unit, axis=-1, keepdims=True)
    codes = m.k_means(unit[0].reshape(-1, 16), 40, 0)
    chosen = (unit @ codes.T).argmax(-1)
    about = dict(names=np.array(sorted(functions)), starts=starts, codes=codes)
    np.savez(tmp_path / "good.npz", vectors=vectors, chosen=chosen, **about)
    np.savez(tmp_path / "names.npz", vectors=vectors, chosen=np.repeat(rng.integers(0, 40, (1, 120, 6)), 3, axis=1), **about)
    np.savez(tmp_path / "one.npz", vectors=vectors[:, :, :1], chosen=chosen[:, :, :1], **about)
    np.savez(tmp_path / "free.npz", vectors=vectors, names=about["names"], starts=starts)
    m.ranked(SimpleNamespace(runs=[tmp_path / f"{n}.npz" for n in ("good", "names", "one")], without=[tmp_path / "free.npz"], entries=40, seeds=1, first=[200], draws=50, out=tmp_path / "out.json"))
    capsys.readouterr()
    got = json.loads((tmp_path / "out.json").read_text())
    assert got["all codes"]["good"]["first 200"]["times"] > 3 > 1.5 > got["all codes"]["names"]["first 200"]["times"]
    assert got["difference, the run less the other"]["good"]["all codes"]["names"]["first 200"][1] > 1
    same = got["difference, the run less the other"]["good"]["all codes"]["k-means on free, seed 0"]["first 200"]
    assert same == [0, 0, 0] and "one" not in got["code 1 alone"] and got["all codes"]["one"]["first 200"]["times"] > 2


def test_parts_find_what_the_programs_were_made_of():
    draw, starts = np.random.default_rng(0), np.array([0, 3, 5, 9, 60])
    task = np.repeat(np.arange(4), np.diff(starts))
    of_task, of_pair, of_colours, of_turn = draw.normal(size=(4, 5)), draw.normal(size=(60, 5)), draw.normal(size=(4, 60, 5)), draw.normal(size=(8, 60, 5))
    of_pair -= np.stack([of_pair[task == t].mean(0) for t in range(4)])[task]
    of_colours, of_turn = of_colours - of_colours.mean(0), of_turn - of_turn.mean(0)
    look = np.arange(32)
    steps = [of_task[task][None] + 0 * of_turn[look % 8], of_colours[look // 8], of_turn[look % 8], of_pair[None] + 0 * of_turn[look % 8]]
    got = m.parts_of(np.stack(steps, 2), starts)
    for step, name in enumerate(("task", "colouring", "orientation", "pair in the task")):
        assert got[name][step] == pytest.approx(1) and sum(v[step] for v in got.values()) == pytest.approx(1)
    mixed = m.parts_of(sum(steps)[:, :, None], starts)
    total = ((sum(steps) - sum(steps).mean((0, 1))) ** 2).sum()
    assert mixed["colouring"][0] == pytest.approx(8 * (of_colours ** 2).sum() / total)


def test_same_code_counts_looks_and_pairs_apart():
    starts, look, pair = np.array([0, 2, 5]), np.arange(32)[:, None], np.arange(5)[None]
    task = np.array([0, 0, 1, 1, 1])[None]
    chosen = np.stack([task + 0 * look, look // 8 + 0 * pair, look % 8 + 0 * pair, pair + 0 * look], 2)
    got = m.same_code(chosen, starts)
    assert got["only the colours differ"].tolist() == [1, 0, 1, 1]
    assert got["only the orientation differs"].tolist() == [1, 1, 0, 1]
    assert got["another pair of the task"].tolist() == [1, 1, 1, 0]
    assert got["a pair of another task"].tolist() == [0, 1, 1, 0]
