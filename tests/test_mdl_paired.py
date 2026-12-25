"""Scores paired by task (scripts/arc/mdl_paired.py): shares of test inputs, either answer counts, and the interval covers a known difference."""
import json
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


def test_the_two_evaluations_and_a_list_of_tasks(tmp_path, monkeypatch, capsys):
    """Two runs that differ on the listed tasks only, and only after the second training."""
    answer = lambda right: [{"attempt_1": [[1 if right else 2]], "attempt_2": [[3]]}]  # noqa: E731
    names = [f"t{i}" for i in range(10)]
    for run, late in (("a", names), ("b", names[4:])):
        for evaluation, right in (("read_only", names[5:]), ("after_sleep", late)):
            folder = tmp_path / run / "runs/x/evals" / evaluation
            folder.mkdir(parents=True)
            (folder / "submission.json").write_text(json.dumps({n: answer(n in right) for n in names}))
            (folder / "score.json").write_text(json.dumps({"percentage": 100 * len(right) / 10}))
    (tmp_path / "solutions.json").write_text(json.dumps({n: [[[1]]] for n in names}))
    (tmp_path / "listed.json").write_text(json.dumps(names[:4]))
    monkeypatch.setattr(m, "WORK", tmp_path), monkeypatch.setattr(m, "SOLUTIONS", tmp_path / "solutions.json")
    for evaluation, apart, inside, outside in (("read_only", 0, 0, 0), ("after_sleep", 40, 100, 0)):
        monkeypatch.setattr(sys, "argv", ["mdl_paired.py", "a", "b", "--evaluation", evaluation, "--apart", str(tmp_path / "listed.json")])
        m.main()
        got = json.loads(capsys.readouterr().out)
        gap = lambda part: part["difference, first less second, 95%"]["a - b"][0]  # noqa: E731
        assert (gap(got), gap(got["in listed"]), gap(got["not in listed"])) == (apart, inside, outside) and (got["in listed"]["tasks"], got["not in listed"]["tasks"]) == (4, 6)


def test_a_run_that_went_on_in_the_folder_of_another(tmp_path, monkeypatch):
    """neo_x_s1_learned has no folder of its own: found by its name, and not taken for neo_x_s1_learned_free or for the first training."""
    monkeypatch.setattr(m, "WORK", tmp_path)
    for name, evaluation in (("neo-x-s1-d384-e330", "read_only"), ("neo-x-s1-learned-d384-e180", "after_sleep"), ("neo-x-s1-learned-free-d384-e180", "after_sleep")):
        (tmp_path / "neo_x_s1/runs" / name / "evals" / evaluation).mkdir(parents=True)
        (tmp_path / "neo_x_s1/runs" / name / "evals" / evaluation / "submission.json").write_text("{}")
    found = [m.submission_of(run, evaluation).parts[-4] for run, evaluation in (("neo_x_s1", "read_only"), ("neo_x_s1_learned", "final"), ("neo_x_s1_learned_free", "final"))]
    assert found == ["neo-x-s1-d384-e330", "neo-x-s1-learned-d384-e180", "neo-x-s1-learned-free-d384-e180"]
    with pytest.raises(SystemExit):
        m.submission_of("neo_x_s2_learned")
