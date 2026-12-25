#!/usr/bin/env python3
"""Scores of finished ARC runs side by side, paired by task.

A task's score is the share of its test inputs one of the two submitted answers gets right, as in the official scoring. For every run the
mean over the 400 evaluation tasks, for every two runs the difference with a 95% interval from drawing the tasks again. The interval says nothing
about another training seed; with --groups the runs of a group are averaged per task first, which is the comparison to read when there are seeds.

    python scripts/arc/mdl_paired.py neo_on_arc_base_s42 neo_on_arc_base_vectors_s42 --groups "NEO=neo_on_arc_base_s42,neo_on_arc_base_s43" --out docs/reports/x.json

--evaluation names the evaluation to read: final, or read_only and after_sleep of a two-stage run. --apart gives the same numbers for a list of tasks and for the others as well.
A run that went on in the folder of another one, as neo_on_arc_rearc_known_arc_s42_learned of mdlarc_neo_known_run.sh did, is found by its own name and read by the one evaluation it has.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

WORK = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work")
SOLUTIONS = WORK / "twostage_base/assets/solutions.json"


def by_task(submission: dict, solutions: dict) -> np.ndarray:
    """Share of right test inputs of every task, in the order of the sorted names of `submission`."""
    return np.array([np.mean([answer in (given["attempt_1"], given["attempt_2"]) for given, answer in zip(submission[n], solutions[n], strict=True)]) for n in sorted(submission)])


def difference(a: np.ndarray, b: np.ndarray, draws: int = 10000, seed: int = 0) -> list:
    """Mean of a - b in points and the 95% interval."""
    apart = a - b
    drawn = apart[np.random.default_rng(seed).integers(0, len(apart), (draws, len(apart)))].mean(1)
    return [round(100 * float(v), 2) for v in (apart.mean(), *np.percentile(drawn, [2.5, 97.5]))]


def submission_of(run: str, evaluation: str = "final") -> Path:
    found = sorted((WORK / run).glob(f"runs/*/evals/{evaluation}/submission.json")) if (WORK / run).exists() else sorted(WORK.glob(f"*/runs/{run.replace('_', '-')}-d384-e*/evals/*/submission.json"))
    if len(found) != 1:
        raise SystemExit(f"{run}: {len(found)} submissions")
    return found[0]


def told(mean: dict, among: np.ndarray) -> dict:
    """The scores of the groups on these tasks and the difference of every two."""
    mean = {g: v[among] for g, v in mean.items()}
    return {"tasks": int(among.sum()), "score": {g: round(100 * float(v.mean()), 2) for g, v in mean.items()},
            "difference, first less second, 95%": {f"{a} - {b}": difference(mean[a], mean[b]) for i, a in enumerate(mean) for b in list(mean)[i + 1:]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="folders of mdl_work")
    parser.add_argument("--groups", nargs="*", default=[], help="name=run,run")
    parser.add_argument("--evaluation", default="final")
    parser.add_argument("--apart", type=Path, help="JSON list of tasks")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    solutions = json.loads(SOLUTIONS.read_text())
    groups = {**{r: [r] for r in args.runs}, **{g.split("=")[0]: g.split("=")[1].split(",") for g in args.groups}}
    score, tasks = {}, None
    for run in sorted({r for members in groups.values() for r in members}):
        path = submission_of(run, args.evaluation)
        given = json.loads(path.read_text())
        if tasks is not None and tasks != sorted(given):
            raise SystemExit(f"{run} answered other tasks")
        tasks, score[run] = sorted(given), by_task(given, solutions)
        official = json.loads((path.parent / "score.json").read_text())["percentage"]
        if abs(100 * score[run].mean() - official) > 1e-6:
            raise SystemExit(f"{run}: {100 * score[run].mean()} here, {official} in its score.json")
    mean = {g: np.mean([score[r] for r in members], axis=0) for g, members in groups.items()}
    result = {"runs": groups, "evaluation": args.evaluation, **told(mean, np.ones(len(tasks), bool))}
    if args.apart:
        listed = np.isin(tasks, json.loads(args.apart.read_text()))
        result.update({f"in {args.apart.stem}": told(mean, listed), f"not in {args.apart.stem}": told(mean, ~listed)})
    if args.out:
        args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
