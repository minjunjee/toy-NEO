#!/usr/bin/env python3
"""The stream over its folds: every block of 100 evaluation tasks is the probe of new tasks once.

Fold f leaves block f out and meets the other three blocks in cyclic order, with a sleep after each (fold 3 is the first run,
arc30_stream_sleep{k}_s0; folds 0 to 2 are arc30_stream_f{f}_sleep{k}_s0). The control checkpoints (training tasks only) and the
model before any sleep are shared. Folds whose files are not there yet are left out, per stage.

Reported, pooled over the probe tasks of the folds that have the stage (two guesses, percent):
  new tasks        after 0, 25 and 100 steps of per-task sleep: before any sleep, slept on evaluation tasks, control; the paired
                   difference slept minus control and slept minus before, with a 95% interval from resampling tasks, and the
                   number of tasks won and lost;
  met again        blocks that have been through 1, 2 or 3 sleeps, answered with no per-task sleep, against the same tasks before.

    python scripts/arc/stream_folds.py --out docs/reports/2026-12-11-stream
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
BASE = RUNS / "arc30_refine3_given_moved_more_s0" / "sleep"


def tasks(path: Path, block: int) -> dict[str, float] | None:
    if not path.exists():
        return None
    rows = [r for r in json.loads(path.read_text())["per_task"] if r["index"] % 4 == block]
    return {r["name"]: float(r["vote2"]) for r in rows} if len(rows) == 100 else None


def stage_dir(fold: int, k: int) -> Path:
    return RUNS / (f"arc30_stream_sleep{k}_s0" if fold == 3 else f"arc30_stream_f{fold}_sleep{k}_s0") / "sleep"


def probe(fold: int, kind: str, k: int, steps: int) -> dict[str, float] | None:
    """The probe block of a fold: kind 'sleep' or 'control' at stage k (1 to 3), or 'before' (k ignored)."""
    tag = f"probe_s{steps}.json"
    if kind == "before":
        return tasks(BASE / (f"stream_{tag}" if fold == 3 else f"f{fold}_{tag}"), fold)
    if kind == "control":
        return tasks(RUNS / f"arc30_stream_control{k}_s0" / "sleep" / (tag if fold == 3 else f"f{fold}_{tag}"), fold)
    return tasks(stage_dir(fold, k) / tag, fold)


def frozen_before(block: int) -> dict[str, float] | None:
    for path in (BASE / f"f{block}_probe_s0.json", BASE / "stream_probe_s0.json", BASE / f"stream_block{block}_s0.json", BASE / "reading_s0_read.json"):
        found = tasks(path, block)
        if found is not None:
            return found
    return None


def interval(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "reports" / "2026-12-11-stream")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    report: dict = {"new": {}, "met": {}}
    print("new tasks: two guesses, pooled over the folds that have the stage")
    for steps in (0, 25, 100):
        for k in (1, 2, 3):
            slept, control, before, folds = {}, {}, {}, []
            for fold in range(4):
                a, c, b = probe(fold, "sleep", k, steps), probe(fold, "control", k, steps), probe(fold, "before", k, steps)
                if a is None or c is None or b is None:
                    continue
                folds.append(fold)
                slept.update(a); control.update(c); before.update(b)
            if not folds:
                continue
            names = sorted(slept)
            s, c, b = (100 * np.array([d[n] for n in names]) for d in (slept, control, before))
            lo, hi = interval(s - c, rng)
            lo2, hi2 = interval(s - b, rng)
            row = {"folds": folds, "tasks": len(names), "before": b.mean(), "slept": s.mean(), "control": c.mean(), "slept_minus_control": (s - c).mean(), "ci": [lo, hi],
                   "won": int((s > c).sum()), "lost": int((s < c).sum()), "slept_minus_before": (s - b).mean(), "ci_before": [lo2, hi2]}
            report["new"][f"{steps}_{k}"] = row
            print(f"  {steps:3d} steps, {100 * k} tasks slept on, folds {folds} ({len(names)} tasks): before {b.mean():5.1f}  slept {s.mean():5.1f}  control {c.mean():5.1f}"
                  f"  | slept - control {(s - c).mean():+5.1f} [{lo:+.1f}, {hi:+.1f}] won {row['won']} lost {row['lost']}  | slept - before {(s - b).mean():+5.1f} [{lo2:+.1f}, {hi2:+.1f}]")
    print("met again: no per-task sleep, by the number of sleeps a block has been through")
    for age in (1, 2, 3):
        after, before = {}, {}
        for fold in range(4):
            order = [(fold + 1) % 4, (fold + 2) % 4, (fold + 3) % 4]
            for k in (1, 2, 3):
                for j, block in enumerate(order[:k]):
                    if k - j != age:
                        continue
                    name = f"block{block}_s0.json" if fold == 3 else f"met{block}_s0.json"
                    a, b = tasks(stage_dir(fold, k) / name, block), frozen_before(block)
                    if a is None or b is None:
                        continue
                    for n in a:
                        after[(fold, k, n)], before[(fold, k, n)] = a[n], b[n]
        if not after:
            continue
        keys = sorted(after)
        a, b = 100 * np.array([after[x] for x in keys]), 100 * np.array([before[x] for x in keys])
        lo, hi = interval(a - b, rng)
        report["met"][str(age)] = {"cases": len(keys), "before": b.mean(), "after": a.mean(), "ci": [lo, hi], "won": int((a > b).sum()), "lost": int((a < b).sum())}
        print(f"  {age} sleeps ({len(keys)} task cases): before {b.mean():5.1f}  after {a.mean():5.1f}  difference {(a - b).mean():+5.1f} [{lo:+.1f}, {hi:+.1f}]  won {int((a > b).sum())} lost {int((a < b).sum())}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stream_folds.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
