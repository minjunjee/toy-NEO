#!/usr/bin/env python3
"""Stacking the new ARC-AGI-2 tasks: all 400 ARC-AGI-1 evaluation tasks as new tasks, against the control and the model before.

The control k (training tasks only, the same steps) and the model before any sleep were measured on the four blocks of the
evaluation tasks by the stream folds (stream_probe_s*.json for block 3, f<b>_probe_s*.json for block b). The ARC-AGI-2 stages
were measured on all 400 at once (eval_s*.json). Paired by task, with a 95% interval from resampling tasks. Also the new
ARC-AGI-2 tasks met again (their own tests, no per-task sleep) against the model before any sleep.

    python scripts/arc/arc2_table.py --out docs/reports/2026-12-11-stream
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
BASE = RUNS / "arc30_refine3_given_moved_more_s0" / "sleep"


def per_task(path: Path, block: int | None = None, every: int = 4) -> dict[str, float]:
    if not path.exists():
        return {}
    rows = json.loads(path.read_text())["per_task"]
    return {r["name"]: float(r["vote2"]) for r in rows if block is None or r["index"] % every == block}


def blocks(folder: Path, steps: int) -> dict[str, float]:
    out = {}
    for b in range(4):
        part = per_task(folder / (f"stream_probe_s{steps}.json" if folder == BASE else f"probe_s{steps}.json"), b) if b == 3 else per_task(folder / f"f{b}_probe_s{steps}.json", b)
        if len(part) != 100:
            return {}
        out.update(part)
    return out


def interval(diff: np.ndarray, rng) -> tuple[float, float]:
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "reports" / "2026-12-11-stream")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    report = {"new": {}, "met": {}}
    print("all 400 evaluation tasks, never slept on: two guesses")
    for steps in (0, 25, 100):
        before = blocks(BASE, steps)
        for k, count in ((1, 78), (2, 156), (3, 233)):
            slept = per_task(RUNS / f"arc30_arc2_sleep{k}_s0" / "sleep" / f"eval_s{steps}.json")
            control = blocks(RUNS / f"arc30_stream_control{k}_s0" / "sleep", steps)
            if len(slept) != 400 or not control or not before:
                continue
            names = sorted(slept)
            s, c, b = (100 * np.array([d[n] for n in names]) for d in (slept, control, before))
            lo, hi = interval(s - c, rng)
            lo2, hi2 = interval(s - b, rng)
            report["new"][f"{steps}_{k}"] = {"stacked": count, "before": b.mean(), "slept": s.mean(), "control": c.mean(), "minus_control": (s - c).mean(), "ci": [lo, hi],
                                             "won": int((s > c).sum()), "lost": int((s < c).sum()), "minus_before": (s - b).mean(), "ci_before": [lo2, hi2]}
            print(f"  {steps:3d} steps, {count} ARC-AGI-2 tasks slept on: before {b.mean():5.1f}  slept {s.mean():5.1f}  control {c.mean():5.1f}"
                  f"  | slept - control {(s - c).mean():+5.1f} [{lo:+.1f}, {hi:+.1f}] won {int((s > c).sum())} lost {int((s < c).sum())}  | slept - before {(s - b).mean():+5.1f} [{lo2:+.1f}, {hi2:+.1f}]")
    print("new ARC-AGI-2 tasks met again, no per-task sleep: before any sleep, then after each sleep since they were met")
    for j in range(3):
        before = per_task(BASE / f"arc2met{j}_s0.json", j, 3)
        row = [100 * np.mean(list(before.values())) if before else float("nan")]
        for k in range(j + 1, 4):
            after = per_task(RUNS / f"arc30_arc2_sleep{k}_s0" / "sleep" / f"arc2met{j}_s0.json", j, 3)
            row.append(100 * np.mean(list(after.values())) if after else float("nan"))
        report["met"][str(j)] = row
        print(f"  block {j} (first slept on in sleep {j + 1}): " + "  ".join(f"{v:5.1f}" for v in row))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "arc2.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
