#!/usr/bin/env python3
"""16-cell runs on the first 100 re-ARC tasks, compared task by task with a baseline on the tasks none of them trained on
(re-ARC tasks 100 to 202, unseen examples, frozen) and on the ARC evaluation tasks. Two-guess shares, percent, with the paired
difference and a 95% interval from resampling tasks. Reads eval/detail_{heldout,evaluation}.json of every run.

    python scripts/arc/proxy_compare.py --baseline arc16_ntasks100_s0 arc16_sketch100_s0 arc16_taught100_s0 ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def detail(run: str, split: str) -> dict | None:
    path = REPO / "runs" / run / "eval" / f"detail_{split}.json"
    return json.loads(path.read_text())["detail"] if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", default="arc16_ntasks100_s0")
    parser.add_argument("--first", type=int, default=100, help="tasks from this index on are new to every run")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    out = {}
    for split, label in (("heldout", "new re-ARC tasks"), ("evaluation", "ARC evaluation tasks")):
        base = detail(args.baseline, split)
        if base is None:
            continue
        pick = np.arange(len(base["names"])) >= args.first if split == "heldout" else np.ones(len(base["names"]), dtype=bool)
        print(f"{label} ({int(pick.sum())} tasks):")
        for key in ("zero_vote2", "fit30_vote2"):
            b = 100 * np.asarray(base[key], dtype=float)[pick]
            print(f"  {key:12s} {args.baseline:28s} {b.mean():5.1f}")
            for run in args.runs:
                d = detail(run, split)
                if d is None:
                    print(f"  {'':12s} {run:28s}   -")
                    continue
                a = 100 * np.asarray(d[key], dtype=float)[pick]
                diff = a - b
                means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
                lo, hi = np.percentile(means, [2.5, 97.5])
                out[f"{split} {key} {run}"] = {"value": a.mean(), "minus_baseline": diff.mean(), "ci": [lo, hi], "won": int((diff > 0).sum()), "lost": int((diff < 0).sum())}
                print(f"  {key:12s} {run:28s} {a.mean():5.1f}  {diff.mean():+5.1f} [{lo:+.1f}, {hi:+.1f}]  won {int((diff > 0).sum())} lost {int((diff < 0).sum())}")
    (REPO / "docs" / "reports" / "2026-12-11-stream" / "proxy_compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
