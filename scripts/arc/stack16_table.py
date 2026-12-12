#!/usr/bin/env python3
"""Stacking at proxy size: from the model pretrained on the first 100 tasks, a sleep on 50 (fold a: tasks 100-149) or 53 (fold b:
tasks 150-202) more tasks with 4 examples each, all examples, or 4 examples seen through many views. The other half is the probe
of new tasks. Per task, frozen and with code fitting, two guesses (eval/detail_heldout.json), pooled over the two folds, against
the control (the first 100 replayed alone as long) and against the pretrained model, with 95% intervals from resampling tasks.

    python scripts/arc/stack16_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FOLDS = {"a": (np.arange(100, 150), np.arange(150, 203)), "b": (np.arange(150, 203), np.arange(100, 150)),
         "even": (np.arange(100, 203, 2), np.arange(101, 203, 2)), "odd": (np.arange(101, 203, 2), np.arange(100, 203, 2))}
SPLITS = {"halves": ("a", "b"), "parity": ("even", "odd")}


def detail(run: str):
    path = REPO / "runs" / run / "eval" / "detail_heldout.json"
    return json.loads(path.read_text())["detail"] if path.exists() else None


def main() -> None:
    rng = np.random.default_rng(0)
    out = {}
    for key in ("zero_vote2", "fit30_vote2"):
        control, base = detail("arc16_stack_control_s0"), detail("arc16_ntasks100_s0")
        if control is None or base is None:
            print("control or base missing")
            return
        for split, kind in [("halves", k) for k in ("k4", "k4views", "k16", "k64", "all", "pseudo", "pseudoverified", "pseudoloo", "more")] + [("parity", k) for k in ("k4", "all")]:
            new, met, new_c, met_c, new_b, met_b = [], [], [], [], [], []
            for fold in SPLITS[split]:
                stacked, probe = FOLDS[fold]
                d = detail(f"arc16_stack_{fold}_{kind}_s0")
                if d is None:
                    break
                v = np.asarray(d[key], dtype=float)
                c, b = np.asarray(control[key], dtype=float), np.asarray(base[key], dtype=float)
                new += list(v[probe]); met += list(v[stacked]); new_c += list(c[probe]); met_c += list(c[stacked]); new_b += list(b[probe]); met_b += list(b[stacked])
            else:
                for part, a, c, b in (("new", new, new_c, new_b), ("stacked", met, met_c, met_b)):
                    a, c, b = 100 * np.array(a), 100 * np.array(c), 100 * np.array(b)
                    diff = a - c
                    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
                    lo, hi = np.percentile(means, [2.5, 97.5])
                    out[f"{key} {split} {kind} {part}"] = {"value": a.mean(), "control": c.mean(), "pretrained": b.mean(), "minus_control": diff.mean(), "ci": [lo, hi]}
                    print(f"{key:12s} {split:7s} {kind:8s} {part:8s} ({len(a)} tasks): pretrained {b.mean():5.1f}  control {c.mean():5.1f}  stacked sleep {a.mean():5.1f}  | minus control {diff.mean():+5.1f} [{lo:+.1f}, {hi:+.1f}]")
                continue
            print(f"{key:12s} {split:7s} {kind:8s} not finished")
    (REPO / "docs" / "reports" / "2026-12-11-stream" / "stack16.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
