#!/usr/bin/env python3
"""How much is known, at 30 cells. Two questions about stacking 50 tasks in sleep, which gave new tasks nothing on top of 300:

1. Pretraining curve: the 30-cell model pretrained on the first 100, 200, 300 or 400 re-ARC tasks, and on 350 (the first 300
   and tasks 300-349, or 300 and 350-399). New tasks: the ARC evaluation tasks, and the re-ARC tasks a model never saw.
   350 against 300 is the same 50 tasks learned in pretraining instead of in a sleep.
2. Sleep on less knowledge: tasks 300-349 stacked with all their examples on the models of 100, 200 and 300 tasks, each against
   its control (its own tasks replayed alone as long). New tasks: re-ARC tasks 350-399 and the ARC evaluation tasks. And all
   100 remaining tasks stacked on 300.

Per task, two guesses, frozen (zero) and with 30 steps of code fitting (fit30); differences with paired-bootstrap 95% intervals.
Written: docs/reports/2026-12-11-stream/scale30.json.

    python scripts/arc/scale30_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
A, B = np.arange(300, 350), np.arange(350, 400)
KEYS = ("zero_vote2", "fit30_vote2")


def detail(run: str, split: str):
    path = REPO / "runs" / run / "eval" / f"detail_{split}.json"
    return {k: 100 * np.asarray(v, dtype=float) for k, v in json.loads(path.read_text())["detail"].items() if k in KEYS} if path.exists() else None


def interval(diff, rng):
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def main() -> None:
    rng = np.random.default_rng(0)
    out = {}

    def compare(label, run, base, split, rows):
        a, b = detail(run, split), detail(base, split)
        if a is None or b is None:
            print(f"{label}: not finished")
            return
        for key in KEYS:
            x, y = a[key][rows], b[key][rows]
            lo, hi = interval(x - y, rng)
            out[f"{label} {key}"] = {"value": float(x.mean()), "against": float(y.mean()), "difference": float((x - y).mean()), "ci": [lo, hi],
                                     "won": int(((x > 0) & (y == 0)).sum()), "lost": int(((x == 0) & (y > 0)).sum())}
            print(f"{label:58s} {key:12s} ({len(x)}): {y.mean():5.1f} -> {x.mean():5.1f}  {(x - y).mean():+5.1f} [{lo:+.1f}, {hi:+.1f}]")

    ev = np.arange(400)
    print("pretraining curve: value on new tasks")
    for n in (100, 200, 300, "350a", "350b", 400):
        run = f"arc30_pre{n}_s0"
        h, e = detail(run, "heldout"), detail(run, "evaluation")
        if e is None:
            print(f"  {run}: not finished")
            continue
        probe = {100: B, 200: B, 300: B, "350a": B, "350b": A, 400: None}[n]
        row = {key: {"evaluation": float(e[key].mean()), "probe": float(h[key][probe].mean()) if probe is not None else None} for key in KEYS}
        out[f"pretraining {n}"] = row
        print(f"  {run:18s} " + "  ".join(f"{key}: ARC evaluation {row[key]['evaluation']:5.1f}, re-ARC probe "
                                           f"{row[key]['probe'] if row[key]['probe'] is None else round(row[key]['probe'], 1)}" for key in KEYS))
    print("the same 50 tasks in pretraining instead of sleep: 350 against 300")
    compare("pretraining 350a vs 300, re-ARC 350-399", "arc30_pre350a_s0", "arc30_pre300_s0", "heldout", B)
    compare("pretraining 350a vs 300, ARC evaluation", "arc30_pre350a_s0", "arc30_pre300_s0", "evaluation", ev)
    compare("pretraining 350b vs 300, re-ARC 300-349", "arc30_pre350b_s0", "arc30_pre300_s0", "heldout", A)
    compare("pretraining 350b vs 300, ARC evaluation", "arc30_pre350b_s0", "arc30_pre300_s0", "evaluation", ev)
    print("stacking tasks 300-349 in sleep on less knowledge, against each base's control")
    for base, run, ctrl in ((100, "arc30_stack100_a_all_s0", "arc30_stack100_control_s0"), (200, "arc30_stack200_a_all_s0", "arc30_stack200_control_s0"),
                            (300, "arc30_stack_a_all_s0", "arc30_stack_control_s0")):
        compare(f"sleep on {base}, new re-ARC 350-399", run, ctrl, "heldout", B)
        compare(f"sleep on {base}, ARC evaluation", run, ctrl, "evaluation", ev)
        compare(f"sleep on {base}, stacked 300-349", run, ctrl, "heldout", A)
        compare(f"sleep on {base}, old tasks", run, ctrl, "heldout", np.arange(base))
    compare("sleep on 300, all 100 stacked, ARC evaluation", "arc30_stack_ab_all_s0", "arc30_stack_control_s0", "evaluation", ev)
    (REPO / "docs" / "reports" / "2026-12-11-stream" / "scale30.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
