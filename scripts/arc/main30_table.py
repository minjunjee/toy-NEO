#!/usr/bin/env python3
"""The main 30-cell stream: from the model pretrained on the first 100 re-ARC tasks, three sleeps stack tasks 100-199, 200-299
and 300-399 (all examples, or 4 per task), against a control that spends the same steps on the first 100, and against
pretraining on as many tasks from scratch.

At every point (tasks known 100, 200, 300, 400), per task, two guesses, frozen (zero) and with 30 steps of code fitting
(fit30): the 400 ARC evaluation tasks; the re-ARC tasks not yet stacked; the tasks stacked so far; the first 100. Differences
against the control at the same sleep and against pretraining at the same size, with paired-bootstrap 95% intervals. And how
fast each sleep learns its new block: the training accuracy on the new block (whole grids, the training batch) over the
sleep's steps.
Written: docs/reports/2026-12-11-stream/main30.json.

    python scripts/arc/main30_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
KEYS = ("zero_vote2", "fit30_vote2")
LINES = ("all", "k4", "control")


def detail(run: str, split: str):
    path = REPO / "runs" / run / "eval" / f"detail_{split}.json"
    return {k: 100 * np.asarray(v, dtype=float) for k, v in json.loads(path.read_text())["detail"].items() if k in KEYS} if path.exists() else None


def run_at(line: str, k: int) -> str:
    return "arc30_pre100_s0" if k == 0 else f"arc30_main_{line}_s{k}"


def interval(diff, rng):
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def curve(run: str):
    path = REPO / "runs" / run / "train.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "grid_acc_file0" in r]
    return [(r["step"], r["grid_acc_file0"]) for r in rows]


def main() -> None:
    rng = np.random.default_rng(0)
    out = {"points": {}, "against_control": {}, "against_pretraining": {}, "learning": {}}
    ev = np.arange(400)
    print("values: ARC evaluation (400) | re-ARC not yet stacked | stacked so far | first 100")
    for line in LINES:
        for k in range(4):
            run = run_at(line, k)
            h, e = detail(run, "heldout"), detail(run, "evaluation")
            if h is None or e is None:
                continue
            known = 100 + 100 * k
            row = {}
            for key in KEYS:
                row[key] = {"evaluation": float(e[key].mean()), "unstacked": float(h[key][known:].mean()) if known < 400 else None,
                            "stacked": float(h[key][100:known].mean()) if k else None, "first100": float(h[key][:100].mean())}
            out["points"][f"{line} {k}"] = row
            f = row["fit30_vote2"]
            print(f"{line:8s} sleep {k}: fit30 ARC eval {f['evaluation']:5.1f} | unstacked {f['unstacked'] if f['unstacked'] is None else round(f['unstacked'], 1)} "
                  f"| stacked {f['stacked'] if f['stacked'] is None else round(f['stacked'], 1)} | first 100 {f['first100']:5.1f}")
    for n in (100, 200, 300, 400):
        e = detail(f"arc30_pre{n}_s0", "evaluation")
        if e is not None:
            out["points"][f"pretraining {n}"] = {key: {"evaluation": float(e[key].mean())} for key in KEYS}
            print(f"pretraining {n}: fit30 ARC eval {e['fit30_vote2'].mean():5.1f}, frozen {e['zero_vote2'].mean():5.1f}")
    print("against the control at the same sleep, and against pretraining on as many tasks")
    for line in ("all", "k4"):
        for k in (1, 2, 3):
            run, ctrl, pre = run_at(line, k), run_at("control", k), f"arc30_pre{100 + 100 * k}_s0"
            for split, rows, part in (("evaluation", ev, "ARC evaluation"), ("heldout", np.arange(100 + 100 * k, 400), "re-ARC not yet stacked"),
                                      ("heldout", np.arange(100, 100 + 100 * k), "stacked so far"), ("heldout", np.arange(100), "first 100")):
                if len(rows) == 0:
                    continue
                for against, other, store in ((ctrl, "control", "against_control"), (pre, "pretraining", "against_pretraining")):
                    if store == "against_pretraining" and part != "ARC evaluation":
                        continue
                    a, b = detail(run, split), detail(against, split)
                    if a is None or b is None:
                        continue
                    for key in KEYS:
                        x, y = a[key][rows], b[key][rows]
                        lo, hi = interval(x - y, rng)
                        out[store][f"{line} {k} {part} {key}"] = {"difference": float((x - y).mean()), "ci": [lo, hi], "value": float(x.mean()), "against": float(y.mean())}
                        print(f"{line:4s} sleep {k} {part:24s} {key:12s} vs {other:11s}: {y.mean():5.1f} -> {x.mean():5.1f}  {(x - y).mean():+5.1f} [{lo:+.1f}, {hi:+.1f}]")
    print("learning the new block in each sleep: training accuracy on it, mean of steps 0-1000, 0-3000, and the step it first passes 50%")
    for line in ("all", "k4"):
        for k in (1, 2, 3):
            c = curve(run_at(line, k))
            if not c:
                continue
            steps, acc = np.array([s for s, _ in c]), np.array([a for _, a in c])
            smooth = np.convolve(acc, np.ones(10) / 10, mode="valid")
            passed = int(steps[9:][np.argmax(smooth >= 0.5)]) if (smooth >= 0.5).any() else None
            out["learning"][f"{line} {k}"] = {"steps": steps.tolist(), "accuracy": acc.tolist(), "first1000": float(acc[steps <= 1000].mean()),
                                              "first3000": float(acc[steps <= 3000].mean()), "passes_half": passed}
            print(f"{line:4s} sleep {k}: {100 * acc[steps <= 1000].mean():5.1f}%  {100 * acc[steps <= 3000].mean():5.1f}%  passes 50% at {passed}")
    (REPO / "docs" / "reports" / "2026-12-11-stream" / "main30.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
