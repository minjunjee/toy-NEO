#!/usr/bin/env python3
"""Stacking at 30 cells: from arc30_pre300_s0 (the first 300 re-ARC tasks), a sleep on tasks 300-349 (fold a) or 350-399 (fold b)
with 4 examples per task or all; the other fold and the 400 ARC evaluation tasks are new tasks. Per task, frozen and with code
fitting, two guesses, against the control (the first 300 replayed alone as long) and the pretrained model, with 95% intervals.

    python scripts/arc/stack30_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FOLDS = {"a": (np.arange(300, 350), np.arange(350, 400)), "b": (np.arange(350, 400), np.arange(300, 350))}


def detail(run: str, split: str):
    path = REPO / "runs" / run / "eval" / f"detail_{split}.json"
    return json.loads(path.read_text())["detail"] if path.exists() else None


def interval(diff, rng):
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
    return np.percentile(means, [2.5, 97.5])


def main() -> None:
    rng = np.random.default_rng(0)
    out = {}
    base_h, base_e = detail("arc30_pre300_s0", "heldout"), detail("arc30_pre300_s0", "evaluation")
    ctrl_h, ctrl_e = detail("arc30_stack_control_s0", "heldout"), detail("arc30_stack_control_s0", "evaluation")
    if ctrl_h is None or ctrl_e is None:
        print("control not finished")
        return
    for key in ("zero_vote2", "fit30_vote2"):
        for kind in ("k4", "all"):
            new, met, new_c, met_c, old, old_c, ev = [], [], [], [], [], [], []
            ok = True
            for fold, (stacked, probe) in FOLDS.items():
                h, e = detail(f"arc30_stack_{fold}_{kind}_s0", "heldout"), detail(f"arc30_stack_{fold}_{kind}_s0", "evaluation")
                if h is None or e is None:
                    ok = False
                    break
                v, c = np.asarray(h[key], dtype=float), np.asarray(ctrl_h[key], dtype=float)
                new += list(v[probe]); met += list(v[stacked]); new_c += list(c[probe]); met_c += list(c[stacked])
                old += list(v[:300]); old_c += list(c[:300])
                ev.append(np.asarray(e[key], dtype=float))
            if not ok:
                print(f"{key} {kind} not finished")
                continue
            ce = np.asarray(ctrl_e[key], dtype=float)
            for part, a, c in (("new re-ARC tasks", new, new_c), ("stacked tasks", met, met_c), ("first 300", old, old_c),
                               ("ARC evaluation, fold a", list(ev[0]), list(ce)), ("ARC evaluation, fold b", list(ev[1]), list(ce))):
                a, c = 100 * np.array(a), 100 * np.array(c)
                lo, hi = interval(a - c, rng)
                out[f"{key} {kind} {part}"] = {"value": a.mean(), "control": c.mean(), "minus_control": (a - c).mean(), "ci": [lo, hi]}
                print(f"{key:12s} {kind:4s} {part:24s} ({len(a)}): control {c.mean():5.1f}  stacked {a.mean():5.1f}  | {(a - c).mean():+5.1f} [{lo:+.1f}, {hi:+.1f}]")
    if base_h is not None:
        z = 100 * np.asarray(base_h["zero_vote2"], dtype=float)
        print(f"pretrained: first 300 {z[:300].mean():.1f}, tasks 300-399 {z[300:].mean():.1f}; ARC evaluation {100 * np.mean(base_e['zero_vote2']) if base_e else float('nan'):.1f}")
    (REPO / "docs" / "reports" / "2026-12-11-stream" / "stack30.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
