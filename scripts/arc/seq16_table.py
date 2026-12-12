#!/usr/bin/env python3
"""Three sleeps in a sequence at proxy size (arc16_seq{k}_{all,k4}_s0) against the control chain (arc16_seqcontrol{k}_s0) and the
pretrained model: the ARC evaluation tasks as new tasks, per stage, paired by task, two guesses, with 95% intervals; and the
stacked re-ARC tasks and the first 100 (eval/detail_heldout.json).

    python scripts/arc/seq16_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CUTS = [100, 134, 168, 203]


def detail(run: str, split: str):
    path = REPO / "runs" / run / "eval" / f"detail_{split}.json"
    return json.loads(path.read_text())["detail"] if path.exists() else None


def main() -> None:
    rng = np.random.default_rng(0)
    out = {}
    base_e = detail("arc16_ntasks100_s0", "evaluation")
    for key in ("zero_vote2", "fit30_vote2"):
        print(f"ARC evaluation tasks, {key}: pretrained {100 * np.mean(base_e[key]):.1f}")
        for k in (1, 2, 3):
            c = detail(f"arc16_seqcontrol{k}_s0", "evaluation")
            if c is None:
                continue
            cv = 100 * np.asarray(c[key], dtype=float)
            line = f"  after sleep {k} ({CUTS[k] - 100} tasks stacked): control {cv.mean():5.1f}"
            for kind in ("all", "k4", "rall", "rk4"):
                d = detail(f"arc16_rseq{k}_{kind[1:]}_s0" if kind.startswith("r") else f"arc16_seq{k}_{kind}_s0", "evaluation")
                if d is None:
                    continue
                v = 100 * np.asarray(d[key], dtype=float)
                diff = v - cv
                means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
                lo, hi = np.percentile(means, [2.5, 97.5])
                out[f"{key} {kind} {k}"] = {"value": v.mean(), "control": cv.mean(), "minus_control": diff.mean(), "ci": [lo, hi], "won": int((diff > 0).sum()), "lost": int((diff < 0).sum())}
                line += f" | {kind} {v.mean():5.1f} {diff.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"
            print(line)
    for k in (1, 2, 3):
        for kind in ("all", "k4"):
            h = detail(f"arc16_seq{k}_{kind}_s0", "heldout")
            if h is None:
                continue
            z = 100 * np.asarray(h["zero_vote2"], dtype=float)
            out[f"heldout {kind} {k}"] = {"first100": z[:100].mean(), "stacked": z[100:CUTS[k]].mean(), "not_yet": z[CUTS[k]:].mean() if CUTS[k] < 203 else None}
            print(f"  re-ARC after sleep {k}, {kind}: first 100 {z[:100].mean():5.1f}  stacked so far {z[100:CUTS[k]].mean():5.1f}" + (f"  not yet stacked {z[CUTS[k]:].mean():5.1f}" if CUTS[k] < 203 else ""))
    (REPO / "docs" / "reports" / "2026-12-11-stream" / "seq16.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
