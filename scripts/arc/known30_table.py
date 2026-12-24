#!/usr/bin/env python3
"""Learning a new task from 4 examples by how much is known, at 30 cells: re-ARC tasks 350-399 with 4 examples each in one
sleep (arc30_known{N}_new4_s0) on the models pretrained on 0 (a fresh model), 100, 200, 300 and 350 tasks. New inputs of the 50
tasks after the sleep and, from the pretrained model, before it; the ARC evaluation tasks. Two guesses, frozen and with 30
steps of code fitting. Written: docs/reports/2026-12-11-stream/known30.json.

    python scripts/arc/known30_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
NEW = np.arange(350, 400)
PRE = {100: "arc30_pre100_s0", 200: "arc30_pre200_s0", 300: "arc30_pre300_s0", 350: "arc30_pre350a_s0"}


def detail(run: str, split: str):
    path = REPO / "runs" / run / "eval" / f"detail_{split}.json"
    return {k: 100 * np.asarray(v, dtype=float) for k, v in json.loads(path.read_text())["detail"].items() if k in ("zero_vote2", "fit30_vote2")} if path.exists() else None


def main() -> None:
    out = {}
    for known in (0, 100, 200, 300, 350):
        h, e = detail(f"arc30_known{known}_new4_s0", "heldout"), detail(f"arc30_known{known}_new4_s0", "evaluation")
        if h is None:
            print(f"known {known}: not finished")
            continue
        before = detail(PRE[known], "heldout") if known else None
        row = {key: {"after": float(h[key][NEW].mean()), "before": float(before[key][NEW].mean()) if before else 0.0,
                     "evaluation": float(e[key].mean()) if e else None} for key in ("zero_vote2", "fit30_vote2")}
        out[known] = row
        print(f"known {known:3d}: new inputs of the 50 new tasks, frozen {row['zero_vote2']['before']:4.1f} -> {row['zero_vote2']['after']:4.1f}, "
              f"code fitting {row['fit30_vote2']['before']:4.1f} -> {row['fit30_vote2']['after']:4.1f} | ARC evaluation fit30 {row['fit30_vote2']['evaluation']}")
    (REPO / "docs" / "reports" / "2026-12-11-stream" / "known30.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
