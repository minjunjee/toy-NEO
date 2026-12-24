#!/usr/bin/env python3
"""The relearning chain as a table: for every checked checkpoint, in order, the frozen share solved of unseen examples of the
training tasks (old), and of the evaluation tasks read once through eight views and voted, two guesses: the 300 tasks slept on
(met) and the 100 never slept on (new). Files are written by runs/queue/relearn_gpu3.sh.

    python scripts/arc/relearn_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
def chain(fold: int) -> list:
    """fold 3 is the first run (no fold tag in the names); in fold f the block never slept on is f."""
    tag = "" if fold == 3 else f"f{fold}_"
    out = [("before any sleep", "arc30_refine3_given_moved_more_s0", ["start"]), ("after three sleeps", f"arc30_stream_{tag}sleep3_s0", ["004000"])]
    for k in (1, 2, 3):
        out.append((f"refresher {k}", f"arc30_relearn_{tag}refresh{k}_s0", ["000250", "000500", "000750", "001000"]))
        if k < 3:
            out.append((f"sleep again {k}", f"arc30_relearn_{tag}sleep{k}_s0", ["001000"]))
    return out


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=3)
    fold = parser.parse_args().fold
    rows = []
    for label, run, tags in chain(fold):
        for tag in tags:
            old = REPO / "runs" / run / "eval" / f"relearn_heldout_{tag}.json"
            new = REPO / "runs" / run / "eval" / f"relearn_evaluation_{tag}.json"
            if not (old.exists() and new.exists()):
                continue
            detail = json.loads(new.read_text())["detail"]
            solved = np.asarray(detail["zero_vote2"], dtype=float)
            block = np.arange(len(solved)) % 4
            rows.append({"phase": label, "step": tag, "old": 100 * json.loads(old.read_text())["zero"], "met": 100 * solved[block != fold].mean(), "new": 100 * solved[block == fold].mean()})
    print(f"{'phase':22s} {'step':>7s} {'old tasks':>10s} {'met (300)':>10s} {'new (100)':>10s}")
    for r in rows:
        print(f"{r['phase']:22s} {r['step']:>7s} {r['old']:10.1f} {r['met']:10.1f} {r['new']:10.1f}")
    out = REPO / "docs" / "reports" / "2026-12-11-stream"
    out.mkdir(parents=True, exist_ok=True)
    (out / ("relearn.json" if fold == 3 else f"relearn_f{fold}.json")).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
