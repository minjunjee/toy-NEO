#!/usr/bin/env python3
"""Does a sleep make the next tasks cheaper? For chains of the complete method (runs/queue/wake_sleep_chain*.sh): per task, the
wake's per-task training answer after the sleeps before it, against the same model's per-task training with no sleep at all
(eval/member_s100.json of the base run), paired by task. The first block is met before any sleep, so its difference measures how
much two runs of the same per-task training disagree; the later blocks measure the sleeps. A bootstrap over tasks gives the interval.

    python scripts/arc/stream_gain.py runs/stream16em_cand_s0=runs/arc16_neo_em_cand_s0 runs/stream16em_place_s0=runs/arc16_neo_em_place_s0
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    rng = np.random.default_rng(0)
    later_all, first_all = [], []
    for item in sys.argv[1:]:
        chain, base = (Path(p) for p in item.split("="))
        member = base / "eval" / "member_s100.json"
        if not member.exists():
            print(f"{chain.name}: no baseline yet")
            continue
        plain = {r["name"]: r["vote2"] for r in json.loads(member.read_text())["per_task"]}
        line = []
        for k in range(4):
            parts = sorted(chain.glob(f"wake{k}_p*.json"))
            if not parts or not all((chain / f"wake{k}_p{i}.json").exists() for i in range(len(parts))):
                break
            rows = [r for p in parts for r in json.loads(p.read_text())["per_task"]]
            pairs = np.array([(r["weights"]["vote2"], plain[r["name"]]) for r in rows if r["name"] in plain])
            diff = pairs[:, 0] - pairs[:, 1]
            line.append(f"block {k}: {100 * pairs[:, 0].mean():.1f} against {100 * pairs[:, 1].mean():.1f} ({100 * diff.mean():+.1f}, tasks that differ {int((diff != 0).sum())} of {len(diff)})")
            (first_all if k == 0 else later_all).append(diff)
        print(f"{chain.name}: " + "; ".join(line))
    for name, groups in (("first block, no sleep on either side", first_all), ("blocks met after a sleep", later_all)):
        if groups:
            diff = np.concatenate(groups)
            boot = [diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(10000)]
            print(f"{name}: {len(diff)} tasks, difference {100 * diff.mean():+.1f} points, 95% interval {100 * np.percentile(boot, 2.5):+.1f} to {100 * np.percentile(boot, 97.5):+.1f}; "
                  f"better on {int((diff > 0).sum())}, worse on {int((diff < 0).sum())}")


if __name__ == "__main__":
    main()
