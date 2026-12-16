#!/usr/bin/env python3
"""What replay does in the stream (fold 3 order): per sleep, the old training tasks (unseen examples, frozen), the met blocks
answered with no per-task sleep, and the probe block after 25 steps, for the first stream (every met block plus training
tasks) and the three ablations. Two-guess shares, percent.

    python scripts/arc/replay_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
VARIANTS = {"all met blocks + training tasks": "arc30_stream_sleep{k}_s0", "new block + training tasks": "arc30_replay_newtraining{k}_s0",
            "all met blocks, no training tasks": "arc30_replay_nottraining{k}_s0", "new block only": "arc30_replay_onlynew{k}_s0"}
FIRST = {"new block + training tasks": "arc30_stream_sleep1_s0", "all met blocks, no training tasks": "arc30_replay_onlynew1_s0"}


def value(path: Path, block: int | None = None):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    if block is None:
        return 100 * d["zero"]
    rows = [r for r in d["per_task"] if r["index"] % 4 == block]
    return 100 * float(np.mean([r["vote2"] for r in rows])) if len(rows) == 100 else None


def main() -> None:
    out = {}
    print(f"{'replay':36s} {'sleep':>5s} {'old':>6s} {'block0':>7s} {'block1':>7s} {'block2':>7s} {'probe25':>8s}")
    for label, pattern in VARIANTS.items():
        for k in (1, 2, 3):
            run = RUNS / (FIRST[label] if k == 1 and label in FIRST else pattern.format(k=k))
            old = value(run / "eval" / "retention_heldout.json")
            met = [value(run / "sleep" / f"block{b}_s0.json", b) if b < k else None for b in range(3)]
            probe = value(run / "sleep" / "probe_s25.json", 3) if k == 3 else None
            out[f"{label} {k}"] = {"old": old, "met": met, "probe25": probe}
            f = lambda v: "   -  " if v is None else f"{v:6.1f}"  # noqa: E731
            print(f"{label:36s} {k:5d} {f(old)} {f(met[0])} {f(met[1])} {f(met[2])} {f(probe)}")
    (REPO / "docs" / "reports" / "2026-12-11-stream" / "replay.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
