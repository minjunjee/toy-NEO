#!/usr/bin/env python3
"""Learning a new task from 4 examples, by how much is known (16 cells). The models pretrained on the first 0, 25, 50, 100 or
150 re-ARC tasks get tasks 150-199 with 4 examples each in one sleep (arc16_known{N}_new4_s0). For each: new inputs of the 50
tasks after the sleep and, from the pretrained model, before it (zero-shot); the share of the sleep's training batches of the
new tasks solved at its end; the ARC evaluation tasks. Two guesses, frozen (zero) and with 30 steps of code fitting (fit30).
Written: docs/reports/2026-12-11-stream/known.json and known.png.

    python scripts/arc/known_table.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "reports" / "2026-12-11-stream"
NEW = np.arange(150, 200)


def detail(run: str, split: str):
    path = REPO / "runs" / run / "eval" / f"detail_{split}.json"
    return {k: 100 * np.asarray(v, dtype=float) for k, v in json.loads(path.read_text())["detail"].items() if k in ("zero_vote2", "fit30_vote2")} if path.exists() else None


def main() -> None:
    out = {}
    for known in (0, 25, 50, 100, 150):
        run = f"arc16_known{known}_new4_s0"
        h, e = detail(run, "heldout"), detail(run, "evaluation")
        if h is None:
            print(f"{run}: not finished")
            continue
        before = detail(f"arc16_ntasks{known}_s0", "heldout") if known else None
        rows = [json.loads(line) for line in (REPO / "runs" / run / "train.jsonl").read_text().splitlines() if line.strip()]
        rows = [r for r in rows if "grid_acc" in r][-20:]
        batch = float(100 * np.mean([r.get("grid_acc_file0", r["grid_acc"]) for r in rows]))
        row = {"batch": batch}
        for key in ("zero_vote2", "fit30_vote2"):
            row[key] = {"after": float(h[key][NEW].mean()), "before": float(before[key][NEW].mean()) if before else 0.0,
                        "evaluation": float(e[key].mean()) if e else None}
        out[known] = row
        print(f"known {known:3d}: new tasks' training batches {batch:5.1f} | new inputs of the new tasks, frozen {row['zero_vote2']['before']:4.1f} -> "
              f"{row['zero_vote2']['after']:4.1f}, code fitting {row['fit30_vote2']['before']:4.1f} -> {row['fit30_vote2']['after']:4.1f} | ARC evaluation fit30 "
              f"{row['fit30_vote2']['evaluation']}")
    obj = detail("arc16_known100obj_new4_s0", "heldout")
    if obj is not None:
        before = detail("arc16_rule_objects_all_s0", "heldout")
        out["100 objects"] = {key: {"after": float(obj[key][NEW].mean()), "before": float(before[key][NEW].mean())} for key in ("zero_vote2", "fit30_vote2")}
        print(f"known 100 with the object encoder: frozen {out['100 objects']['zero_vote2']['before']:.1f} -> {out['100 objects']['zero_vote2']['after']:.1f}, "
              f"code fitting {out['100 objects']['fit30_vote2']['before']:.1f} -> {out['100 objects']['fit30_vote2']['after']:.1f}")
    (OUT / "known.json").write_text(json.dumps(out, indent=1))
    if not out:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = sorted(k for k in out if isinstance(k, int))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(xs, [out[x]["fit30_vote2"]["after"] for x in xs], "-o", color="#1a73e8", lw=2, ms=5, label="after one sleep on 4 examples each")
    ax.plot(xs, [out[x]["fit30_vote2"]["before"] for x in xs], "--o", color="#80868b", lw=1.5, ms=4, mfc="white", label="before, the pretrained model")
    ax.plot(xs, [out[x]["batch"] for x in xs], ":", color="#e8710a", lw=1.5, label="its training batches of the new tasks")
    if "100 objects" in out:
        ax.plot([100], [out["100 objects"]["fit30_vote2"]["after"]], "D", color="#1a73e8", ms=6, mfc="white", label="100 known, encoder that sees objects")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eceff1", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xlabel("re-ARC tasks known before (all examples)", fontsize=9, color="#5f6368")
    ax.set_ylabel("new inputs of 50 new tasks solved (%)", fontsize=9, color="#5f6368")
    ax.set_title("A new task from 4 examples, by how much is known", loc="left", fontsize=11, color="#202124")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "known.png", dpi=150)


if __name__ == "__main__":
    main()
