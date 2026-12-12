#!/usr/bin/env python3
"""Rule or stored states, at 16 cells: 100 re-ARC tasks with 16 examples each. For every run, over training steps: the share of
training batches solved (whole grids, mean of the 200 steps before) and the share of new inputs of the same 100 tasks solved
(the "seen" split, frozen, one view, evaluated every 2,000 steps). A model that learns the rule keeps the two close; one that
stores the states it saw solves its batches and not the new inputs. At the end, per-task detail of the seen split, the new
re-ARC tasks and the ARC evaluation tasks when the runs have them.
Written: docs/reports/2026-12-11-stream/rule.json and rule.png.

    python scripts/arc/rule_table.py
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "reports" / "2026-12-11-stream"
RUNS = [("long", "control, weight decay 0.01"), ("wd", "weight decay 1.0"), ("small_exec", "one-layer executor, six codes"), ("objects", "state encoder that sees objects")]


def main() -> None:
    out = {}
    for name, label in RUNS:
        run = REPO / "runs" / f"arc16_rule_{name}_s0"
        if not (run / "train.jsonl").exists():
            continue
        rows = [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines() if line.strip()]
        train = [(r["step"], r["grid_acc"]) for r in rows if "grid_acc" in r]
        seen = []
        for f in glob.glob(str(run / "eval" / "during_seen_step*.json")):
            step = int(re.search(r"step(\d+)", f).group(1))
            seen.append((step, 100 * json.loads(Path(f).read_text()).get("zero", 0.0)))
        seen.sort()
        steps, acc = np.array([s for s, _ in train]), np.array([a for _, a in train])
        batch = [(s, float(100 * acc[(steps > s - 200) & (steps <= s)].mean())) for s, _ in seen]
        end = {}
        for split in ("seen", "heldout", "evaluation"):
            path = run / "eval" / f"detail_{split}.json"
            if path.exists():
                d = json.loads(path.read_text())["detail"]
                v = {k: 100 * np.asarray(d[k], dtype=float) for k in ("zero_vote2", "fit30_vote2") if k in d}
                if split == "heldout":
                    end["new re-ARC tasks"] = {k: float(x[100:].mean()) for k, x in v.items()}
                else:
                    end[split] = {k: float(x.mean()) for k, x in v.items()}
        out[name] = {"label": label, "seen": seen, "batch": batch, "end": end}
        print(f"{label:34s} " + "  ".join(f"{s // 1000}k: {b:4.1f}/{v:4.1f}" for (s, v), (_, b) in zip(seen, batch)))
        for part, vals in end.items():
            print(f"{'':34s} end, {part}: " + ", ".join(f"{k} {x:.1f}" for k, x in vals.items()))
    (OUT / "rule.json").write_text(json.dumps(out, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"long": "#80868b", "wd": "#e8710a", "small_exec": "#9334e6", "objects": "#1a73e8"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for name, v in out.items():
        if v["seen"]:
            left.plot([s for s, _ in v["seen"]], [x for _, x in v["seen"]], "-o", ms=3, lw=1.8, color=colors[name], label=v["label"])
            right.plot([s for s, _ in v["batch"]], [x for _, x in v["batch"]], "-o", ms=3, lw=1.8, color=colors[name])
    for ax, title in ((left, "New inputs of the trained tasks"), (right, "Training batches")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eceff1", lw=0.8)
        ax.set_xlabel("training steps", fontsize=9, color="#5f6368")
        ax.set_title(title, loc="left", fontsize=11, color="#202124")
    left.set_ylabel("solved (%)", fontsize=9, color="#5f6368")
    left.legend(frameon=False, fontsize=8)
    fig.suptitle("Rule or stored states: 100 tasks, 16 examples each (16-cell model)", x=0.01, ha="left", fontsize=12, color="#202124")
    fig.tight_layout()
    fig.savefig(OUT / "rule.png", dpi=150)


if __name__ == "__main__":
    main()
