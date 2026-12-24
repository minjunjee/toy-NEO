#!/usr/bin/env python3
"""Poster figure: what a code means. Left: the 40% model's trained tasks executed under different codes (scripts/arc/code_role.py).
Right: steps of new tasks done by codes of trained steps, and another task's left-right flip done by a flip code, for a model
trained on whole tasks and models trained on one-step pairs (scripts/arc/step_codes.py). Values are from the 13 December runs.

    python scripts/arc/diagnosis_figure.py --out docs/reports/2026-12-11-stream/poster/diagnosis.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GRAY, INK, MUTED = "#1a73e8", "#e8710a", "#80868b", "#202124", "#5f6368"


def style(ax, title):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bdc1c6")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#eceff1", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=11, color=INK)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
    names = ["its own code", "code read\nfrom its pairs", "another\ntask's code", "mean of\nall codes", "zeros"]
    vals = [85.4, 80.7, 0.2, 0.0, 0.0]
    left.bar(range(5), vals, 0.6, color=[BLUE, BLUE, GRAY, GRAY, GRAY])
    for i, v in enumerate(vals):
        left.text(i, v + 2, f"{v:.0f}%" if v >= 1 else f"{v:.1f}%", ha="center", fontsize=9, color=INK)
    left.set_xticks(range(5), names, fontsize=8)
    left.set_ylim(0, 100)
    left.set_ylabel("trained tasks, new inputs solved (%)", fontsize=9, color=MUTED)
    style(left, "One code per task: the code is the task's name")
    groups = ["new tasks' steps done\nby a known code", "another task's left-right\nflip done by a flip code"]
    task_level, step_level = [7.2, 56.0], [39.8, 90.0]
    x = range(2)
    right.bar([i - 0.18 for i in x], task_level, 0.34, color=GRAY, label="codes fitted to whole tasks")
    right.bar([i + 0.18 for i in x], step_level, 0.34, color=BLUE, label="codes fitted to single steps")
    for i in x:
        right.text(i - 0.18, task_level[i] + 2, f"{task_level[i]:.0f}%", ha="center", fontsize=9, color=INK)
        right.text(i + 0.18, step_level[i] + 2, f"{step_level[i]:.0f}%", ha="center", fontsize=9, color=INK)
    right.set_xticks(list(x), groups, fontsize=8)
    right.set_ylim(0, 100)
    right.legend(frameon=False, fontsize=8, loc="upper left")
    style(right, "One code per step: the code becomes an operation")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)


if __name__ == "__main__":
    main()
