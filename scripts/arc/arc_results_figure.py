#!/usr/bin/env python3
"""Every ARC-AGI-1 number of this work on one page, sorted by what kind of number it is.

Three panels. (1) Benchmark-comparable: the 400 public evaluation tasks, two guesses, the model trained on each task's demonstration
pairs before answering (test answers never used), next to published methods as their papers report them. (2) The same protocol on the
210 evaluation tasks that fit a 16-cell canvas: a subset, not comparable with (1). (3) Diagnostics with the weights frozen: not
benchmark numbers. Values are typed in from the reports (docs/reports/2026-11-28-arc.md, 2026-12-11-stream.md, research-log) and the
published numbers from the survey in docs/arc-agi-1-frontier-and-bottlenecks.md; extra rows can be given in a JSON file.

    python scripts/arc/arc_results_figure.py --out docs/reports/2026-12-11-stream/poster/arc_results.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, DARK, LIGHT, INK, MUTED = "#1a73e8", "#e8710a", "#12a37a", "#5f6368", "#c4c7cc", "#202124", "#5f6368"

# (label, value, kind)   kinds: ours, ours_small, pub_tta (published, trains on each task at test time, as we do),
# pub_pre (published, evaluation demonstrations in pretraining)
BENCHMARK = [
    ("CHARM", 84.0, "pub_pre"), ("Looped mdlARC", 81.4, "pub_pre"), ("transductARC", 76.0, "pub_pre"),
    ("LoopSight", 69.6, "pub_tta"), ("Loop-OWM", 68.5, "pub_tta"), ("LoopViT", 65.8, "pub_tta"), ("URM", 61.8, "pub_pre"),
    ("VARC", 54.5, "pub_tta"), ("TRM", 44.6, "pub_pre"),
    ("NEO, pooled vote of 20 runs", 47.0, "ours"), ("NEO, pooled vote of 13 runs (29 Nov)", 46.6, "ours"),
    ("NEO best model, 5 refining passes", 40.1, "ours"), ("NEO best single model", 38.9, "ours"),
    ("best model + 10k steps on re-ARC", 38.6, "ours"), ("best model post-trained on original ARC pairs, object encoder", 37.4, "ours"),
    ("best model post-trained on original ARC pairs", 36.4, "ours"), ("NEO, three designs combined", 36.6, "ours"),
    ("NEO, enlarged and shifted views", 36.2, "ours"), ("NEO, given codes per task", 33.9, "ours"),
    ("NEO, code with a map", 31.4, "ours"), ("NEO, first full training", 30.6, "ours"),
    ("small NEO, 100 to 400 tasks stacked in sleep", 31.9, "ours_small"), ("small NEO, pretrained on 400 tasks", 29.8, "ours_small"),
    ("small NEO, 100 tasks (start)", 28.7, "ours_small"), ("small NEO, control: same steps on its 100", 28.5, "ours_small"),
]
SUBSET = [
    ("step-program NEO, 4 steps, 60k training steps", 34.8), ("one code per task, 20k", 30.5), ("step-program NEO, 1 step, 20k", 24.8),
]
FROZEN = [
    ("tasks consolidated in sleep, no per-task training", 26.4), ("wake: reuse stored codes, else fit a new code", 19.8),
    ("code moved by gradient, 8 views voted", 18.8), ("small NEO stacked to 400, code fitted 30 steps", 9.1),
    ("small NEO control, code fitted 30 steps", 7.4), ("programmer's reading alone", 5.3), ("16-cell step-program NEO, program read from\nthe demonstrations (210 tasks)", 2.4),
]
COLOR = {"ours": BLUE, "ours_small": "#8ab4f8", "pub_tta": DARK, "pub_pre": LIGHT}


def panel(ax, rows, colors):
    rows = list(rows)
    order = sorted(range(len(rows)), key=lambda i: rows[i][1])
    labels = [rows[i][0] for i in order]
    values = [rows[i][1] for i in order]
    ax.barh(range(len(rows)), values, 0.72, color=[colors[i] for i in order])
    for y, v in enumerate(values):
        ax.text(v + 1.0, y, f"{v:.1f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)), labels, fontsize=8.5, color=INK)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bdc1c6")
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eceff1", lw=0.8)
    ax.set_axisbelow(True)


def heading(fig, ax, title, note, gap=0.0):
    top = ax.get_position().y1
    fig.text(0.02, top + 0.027 + gap, title, fontsize=11, color=INK, fontweight="bold", va="bottom")
    fig.text(0.02, top + 0.025 + gap, note, fontsize=8.2, color=MUTED, va="top", linespacing=1.35)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra", type=Path, help='JSON: {"benchmark": [[label, value, kind]], "subset": [[label, value]], "frozen": [[label, value]]}')
    args = parser.parse_args()
    bench, subset, frozen = list(BENCHMARK), list(SUBSET), list(FROZEN)
    if args.extra and args.extra.exists():
        extra = json.loads(args.extra.read_text())
        bench += [tuple(r) for r in extra.get("benchmark", [])]
        subset += [tuple(r) for r in extra.get("subset", [])]
        frozen += [tuple(r) for r in extra.get("frozen", [])]
    heights = [len(bench) + 1.0, len(subset) + 1.0, len(frozen) + 1.0]
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 0.36 * sum(heights) + 4.2), gridspec_kw={"height_ratios": heights, "hspace": 0.0})
    panel(axes[0], bench, [COLOR[k] for _, _, k in bench])
    panel(axes[1], subset, [GREEN] * len(subset))
    panel(axes[2], frozen, [ORANGE] * len(frozen))
    axes[2].set_xlabel("test outputs solved (%)", fontsize=9, color=MUTED)
    total = sum(heights)
    fig.subplots_adjust(left=0.47, right=0.95, top=0.915, bottom=0.05, hspace=0.0)
    # room between the panels for their headings
    gap = 0.062
    usable = 0.915 - 0.05 - 2 * gap
    y = 0.915
    for ax, h in zip(axes, heights):
        height = usable * h / total
        ax.set_position([0.47, y - height, 0.48, height])
        y -= height + gap
    heading(fig, axes[0], "BENCHMARK-COMPARABLE", "ARC-AGI-1 evaluation set, all 400 tasks, two guesses. The model is trained on each task's\n"
            "demonstration pairs before answering; test answers are never used.", gap=0.024)
    heading(fig, axes[1], "SUBSET, NOT COMPARABLE", "Same protocol on the 210 evaluation tasks that fit a 16-cell canvas; 16-cell models\ntrained on 150 re-ARC tasks.")
    heading(fig, axes[2], "DIAGNOSTICS, NOT BENCHMARK NUMBERS", "Weights frozen, no per-task weight training: what the stored knowledge does by itself.\nEvaluation set, two guesses.")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BLUE, label="ours"), Patch(color="#8ab4f8", label="ours, small model trained 1 to 3 hours"),
                        Patch(color=DARK, label="published, trains on each task at test time (as ours)"),
                        Patch(color=LIGHT, label="published, evaluation demonstrations in pretraining")],
               frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.015, axes[0].get_position().y1 + 0.026), ncol=2, columnspacing=1.5, handlelength=1.2)
    fig.text(0.02, 0.008, "Published numbers are as their papers report them (collected in a survey on 29 Nov 2026). TRM, URM, CHARM and the mdlARC family\n"
             "put the evaluation demonstrations into pretraining; VARC and the Loop family train on each task at test time.", fontsize=7, color=MUTED)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(args.out)


if __name__ == "__main__":
    main()
