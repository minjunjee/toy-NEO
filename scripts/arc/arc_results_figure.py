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
    ("NEO, pooled vote of 24 runs: four slept models added", 49.1, "ours"), ("NEO slept on the pairs of 300 evaluation tasks, best of four", 40.2, "ours"),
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
    ("pooled vote of eight 16-cell models", 42.1), ("step programs, continuous codes, 78k steps, all 203 tasks", 34.0),
    ("one code per task, 60k steps", 32.9), ("step programs, codebook, 78k steps, all 203 tasks", 32.1), ("step programs, codebook, 60k steps", 31.9),
    ("one code per task, 20k steps", 30.5), ("one step, free code, 20k steps", 28.8), ("complete step-program model, 20k steps, mean of 3 seeds", 25.3),
]
FROZEN = [
    ("tasks consolidated in sleep, no per-task training", 26.4), ("wake: reuse stored codes, else fit a new code", 19.8),
    ("code moved by gradient, 8 views voted", 18.8), ("small NEO stacked to 400, code fitted 30 steps", 9.1),
    ("small NEO control, code fitted 30 steps", 7.4), ("programmer's reading alone", 5.3), ("16-cell step-program NEO, program read from\nthe demonstrations (210 tasks)", 2.4),
]
# Compute of the benchmark rows in GPU-hours: training plus test-time training on the 400 tasks. Published: as reported (H100 hours;
# TRM 4 GPUs for 3 days, VARC 8 GPUs for 4.8 h and 70 s per task, transductARC one GPU for about 4 h, CHARM 8 GPUs for about 230 h);
# None where our notes hold no figure. Ours: estimated from logged step times on one RTX PRO 6000 (30,000 steps of the 30-cell model
# take 2.75 h, per-task training 34 s per task) and the totals of the reports.
COMPUTE = {
    "CHARM": 1840, "Looped mdlARC": None, "transductARC": 4, "LoopSight": None, "Loop-OWM": None, "LoopViT": None, "URM": None, "VARC": 46, "TRM": 288,
    "NEO, pooled vote of 24 runs: four slept models added": 115, "NEO slept on the pairs of 300 evaluation tasks, best of four": 16,
    "NEO, pooled vote of 20 runs": 95, "NEO, pooled vote of 13 runs (29 Nov)": 70, "NEO best model, 5 refining passes": 17, "NEO best single model": 15,
    "best model + 10k steps on re-ARC": 16, "best model post-trained on original ARC pairs, object encoder": 16, "best model post-trained on original ARC pairs": 16,
    "NEO, three designs combined": 12, "NEO, enlarged and shifted views": 13, "NEO, given codes per task": 12, "NEO, code with a map": 10,
    "NEO, first full training": 8, "small NEO, 100 to 400 tasks stacked in sleep": 7, "small NEO, pretrained on 400 tasks": 4,
    "small NEO, 100 tasks (start)": 4, "small NEO, control: same steps on its 100": 7,
}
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


def compact(out: Path, pooled: float, pooled_label: str, pooled_hours: int, single: float = 38.9, single_hours: int = 15) -> None:
    """The benchmark rows a poster needs: the published methods of both kinds, our best single model and our pooled vote, with compute."""
    rows = [("CHARM", 84.0, "pub_pre", 1840), ("LoopViT", 65.8, "pub_tta", None), ("VARC", 54.5, "pub_tta", 46),
            (pooled_label, pooled, "ours", pooled_hours), ("TRM", 44.6, "pub_pre", 288), ("NEO, best single model", single, "ours", single_hours)]
    rows.sort(key=lambda r: r[1])
    fig = plt.figure(figsize=(10, 2.9))
    ax = fig.add_axes([0.27, 0.13, 0.37, 0.60])
    ax.barh(range(len(rows)), [r[1] for r in rows], 0.7, color=[COLOR[r[2]] for r in rows])
    for y, r in enumerate(rows):
        ax.text(r[1] + 1.2, y, f"{r[1]:.1f}", va="center", fontsize=11.5, color=INK, fontweight="bold" if r[2] == "ours" else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=11.5, color=INK)
    for tick, r in zip(ax.get_yticklabels(), rows):
        tick.set_fontweight("bold" if r[2] == "ours" else "normal")
    ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.spines["bottom"].set_color("#bdc1c6")
    ax.tick_params(axis="x", colors=MUTED, labelsize=10); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eceff1", lw=0.8); ax.set_axisbelow(True)
    cax = fig.add_axes([0.70, 0.13, 0.26, 0.60])
    for y, r in enumerate(rows):
        if r[3] is None:
            cax.text(1.2, y, "not reported", va="center", fontsize=10, color=MUTED, style="italic")
        else:
            cax.barh(y, r[3], 0.45, left=1, color=COLOR[r[2]])
            cax.text(r[3] * 1.25 + 1, y, f"{r[3]:,}", va="center", fontsize=11, color=INK)
    cax.set_xscale("log"); cax.set_xlim(1, 20000); cax.set_ylim(ax.get_ylim())
    cax.set_yticks([]); cax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1k"], fontsize=10, color=MUTED); cax.minorticks_off()
    cax.spines[["top", "right", "left"]].set_visible(False); cax.spines["bottom"].set_color("#bdc1c6")
    cax.grid(axis="x", color="#eceff1", lw=0.8); cax.set_axisbelow(True)
    fig.text(0.27, 0.755, "evaluation tasks solved (%), two guesses", fontsize=11, color=INK, fontweight="bold", va="bottom")
    fig.text(0.70, 0.755, "compute, GPU-hours (log scale)", fontsize=11, color=INK, fontweight="bold", va="bottom")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BLUE, label="ours"), Patch(color=DARK, label="published, trains on each task at test time (as ours)"),
                        Patch(color=LIGHT, label="published, evaluation demonstrations in pretraining")],
               frameon=False, fontsize=10.5, loc="upper left", bbox_to_anchor=(0.005, 1.0), ncol=3, columnspacing=1.6, handlelength=1.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220)
    print(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compact", type=float, help="draw only the poster's benchmark rows; the value is our pooled vote")
    parser.add_argument("--pooled-label", default="NEO, pooled vote")
    parser.add_argument("--pooled-hours", type=int, default=95)
    parser.add_argument("--single", type=float, default=38.9)
    parser.add_argument("--single-hours", type=int, default=15)
    parser.add_argument("--extra", type=Path, help='JSON: {"benchmark": [[label, value, kind]], "subset": [[label, value]], "frozen": [[label, value]]}')
    args = parser.parse_args()
    if args.compact:
        compact(args.out, args.compact, args.pooled_label, args.pooled_hours, args.single, args.single_hours)
        return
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
    fig.subplots_adjust(left=0.47, right=0.95, top=0.90, bottom=0.07, hspace=0.0)
    # room between the panels for their headings
    gap = 0.062
    usable = 0.90 - 0.07 - 2 * gap
    y = 0.90
    for ax, h in zip(axes, heights):
        height = usable * h / total
        ax.set_position([0.47, y - height, 0.30, height])
        y -= height + gap
    # compute of the benchmark rows, on a log scale, beside the accuracy bars
    box = axes[0].get_position()
    cax = fig.add_axes([0.80, box.y0, 0.14, box.height])
    order = sorted(range(len(bench)), key=lambda i: bench[i][1])
    for y, i in enumerate(order):
        label, _, kind = bench[i]
        hours = COMPUTE.get(label)
        if hours is None:
            cax.text(1.15, y, "not reported", va="center", fontsize=7.5, color=MUTED, style="italic")
        else:
            cax.barh(y, hours, 0.5, left=1, color=COLOR[kind])
            cax.text(hours * 1.25 + 1, y, f"{hours:,}", va="center", fontsize=8, color=INK)
    cax.set_xscale("log"); cax.set_xlim(1, 20000); cax.set_ylim(axes[0].get_ylim())
    cax.set_yticks([]); cax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1k"], fontsize=7.5, color=MUTED)
    cax.spines[["top", "right", "left"]].set_visible(False); cax.spines["bottom"].set_color("#bdc1c6")
    cax.grid(axis="x", color="#eceff1", lw=0.8); cax.set_axisbelow(True)
    fig.text(0.80, box.y1 + 0.004, "compute: GPU-hours\n(log scale)", fontsize=8.2, color=INK, fontweight="bold", va="bottom", linespacing=1.25)
    fig.text(0.47, box.y1 + 0.004, "test outputs solved (%)", fontsize=8.2, color=INK, fontweight="bold", va="bottom")
    heading(fig, axes[0], "BENCHMARK-COMPARABLE", "ARC-AGI-1 evaluation set, all 400 tasks, two guesses. The model is trained on each task's\n"
            "demonstration pairs before answering; test answers are never used.", gap=0.043)
    heading(fig, axes[1], "SUBSET, NOT COMPARABLE", "Same protocol on the 210 evaluation tasks that fit a 16-cell canvas; 16-cell models\ntrained on 150 re-ARC tasks unless the row says all 203.")
    heading(fig, axes[2], "DIAGNOSTICS, NOT BENCHMARK NUMBERS", "Weights frozen, no per-task weight training: what the stored knowledge does by itself.\nEvaluation set, two guesses.")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BLUE, label="ours"), Patch(color="#8ab4f8", label="ours, small model trained 1 to 3 hours"),
                        Patch(color=DARK, label="published, trains on each task at test time (as ours)"),
                        Patch(color=LIGHT, label="published, evaluation demonstrations in pretraining")],
               frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.015, axes[0].get_position().y1 + 0.044), ncol=2, columnspacing=1.5, handlelength=1.2)
    fig.text(0.02, 0.006, "Published numbers are as their papers report them (collected in a survey on 29 Nov 2026). TRM, URM, CHARM and the mdlARC family\n"
             "put the evaluation demonstrations into pretraining; VARC and the Loop family train on each task at test time. Compute: GPU-hours of training\n"
             "plus per-task training on the 400 tasks; published values are H100 hours as reported, ours are estimated from logged step times on one\n"
             "RTX PRO 6000. FLOPs are not reported by these papers, so GPU-hours stand in for them.", fontsize=7, color=MUTED)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(args.out)


if __name__ == "__main__":
    main()
