#!/usr/bin/env python3
"""Figure: what the number of code vectors a demonstration pair hands over costs in the Looped mdlARC model with the NEO constraints.

Top panel     share of training sequences whose output is entirely right, per epoch, for each run (read from the training logs)
Bottom panel  the 400 ARC-AGI-1 evaluation tasks, frozen weights, 80 views, plain votes: two-attempt accuracy (filled) and the share
              of test outputs whose answer is among the candidates (hollow), against the number of code vectors a pair

All runs are the RE-ARC-free author setting, 330 epochs. A run that has not finished is drawn as far as its log goes and has no
point in the bottom panel. One colour per model in both panels: an ordinal blue ramp from 1 vector to every token, ink for the
unconstrained model (dataviz palette, validated with --ordinal on the light surface).

    python scripts/arc/mdl_code_curve.py --out docs/figures/2026-12-22-code-vectors.png
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXT = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work")
LOGS = Path("/data/minjun_dev/toy-NEO/runs_mdlarc")
SURFACE, INK, SECONDARY, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# (run, label on the x axis, legend label, colour)
RUNS = [("neo_once_base", "1", "1 code vector", "#86b6ef"), ("neo_once_tail4_base", "4", "4", "#5598e7"),
        ("neo_once_tail16_base", "16", "16", "#2a78d6"), ("neo_once_tail64_base", "64", "64", "#1c5cab"),
        ("neo_once_all_base", "every\ntoken", "every token of the pair", "#0d366b"),
        ("repro_base", "no\nconstraint", "no constraint", INK)]


def curve(run: str) -> tuple:
    log = LOGS / f"{run}.log"
    if not log.is_file():
        return [], []
    found = re.findall(r"^epoch=(\d+) .*exact_output_accuracy=([0-9.]+)%", log.read_text(errors="replace"), flags=re.M)
    return [int(e) for e, _ in found], [float(v) for _, v in found]


def evaluation(run: str):
    hits = sorted((EXT / run).glob("runs/*/evals/final/oracle_score.json"))
    if not hits:
        return None
    m = json.loads(hits[0].read_text())["metrics"]
    votes = m.get("top2_votes", m["top2"])["percentage"]              # runs decoded with re-ranking keep the plain-vote score apart
    return votes, m["oracle"]["percentage"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": SECONDARY,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 10.4), facecolor=SURFACE, gridspec_kw={"hspace": 0.34})
    for ax in (top, bottom):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    # top: training curves
    ends = []
    for run, _, legend, colour in RUNS:
        epochs, values = curve(run)
        if not epochs:
            continue
        top.plot(epochs, values, color=colour, linewidth=2, solid_capstyle="round", label=legend)
        ends.append((values[-1], epochs[-1], legend))
    top.set_xlim(0, 330)
    top.set_ylim(0, 100)
    top.set_xlabel("training epoch")
    top.set_title("Training sequences with the whole output right (%)", loc="left", fontsize=13, color=INK, pad=10)
    top.legend(loc="upper left", frameon=False, fontsize=11.5, labelcolor=SECONDARY, handlelength=1.6, title="a pair hands over", title_fontsize=11.5)

    # bottom: evaluation against code vectors a pair
    xs, done = [], []
    for position, (run, tick, _, colour) in enumerate(RUNS):
        xs.append(tick)
        result = evaluation(run)
        if result is None:
            continue
        done.append((position, result, colour, run))
    constrained = [d for d in done if d[3] != "repro_base"]
    for which in (0, 1):                                                 # a thin connector through the constrained models, behind the markers
        bottom.plot([d[0] for d in constrained], [d[1][which] for d in constrained], color=AXIS, linewidth=1.2, zorder=1)
    for position, (votes, oracle), colour, _ in done:
        bottom.scatter([position], [votes], s=110, color=colour, edgecolor=SURFACE, linewidth=2, zorder=3)
        bottom.scatter([position], [oracle], s=110, facecolor=SURFACE, edgecolor=colour, linewidth=2.2, zorder=3)
        bottom.annotate(f"{votes:.1f}", (position, votes), textcoords="offset points", xytext=(0, -19), ha="center", fontsize=11.5, color=SECONDARY)
        bottom.annotate(f"{oracle:.1f}", (position, oracle), textcoords="offset points", xytext=(0, 11), ha="center", fontsize=11.5, color=SECONDARY)
    bottom.set_xticks(range(len(xs)), xs)
    bottom.set_xlim(-0.5, len(xs) - 0.5)
    bottom.set_ylim(50, 86)
    bottom.axvline(len(xs) - 1.5, color=GRID, linewidth=1)
    bottom.set_xlabel("code vectors a demonstration pair hands over")
    bottom.set_title("400 evaluation tasks, frozen weights, votes over 80 views (%)", loc="left", fontsize=13, color=INK, pad=10)
    bottom.scatter([], [], s=90, color=SECONDARY, label="one of two attempts right")
    bottom.scatter([], [], s=90, facecolor=SURFACE, edgecolor=SECONDARY, linewidth=2, label="answer among the candidates")
    bottom.legend(loc="lower right", frameon=False, fontsize=11.5, labelcolor=SECONDARY)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(json.dumps({"written": str(args.out), "points": {r: [round(v, 2) for v in res] for _, res, _, r in done},
                      "curves end at": {legend: epoch for _, epoch, legend in ends}}))


if __name__ == "__main__":
    main()
