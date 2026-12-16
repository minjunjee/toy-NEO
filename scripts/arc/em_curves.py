#!/usr/bin/env python3
"""Training curves of hard EM runs (MODELS["neo_arc_em"]) against training steps, one panel per signal, one line per run.

    python scripts/arc/em_curves.py runs/arc16_neo_em_s0 runs/arc16_neo_em_s1 --out docs/reports/2026-12-14-hard-em/curves.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PANELS = [("em_one_step_exact", "one-step pairs reproduced by the chosen code", True),
          ("em_programmer_agrees", "programmer names the chosen code", True),
          ("em_codes_in_use", "codes in use", False),
          ("em_whole_verified", "whole tasks with a verified program", True),
          ("em_dream_named", "dream steps the programmer names", True),
          ("cell_loss", "cell loss of the trained pairs", False)]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=10, help="logged points averaged together")
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for run, color in zip(args.runs, COLORS):
        rows = [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines() if '"em_price"' in line]
        if not rows:
            continue
        steps = np.array([r["step"] for r in rows])
        for ax, (key, title, percent) in zip(axes.flat, PANELS):
            values = np.array([r.get(key, np.nan) for r in rows], dtype=float) * (100 if percent else 1)
            ax.plot(steps[args.window - 1:] if len(values) >= args.window else steps, smooth(values, args.window), color=color, lw=1.8, label=run.name)
            ax.set_title(title + (" (%)" if percent else ""), fontsize=11, loc="left")
    for ax in axes.flat:
        ax.set_xlabel("training steps")
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(args.out)


if __name__ == "__main__":
    main()
