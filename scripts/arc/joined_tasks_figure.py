#!/usr/bin/env python3
"""One family of joined tasks and what the executor reads in the runs of docs/reports/2026-12-24-composable-codes-plan.md.

The grids are real: RE-ARC inputs, and the outputs that the joined parts of training programs give (scripts/arc/joined_tasks.py). The rules in words are ours; no model is shown them.
The colours of the codes say what we ask for, not what a model does, and the model may put a part at other places than it has here.

    python scripts/arc/joined_tasks_figure.py --out docs/figures/2026-12-24-joined-family.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

CELLS = ["#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00", "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870C25"]      # colours of the ARC viewer
FRONT, BACK, OTHER, INK, SOFT = "#2f7fd8", "#e07b00", "#d5d8dc", "#1f2328", "#6a737d"
SHOWN = [("largest object", "shown by itself", "3333777 3333333 3333333 3333337 3333333", "3333777 3333333 3333333 3333333 3333333", "front"),
         ("largest object", "fill the rest of its box red", "777777 771717 717177 771117 711777 777777", "777777 771717 722127 721117 711227 777777", "front"),
         ("smallest object", "erase it", "9009090 0009090 0009090 0009000 0009000 0000000", "0009090 0009090 0009090 0009000 0009000 0000000", "back"),
         ("object with most colours", "erase it", "9992299 9992299 1999999 6999999 9919999 9999991", "9992299 9992299 9999999 9999999 9919999 9999991", "back")]
ASKED = "00000 02290 08500 00200 07040 00000", "00000 00090 08500 00200 07040 00000"


def grid(ax, x, y, cells, height=0.95, width=1.15):
    """Draws a grid no higher and no wider than this, its middle at the height of y + height / 2; returns its width."""
    rows = cells.split()
    s = min(height / len(rows), width / len(rows[0]))
    y += (height - s * len(rows)) / 2
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            ax.add_patch(Rectangle((x + c * s, y + (len(rows) - 1 - r) * s), s, s, facecolor=CELLS[int(v)], edgecolor="#555", linewidth=0.4))
    return s * len(rows[0])


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=SOFT, linewidth=1.1))


def codes(ax, x, y, colours, s=0.27):
    for i, c in enumerate(colours):
        ax.add_patch(Rectangle((x + i * (s + 0.05), y), s, s, facecolor=c, edgecolor=c, linewidth=0.8))
        ax.text(x + i * (s + 0.05) + s / 2, y + s / 2 - 0.01, str(i + 1), ha="center", va="center", fontsize=8, color="white" if c != OTHER else SOFT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(13.2, 6.7))
    ax.set_xlim(0, 13.2), ax.set_ylim(0, 6.7), ax.set_aspect("equal"), ax.axis("off")
    head = dict(fontsize=11.5, fontweight="bold", color=INK, va="center")
    ax.text(0.15, 6.4, "One pair of each of four other tasks", **head)
    ax.text(5.55, 6.4, "Its six codes", **head)
    for n, (front, back, x, y, shares) in enumerate(SHOWN):
        at = 4.95 - 1.4 * n
        ax.text(0.15, at + 0.66, front, fontsize=10.5, color=FRONT if shares == "front" else SOFT, fontweight="bold" if shares == "front" else "normal", va="center")
        ax.text(0.15, at + 0.34, back, fontsize=10.5, color=BACK if shares == "back" else SOFT, fontweight="bold" if shares == "back" else "normal", va="center")
        w = grid(ax, 2.45, at, x)
        arrow(ax, 2.45 + w + 0.06, at + 0.48, 2.45 + w + 0.42, at + 0.48)
        grid(ax, 2.45 + w + 0.48, at, y)
        codes(ax, 5.55, at + 0.34, [FRONT] * 3 + [OTHER] * 3 if shares == "front" else [OTHER] * 3 + [BACK] * 3)
    ax.plot([7.85, 7.85], [0.55, 6.45], color="#d0d7de", linewidth=1)
    ax.text(8.15, 6.4, "Asked in both runs", **head)
    ax.text(8.15, 5.61, "largest object", fontsize=10.5, color=FRONT, fontweight="bold", va="center")
    ax.text(8.15, 5.29, "erase it", fontsize=10.5, color=BACK, fontweight="bold", va="center")
    w = grid(ax, 9.75, 4.95, ASKED[0])
    arrow(ax, 9.75 + w + 0.06, 5.43, 9.75 + w + 0.42, 5.43)
    grid(ax, 9.75 + w + 0.48, 4.95, ASKED[1])
    ax.text(8.15, 4.4, "What the executor reads, one iteration a column", **head)
    for title, note, y, lent in (("own", "four other pairs of the asked task", 3.95, False), ("beside", "the four pairs on the left; none shows the asked rule", 2.0, True)):
        ax.text(8.15, y, title, fontsize=11, fontweight="bold", color=INK, va="center")
        ax.text(9.0, y, note, fontsize=9.8, color=SOFT, va="center")
        for n, (*_, shares) in enumerate(SHOWN):
            row = [FRONT] * 3 + [BACK] * 3 if not lent else [FRONT] * 3 + [OTHER] * 3 if shares == "front" else [OTHER] * 3 + [BACK] * 3
            codes(ax, 9.0, y - 0.5 - 0.32 * n, row, s=0.25)
            ax.text(8.92, y - 0.38 - 0.32 * n, f"pair {n + 1}", fontsize=8.5, color=SOFT, ha="right", va="center")
    ax.text(0.15, 0.28, "Blue: the front that the asked task shares with the first two tasks. Orange: the back it shares with the last two. Grey: parts of those tasks alone. "
            "Words, colours and the places of a part are for the reader; the model sees grids only.", fontsize=8.6, color=SOFT, va="center")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170, bbox_inches="tight", pad_inches=0.12, facecolor="white")


if __name__ == "__main__":
    main()
