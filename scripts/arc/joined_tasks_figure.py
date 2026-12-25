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
SHOWN = [("largest object", "shown by itself", "8888868 8222868 8822888 4888888 4881888 4881188 8888888", "8888888 8222888 8822888 8888888 8888888 8888888 8888888", "front"),
         ("largest object", "fill the rest of its box red", "7771777 7711177 7717777 7774477 7747477", "7721277 7711177 7712277 7774477 7747477", "front"),
         ("smallest object", "erase it", "9009090 0009090 0009090 0009000 0009000 0000000", "0009090 0009090 0009090 0009000 0009000 0000000", "back"),
         ("object with most colours", "erase it", "9992299 9992299 1999999 6999999 9919999 9999991", "9992299 9992299 9999999 9999999 9919999 9999991", "back")]
ASKED = "000660 006066 777777 055500 000000", "000660 006066 000000 055500 000000"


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
    fig, ax = plt.subplots(figsize=(7.8, 10.3))                                 # upright, so that it can be read on a phone
    ax.set_xlim(0, 7.8), ax.set_ylim(0, 10.3), ax.set_aspect("equal"), ax.axis("off")
    head = dict(fontsize=12, fontweight="bold", color=INK, va="center")
    ax.text(0.1, 10.05, "One pair of each of four other tasks", **head)
    ax.text(5.6, 10.05, "Its six codes", **head)

    def task(at, front, back, x, y, shares):
        ax.text(0.1, at + 0.65, front, fontsize=11, color=FRONT if "front" in shares else SOFT, fontweight="bold" if "front" in shares else "normal", va="center")
        ax.text(0.1, at + 0.31, back, fontsize=11, color=BACK if "back" in shares else SOFT, fontweight="bold" if "back" in shares else "normal", va="center")
        w = grid(ax, 2.6, at, x)
        arrow(ax, 2.6 + w + 0.06, at + 0.48, 2.6 + w + 0.42, at + 0.48)
        grid(ax, 2.6 + w + 0.48, at, y)

    for n, (front, back, x, y, shares) in enumerate(SHOWN):
        task(8.75 - 1.22 * n, front, back, x, y, (shares,))
        codes(ax, 5.6, 8.75 - 1.22 * n + 0.34, [FRONT] * 3 + [OTHER] * 3 if shares == "front" else [OTHER] * 3 + [BACK] * 3)
    ax.plot([0.1, 7.7], [4.78, 4.78], color="#d0d7de", linewidth=1)
    ax.text(0.1, 4.48, "Asked in both runs", **head)
    task(3.22, "largest object", "erase it", *ASKED, ("front", "back"))
    ax.text(0.1, 2.88, "What the executor reads, one iteration a column", **head)
    for title, note, x, lent in (("beside", "the four pairs above; none shows the asked rule", 0.1, True), ("own", "four other pairs of the asked task", 4.55, False)):
        ax.text(x, 2.52, title, fontsize=11.5, fontweight="bold", color=INK, va="center")
        ax.text(x, 2.23, note, fontsize=9.6, color=SOFT, va="center")
        for n, (*_, shares) in enumerate(SHOWN):
            row = [FRONT] * 3 + [BACK] * 3 if not lent else [FRONT] * 3 + [OTHER] * 3 if shares == "front" else [OTHER] * 3 + [BACK] * 3
            codes(ax, x + 0.55, 1.75 - 0.32 * n, row, s=0.25)
            ax.text(x + 0.47, 1.87 - 0.32 * n, f"pair {n + 1}", fontsize=9, color=SOFT, ha="right", va="center")
    for n, line in enumerate(("Blue: the front that the asked task shares with the first two tasks. Orange: the back it shares with the last two.",
                              "Grey: parts of those tasks alone.",
                              "Words, colours and the places of a part are for the reader; the model sees grids only.")):
        ax.text(0.1, 0.46 - 0.21 * n, line, fontsize=8.6, color=SOFT, va="center")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170, bbox_inches="tight", pad_inches=0.12, facecolor="white")


if __name__ == "__main__":
    main()
