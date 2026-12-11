#!/usr/bin/env python3
"""The stream of evaluation tasks: a table and a figure from the per-task sleep results.

The 400 evaluation tasks are cut into four blocks of 100 (every fourth task). Blocks 0, 1, 2 are met one after another and a
sleep after each trains the model on the demonstration pairs of all blocks met so far (runs arc30_stream_sleep{1,2,3}_s0);
the control runs (arc30_stream_control{1,2,3}_s0) train as long on the training tasks alone. Block 3 is never slept on: it is
the probe of new tasks. Reported, each as the share of tests solved with two guesses (vote2) and with one (vote1):

  new tasks     the probe block after 0, 25 and 100 steps of per-task sleep, against the number of evaluation tasks slept on;
  met again     blocks 0, 1, 2 answered with no per-task sleep (0 steps) before and after the sleeps, block 0 also after 25 steps.

Values of the model before any sleep come from its earlier results where they exist (the per-task lists of the two halves).
Missing files are skipped, so the script can be run while results come in.

    python scripts/arc/stream_figure.py --out docs/reports/2026-12-11-stream
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "runs" / "arc30_refine3_given_moved_more_s0" / "sleep"


def block(path: Path, offset: int) -> dict[str, tuple[float, float]] | None:
    """Per-task (vote1, vote2) of the tasks of one block in a result file, by task name."""
    if not path.exists():
        return None
    rows = [r for r in json.loads(path.read_text())["per_task"] if r["index"] % 4 == offset]
    return {r["name"]: (r["vote1"], r["vote2"]) for r in rows} if len(rows) == 100 else None


def mean(result: dict | None, which: int = 1) -> float:
    return float("nan") if result is None else 100 * float(np.mean([v[which] for v in result.values()]))


def changed(before: dict | None, after: dict | None) -> str:
    if before is None or after is None:
        return ""
    won = sum(after[n][1] > before[n][1] for n in before)
    lost = sum(after[n][1] < before[n][1] for n in before)
    return f"+{won} -{lost}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "reports" / "2026-12-11-stream")
    args = parser.parse_args()
    stage = lambda kind, k: REPO / "runs" / f"arc30_stream_{kind}{k}_s0" / "sleep"  # noqa: E731
    before = {  # the model before any sleep: (block, steps) -> result
        (3, 0): block(BASE / "stream_probe_s0.json", 3), (3, 25): block(BASE / "stream_probe_s25.json", 3), (3, 100): block(BASE / "stream_probe_s100.json", 3) or block(BASE / "odd_30k_s100_free_moved_sc.json", 3),
        (0, 0): block(BASE / "reading_s0_read.json", 0), (0, 25): block(BASE / "stream_block0_s25.json", 0) or block(BASE / "reading_s25_read.json", 0), (0, 100): block(BASE / "even_30k_s100_free_moved_sc.json", 0),
        (1, 0): block(BASE / "stream_block1_s0.json", 1), (2, 0): block(BASE / "reading_s0_read.json", 2),
    }
    table: dict[str, list] = {}
    print("new tasks (probe block, never slept on): two guesses, one guess, tasks won and lost against the model before any sleep")
    for kind, label in (("sleep", "slept on evaluation tasks"), ("control", "training tasks only")):
        for steps in (0, 25, 100):
            row = [before[(3, steps)]] + [block(stage(kind, k) / f"probe_s{steps}.json", 3) for k in (1, 2, 3)]
            table[f"{kind}_{steps}"] = [mean(r) for r in row]
            print(f"  {label:26s} {steps:3d} steps  " + "  ".join(f"{mean(r):5.1f} ({mean(r, 0):5.1f}) {changed(row[0], r):8s}" for r in row))
    print("met again: answered with no per-task sleep unless said; columns are before any sleep, after sleep 1, 2, 3")
    for b, steps in ((0, 0), (0, 25), (1, 0), (2, 0)):
        row = [before[(b, steps)]] + [block(stage("sleep", k) / f"block{b}_s{steps}.json", b) for k in (1, 2, 3)]
        table[f"block{b}_{steps}"] = [mean(r) for r in row]
        print(f"  block {b} (first slept on in sleep {b + 1}) {steps:3d} steps  " + "  ".join(f"{mean(r):5.1f} {changed(row[0], r):8s}" for r in row))
    if before[(0, 100)] is not None:
        print(f"  block 0 before any sleep, 100 steps of per-task sleep: {mean(before[(0, 100)]):.1f}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stream.json").write_text(json.dumps(table, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [0, 100, 200, 300]
    colors = {0: "#9aa0a6", 25: "#e8710a", 100: "#1a73e8"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for steps in (0, 25, 100):
        left.plot(x, table[f"sleep_{steps}"], "-o", color=colors[steps], lw=2, ms=5, label=f"{steps} steps of adaptation")
        left.plot(x, table[f"control_{steps}"], "--o", color=colors[steps], lw=1.2, ms=3, mfc="white")
    left.plot([], [], "--", color="#555555", lw=1.2, label="dashed: same extra training,\ntraining tasks only")
    left.set_title("New tasks (100 never slept on)", loc="left", fontsize=11)
    left.set_xlabel("evaluation tasks met and slept on")
    left.set_ylabel("tests solved, two guesses (%)")
    left.set_xticks(x)
    left.legend(frameon=False, fontsize=8)
    for key, color, label in (("block0_0", "#1a73e8", "block 0, no adaptation"), ("block0_25", "#e8710a", "block 0, 25 steps"),
                              ("block1_0", "#7b61c9", "block 1, no adaptation"), ("block2_0", "#188038", "block 2, no adaptation")):
        right.plot([0, 1, 2, 3], table[key], "-o", color=color, lw=2, ms=5, label=label)
    if before[(0, 100)] is not None:
        right.axhline(mean(before[(0, 100)]), color="#1a73e8", lw=1, ls=":")
        right.text(3.02, mean(before[(0, 100)]), "block 0 before sleep,\n100 steps", fontsize=7, va="center", color="#1a73e8")
    right.set_title("Tasks met again (block k is first slept on in sleep k+1)", loc="left", fontsize=11)
    right.set_xlabel("sleeps so far")
    right.set_xticks([0, 1, 2, 3])
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(args.out / "stream.png", dpi=180)
    print(f"wrote {args.out / 'stream.png'}")


if __name__ == "__main__":
    main()
