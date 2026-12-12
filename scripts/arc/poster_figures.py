#!/usr/bin/env python3
"""Draft figures for the poster, from the result files of the stacking experiments on ARC-AGI-1 (2026-12-11 and 12).

Colours: blue for the stacked (slept) model, orange for a second condition, gray dashed for the control or the model
before any sleep. Every figure is one claim; the numbers are two-guess shares of tests solved unless the axis says other.

  stacked.png    tasks met again get cheap: blocks answered with no per-task sleep, by the number of sleeps since they were
                 met, pooled over the four folds of the stream, with the same tasks before any sleep; and the reading start.
  retention.png  old knowledge: unseen examples of the training tasks, frozen, after each sleep and through the relearning
                 rounds (mean over the four folds), against the control that only saw training tasks.
  transfer.png   new tasks: stacked minus control, with 95% intervals, for the evaluation tasks never slept on (pooled folds)
                 and for all 400 when the stacked tasks were new ARC-AGI-2 tasks.
  reuse.png      reusing an existing code is reliable: tasks answered by reading, by reusing a stored code, by a newly fitted
                 code, or by none, with the share of them solved.
  codes.png      shared codes: tasks per code against accuracy on unseen examples of training tasks, for the codebook runs.
  scale.png      30-cell model: new ARC tasks against re-ARC tasks known, in pretraining and with 50 tasks stacked in sleep on
                 100, 200 and 300; and the sleep's gain on new tasks by how much was known.

    python scripts/arc/poster_figures.py --out docs/reports/2026-12-11-stream/poster
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
REPORT = REPO / "docs" / "reports" / "2026-12-11-stream"
RUNS = REPO / "runs"
BLUE, ORANGE, GRAY, INK, MUTED = "#1a73e8", "#e8710a", "#80868b", "#202124", "#5f6368"


def style(ax, title: str | None = None) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bdc1c6")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#eceff1", lw=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK)


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPORT / "poster")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folds = load(REPORT / "stream_folds.json")
    arc2 = load(REPORT / "arc2.json")

    # stacked tasks get cheap
    if folds:
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
        ages = sorted(folds["met"], key=int)
        before = [folds["met"][a]["before"] for a in ages]
        after = [folds["met"][a]["after"] for a in ages]
        x = np.arange(len(ages))
        left.bar(x - 0.18, before, 0.34, color="#dadce0", label="same tasks, before any sleep")
        left.bar(x + 0.18, after, 0.34, color=BLUE, label="after sleeps, no per-task adaptation")
        for i, a in enumerate(ages):
            m = folds["met"][a]
            left.text(x[i] + 0.18, after[i] + 0.8, f"{after[i]:.0f}%", ha="center", fontsize=9, color=INK)
            left.text(x[i], -5.5, f"won {m['won']}, lost {m['lost']}", ha="center", fontsize=8, color=MUTED)
        left.set_xticks(x, [f"{a} sleep{'s' if a != '1' else ''}" for a in ages])
        left.set_ylim(-7, 40)
        left.set_ylabel("tests solved (%)", color=MUTED, fontsize=9)
        left.legend(frameon=False, fontsize=8, loc="upper left")
        style(left, "Stacked tasks are solved without adaptation")
        reading = {k: load(RUNS / "arc30_refine3_given_moved_more_s0" / "sleep" / f"{k}.json") for k in
                   ("reading_s0_read", "reading_s25_read", "even_30k_s100_free_moved_sc", "reading_s25_random", "reading_s100_random", "reading_s400_random")}
        if all(reading.values()):
            v = {k: 100 * d["vote2"] for k, d in reading.items()}
            right.plot([0, 25, 100], [v["reading_s0_read"], v["reading_s25_read"], v["even_30k_s100_free_moved_sc"]], "-o", color=BLUE, lw=2, ms=5)
            right.plot([25, 100, 400], [v["reading_s25_random"], v["reading_s100_random"], v["reading_s400_random"]], "--o", color=GRAY, lw=1.6, ms=4, mfc="white")
            right.text(108, v["even_30k_s100_free_moved_sc"] + 1, "code starts from\nthe programmer's reading", fontsize=8, color=BLUE)
            right.text(150, v["reading_s400_random"] - 9, "code starts at random", fontsize=8, color=MUTED)
            right.set_xscale("symlog", linthresh=25)
            right.set_xticks([0, 25, 100, 400], ["0", "25", "100", "400"])
            right.set_xlabel("adaptation steps on the task", color=MUTED, fontsize=9)
            right.set_ylim(0, 45)
            style(right, "Reading makes adaptation short")
        fig.tight_layout()
        fig.savefig(args.out / "stacked.png", dpi=200)
        plt.close(fig)

    # old knowledge
    rows = {f: load(REPORT / (f"relearn_f{f}.json" if f != 3 else "relearn.json")) for f in range(4)}
    rows = {f: r for f, r in rows.items() if r}
    if rows:
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        labels = [(r["phase"], r["step"]) for r in next(iter(rows.values()))]
        keep = [i for i, (p, s) in enumerate(labels) if s in ("start", "004000", "001000")]
        names = []
        for i in keep:
            p, s = labels[i]
            names.append({"before any sleep": "before", "after three sleeps": "3 sleeps"}.get(p, p.replace("refresher", "relearn").replace("sleep again", "sleep")))
        old = np.array([[rows[f][i]["old"] for i in keep] for f in rows])
        met = np.array([[rows[f][i]["met"] for i in keep] for f in rows])
        x = np.arange(len(keep))
        ax.plot(x, old.mean(0), "-o", color=BLUE, lw=2, ms=5, label="old tasks: unseen examples of training tasks")
        ax.plot(x, met.mean(0), "-o", color=ORANGE, lw=2, ms=5, label="stacked tasks, no adaptation")
        ax.axhline(83.0, color=GRAY, ls="--", lw=1.2)
        ax.text(len(keep) - 0.6, 83.8, "control, training tasks only", fontsize=8, color=MUTED, ha="right")
        ax.set_xticks(x, names, fontsize=8)
        ax.set_ylim(0, 90)
        ax.set_ylabel("solved (%), mean of 4 folds", color=MUTED, fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="center right")
        style(ax, "Old knowledge pays once, then holds; relearning brings it back")
        fig.tight_layout()
        fig.savefig(args.out / "retention.png", dpi=200)
        plt.close(fig)

    # replay
    replay = load(REPORT / "replay.json")
    if replay:
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
        kinds = [("new block only", "nothing", GRAY, "--"), ("all met blocks, no training tasks", "met blocks only", ORANGE, "--"),
                 ("new block + training tasks", "new block + training tasks", ORANGE, "-"), ("all met blocks + training tasks", "everything", BLUE, "-")]
        for key, label, color, ls in kinds:
            old = [80.7] + [replay[f"{key} {k}"]["old"] for k in (1, 2, 3)]
            first = [14.5] + [replay[f"{key} {k}"]["met"][0] for k in (1, 2, 3)]
            width = 3.2 if color == BLUE else 2
            left.plot([0, 1, 2, 3], old, ls, marker="o", color=color, lw=width, ms=4, label=label, alpha=0.9 if color == BLUE else 1.0)
            right.plot([0, 1, 2, 3], first, ls, marker="o", color=color, lw=width, ms=4)
        left.set_ylabel("solved (%)", color=MUTED, fontsize=9)
        for ax, title in ((left, "Old tasks: unseen examples of training tasks"), (right, "First stacked block, no adaptation")):
            ax.set_xticks([0, 1, 2, 3], ["before", "1 sleep", "2", "3"])
            ax.set_ylim(0, 90 if ax is left else 45)
            style(ax, title)
        handles, labels = left.get_legend_handles_labels()
        fig.legend(handles[::-1], labels[::-1], frameon=False, fontsize=8, ncol=4, loc="lower center", title="replayed in sleep", title_fontsize=8)
        fig.suptitle("Without replay, what was learned collapses", x=0.01, ha="left", fontsize=12, color=INK)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        fig.savefig(args.out / "replay.png", dpi=200)
        plt.close(fig)

    # what moves transfer at proxy size: tasks and examples in pretraining, against ways of teaching
    def unseen(run: str, key: str = "zero_vote2"):
        path = RUNS / run / "eval" / "detail_heldout.json"
        if not path.exists():
            return None
        d = json.loads(path.read_text())["detail"]
        return 100 * float(np.mean(np.asarray(d[key], dtype=float)[100:]))
    tasks_curve = [(n, unseen(f"arc16_ntasks{n}_s0")) for n in (25, 50, 100)]
    examples_curve = [(k, unseen(f"arc16_ntasks100_k{k}_s0")) for k in (4, 16, 64)] + [(240, unseen("arc16_ntasks100_s0"))]
    teach = [("no\nteaching", unseen("arc16_ntasks100_s0")), ("predict\nfamilies", unseen("arc16_taught100_s0")), ("families\nas material", unseen("arc16_sketch100_s0")),
             ("teacher\npairs", unseen("arc16_paired_teacher_s0")), ("random\npairs", unseen("arc16_paired_random_s0"))]
    if all(v is not None for _, v in tasks_curve + examples_curve) and all(v is not None for _, v in teach):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        axes[0].plot([n for n, _ in tasks_curve], [v for _, v in tasks_curve], "-o", color=BLUE, lw=2, ms=5)
        axes[0].set_xlabel("tasks in pretraining", color=MUTED, fontsize=9)
        axes[0].set_xticks([25, 50, 100])
        style(axes[0], "More tasks")
        axes[1].plot([k for k, _ in examples_curve], [v for _, v in examples_curve], "-o", color=BLUE, lw=2, ms=5)
        axes[1].set_xscale("log")
        axes[1].set_xticks([4, 16, 64, 240], ["4", "16", "64", "~240"])
        axes[1].set_xlabel("examples per task (100 tasks)", color=MUTED, fontsize=9)
        axes[1].annotate("an ARC task has 3 or 4", (4, 0.6), xytext=(4.6, 4.6), fontsize=8, color=ORANGE, arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.8})
        style(axes[1], "More examples of each task")
        x = np.arange(len(teach))
        axes[2].bar(x, [v for _, v in teach], 0.6, color=[GRAY] + [ORANGE] * (len(teach) - 1))
        axes[2].set_xticks(x, [n for n, _ in teach], fontsize=7.5)
        style(axes[2], "Teaching the decomposition")
        for ax in axes:
            ax.set_ylim(0, 10)
        axes[0].set_ylabel("new re-ARC tasks solved, frozen (%)", color=MUTED, fontsize=9)
        fig.suptitle("What lets knowledge reach new tasks (16-cell model, 103 new tasks)", x=0.01, ha="left", fontsize=12, color=INK)
        fig.tight_layout()
        fig.savefig(args.out / "transfer_sources.png", dpi=200)
        plt.close(fig)

    # stacking at proxy size: examples per stacked task
    stack = load(REPORT / "stack16.json")
    if stack:
        ks = [("k4", 4), ("k16", 16), ("k64", 64), ("all", 240)]
        got = [(n, stack.get(f"fit30_vote2 halves {k} new"), stack.get(f"zero_vote2 halves {k} stacked")) for k, n in ks]
        if all(a and b for _, a, b in got):
            fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
            xs = [n for n, _, _ in got]
            right.errorbar(xs, [a["minus_control"] for _, a, _ in got], yerr=np.array([[a["minus_control"] - a["ci"][0], a["ci"][1] - a["minus_control"]] for _, a, _ in got]).T,
                           fmt="-o", color=BLUE, capsize=3, ms=5)
            right.axhline(0, color=GRAY, ls="--", lw=1)
            left.plot(xs, [b["value"] for _, _, b in got], "-o", color=BLUE, lw=2, ms=5)
            left.axhline(got[0][2]["control"], color=GRAY, ls="--", lw=1)
            left.text(5, got[0][2]["control"] + 2, "control", fontsize=8, color=MUTED)
            left.set_ylim(0, 75)
            for ax, title, ylabel in ((left, "Stacked tasks, frozen", "solved (%)"), (right, "New tasks, stacked minus control", "points (code fitting)")):
                ax.set_xscale("log")
                ax.set_xticks([4, 16, 64, 240], ["4", "16", "64", "~240"])
                ax.set_xlabel("examples per stacked task", color=MUTED, fontsize=9)
                ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
                style(ax, title)
            right.annotate("an ARC task has 3 or 4", (4, got[0][1]["minus_control"]), xytext=(5, 6.5), fontsize=8, color=ORANGE,
                           arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.8})
            fig.suptitle("Stacking in sleep reaches new tasks only with many real examples (16-cell model)", x=0.01, ha="left", fontsize=12, color=INK)
            fig.tight_layout()
            fig.savefig(args.out / "stack_examples.png", dpi=200)
            plt.close(fig)

    # sequential sleeps at proxy size: new ARC tasks after each sleep
    seq = load(REPORT / "seq16.json")
    if seq and all(f"fit30_vote2 all {k}" in seq for k in (1, 2, 3)):
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        xs = [0, 34, 68, 103]
        first = seq["fit30_vote2 all 1"]
        base = 6.7
        for kind, color, label in (("all", BLUE, "stacked with all examples"), ("k4", ORANGE, "stacked with 4 examples per task")):
            both = [kind, "r" + kind] if all(f"fit30_vote2 r{kind} {k}" in seq for k in (1, 2, 3)) else [kind]
            ys = [base] + [float(np.mean([seq[f"fit30_vote2 {o} {k}"]["value"] for o in both])) for k in (1, 2, 3)]
            ax.plot(xs, ys, "-o", color=color, lw=2, ms=5, label=label + (", mean of two task orders" if len(both) > 1 else ""))
        ax.plot(xs, [base] + [seq[f"fit30_vote2 all {k}"]["control"] for k in (1, 2, 3)], "--o", color=GRAY, lw=1.5, ms=4, mfc="white", label="control, same training on old tasks")
        ax.set_xticks(xs)
        ax.set_xlabel("tasks stacked in sleep (three sleeps)", color=MUTED, fontsize=9)
        ax.set_ylabel("new ARC tasks solved, code fitting (%)", color=MUTED, fontsize=9)
        ax.set_ylim(0, 16)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        style(ax, "Each sleep makes new tasks cheaper, with many examples")
        fig.tight_layout()
        fig.savefig(args.out / "seq_examples.png", dpi=200)
        plt.close(fig)

    # how much is known, at 30 cells: the pretraining curve with the sleeps on it, and the sleep's gain on new tasks by base
    scale = load(REPORT / "scale30.json")
    if scale and "pretraining 300" in scale:
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
        key = "fit30_vote2"
        pre = []
        for n, names in ((100, ["100"]), (200, ["200"]), (300, ["300"]), (350, ["350a", "350b"]), (400, ["400"])):
            got = [scale[f"pretraining {m}"][key]["evaluation"] for m in names if f"pretraining {m}" in scale]
            if got:
                pre.append((n, float(np.mean(got))))
        left.plot([n for n, _ in pre], [v for _, v in pre], "-o", color=GRAY, lw=2, ms=5, label="pretraining on n tasks")
        first = True
        for base in (100, 200, 300):
            s = scale.get(f"sleep on {base}, ARC evaluation {key}")
            if s:
                left.plot([base, base + 50], [s["against"], s["value"]], "-", color=BLUE, lw=1.5)
                left.plot([base + 50], [s["value"]], "o", color=BLUE, ms=6, label="n tasks, then 50 stacked in sleep" if first else None)
                left.plot([base], [s["against"]], "o", color=BLUE, ms=5, mfc="white", label="its control, same steps on old tasks" if first else None)
                first = False
        s = scale.get(f"sleep on 300, all 100 stacked, ARC evaluation {key}")
        if s:
            left.plot([300, 400], [s["against"], s["value"]], ":", color=BLUE, lw=1.5)
            left.plot([400], [s["value"]], "D", color=BLUE, ms=5, label="300 tasks, then 100 stacked")
        left.set_xticks([100, 200, 300, 350, 400])
        left.set_xlabel("re-ARC tasks known", color=MUTED, fontsize=9)
        left.set_ylabel("new ARC tasks solved, code fitting (%)", color=MUTED, fontsize=9)
        left.legend(frameon=False, fontsize=8, loc="upper left")
        style(left, "Pretraining against sleep, 30-cell model")
        for i, (part, label, marker) in enumerate((("new re-ARC 350-399", "new re-ARC tasks", "o"), ("ARC evaluation", "new ARC tasks", "s"))):
            pts = [(base, scale[f"sleep on {base}, {part} {key}"]) for base in (100, 200, 300) if f"sleep on {base}, {part} {key}" in scale]
            if pts:
                xs = np.array([b for b, _ in pts]) + (i - 0.5) * 12
                ys = np.array([v["difference"] for _, v in pts])
                err = np.array([[v["difference"] - v["ci"][0], v["ci"][1] - v["difference"]] for _, v in pts]).T
                right.errorbar(xs, ys, yerr=err, fmt=marker, color=[BLUE, ORANGE][i], ms=5, capsize=3, label=label)
        right.axhline(0, color=GRAY, lw=1, ls="--")
        right.set_xticks([100, 200, 300])
        right.set_xlabel("re-ARC tasks known before the sleep", color=MUTED, fontsize=9)
        right.set_ylabel("stacked minus control (points)", color=MUTED, fontsize=9)
        right.legend(frameon=False, fontsize=8, loc="upper right")
        style(right, "Gain on new tasks from stacking 50 tasks in sleep")
        fig.tight_layout()
        fig.savefig(args.out / "scale.png", dpi=200)
        plt.close(fig)

    # the main 30-cell stream: tasks known from 100 to 400 by three sleeps, against control and pretraining
    main30 = load(REPORT / "main30.json")
    if main30 and main30["points"]:
        pts = main30["points"]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
        key = "fit30_vote2"
        xs = [100, 200, 300, 400]
        for line, color, ls, label in (("all", BLUE, "-", "stacked in sleep, all examples"), ("k4", ORANGE, "-", "stacked in sleep, 4 examples per task"),
                                       ("control", GRAY, "--", "control: same steps on the first 100")):
            got = [(x, pts[f"{line} {k}"][key]["evaluation"]) for k, x in enumerate(xs) if f"{line} {k}" in pts]
            if len(got) > 1:
                axes[0].plot([x for x, _ in got], [v for _, v in got], ls + "o", color=color, lw=2 if line != "control" else 1.5, ms=5,
                             mfc="white" if line == "control" else color, label=label)
        pre = [(n, pts[f"pretraining {n}"][key]["evaluation"]) for n in xs if f"pretraining {n}" in pts]
        if pre:
            axes[0].plot([n for n, _ in pre], [v for _, v in pre], "-s", color=INK, lw=1.2, ms=4, label="pretraining on as many tasks")
        axes[0].set_xticks(xs)
        axes[0].set_xlabel("re-ARC tasks known", color=MUTED, fontsize=9)
        axes[0].set_ylabel("new ARC tasks solved, code fitting (%)", color=MUTED, fontsize=9)
        axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
        style(axes[0], "New tasks as knowledge grows")
        shades = ["#8ab4f8", "#4285f4", "#174ea6"]
        for k in (1, 2, 3):
            c = main30["learning"].get(f"all {k}")
            if c:
                steps, acc = np.array(c["steps"]), 100 * np.array(c["accuracy"])
                smooth = np.convolve(acc, np.ones(10) / 10, mode="valid")
                axes[1].plot(steps[9:], smooth, color=shades[k - 1], lw=1.8, label=f"sleep {k}: tasks {100 * k}-{100 * k + 99}")
        axes[1].set_xlabel("steps of the sleep", color=MUTED, fontsize=9)
        axes[1].set_ylabel("new block, training batches (%)", color=MUTED, fontsize=9)
        axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
        style(axes[1], "Does each new block converge faster?")
        for line, color in (("all", BLUE), ("k4", ORANGE), ("control", GRAY)):
            got = [(x, pts[f"{line} {k}"][key]["first100"]) for k, x in enumerate(xs) if f"{line} {k}" in pts]
            if len(got) > 1:
                axes[2].plot([x for x, _ in got], [v for _, v in got], ("--" if line == "control" else "-") + "o", color=color, lw=1.8, ms=4,
                             mfc="white" if line == "control" else color)
            got = [(x, pts[f"{line} {k}"][key]["stacked"]) for k, x in enumerate(xs) if f"{line} {k}" in pts and pts[f"{line} {k}"][key]["stacked"] is not None]
            if got and line != "control":
                axes[2].plot([x for x, _ in got], [v for _, v in got], ":o", color=color, lw=1.8, ms=4)
        axes[2].text(0.02, 0.45, "solid: the first 100 tasks, unseen examples\ndotted: tasks stacked so far\ngray dashed: control", transform=axes[2].transAxes, fontsize=7.5, color=MUTED)
        axes[2].set_xticks(xs)
        axes[2].set_xlabel("re-ARC tasks known", color=MUTED, fontsize=9)
        axes[2].set_ylabel("solved, code fitting (%)", color=MUTED, fontsize=9)
        style(axes[2], "Old and stacked tasks")
        fig.tight_layout()
        fig.savefig(args.out / "main.png", dpi=200)
        plt.close(fig)

    # a new task from 4 examples, by how much is known, at 16 and 30 cells
    k16, k30 = load(REPORT / "known.json"), load(REPORT / "known30.json")
    if k16 and k30:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
        for ax, data, title in ((axes[0], k16, "16-cell model, 50 new tasks"), (axes[1], k30, "30-cell model, 50 new tasks")):
            xs = sorted(int(k) for k in data if k.isdigit())
            ax.plot(xs, [data[str(x)]["fit30_vote2"]["after"] for x in xs], "-o", color=BLUE, lw=2, ms=5, label="after one sleep on 4 examples each")
            ax.plot(xs, [data[str(x)]["fit30_vote2"]["before"] for x in xs], "--o", color=GRAY, lw=1.5, ms=4, mfc="white", label="before the sleep")
            ax.set_xticks(xs)
            ax.set_xlabel("re-ARC tasks known before", color=MUTED, fontsize=9)
            style(ax, title)
        axes[0].set_ylabel("new inputs of the new tasks solved (%)", color=MUTED, fontsize=9)
        axes[0].legend(frameon=False, fontsize=8, loc="upper left")
        fig.suptitle("The more is known, the more is learned from 4 examples", x=0.01, ha="left", fontsize=12, color=INK)
        fig.tight_layout()
        fig.savefig(args.out / "known.png", dpi=200)
        plt.close(fig)

    # new tasks
    if folds or arc2:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
        for ax, steps in zip(axes, (0, 25, 100)):
            if folds:
                pts = [(int(k.split("_")[1]) * 100, v) for k, v in folds["new"].items() if k.startswith(f"{steps}_")]
                pts.sort()
                xs = np.array([p[0] for p in pts]) - 6
                ax.errorbar(xs, [p[1]["slept_minus_control"] for p in pts], yerr=np.array([[p[1]["slept_minus_control"] - p[1]["ci"][0], p[1]["ci"][1] - p[1]["slept_minus_control"]] for p in pts]).T,
                            fmt="o", color=BLUE, ms=5, capsize=3, label="ARC-AGI-1 evaluation tasks stacked" if steps == 0 else None)
            if arc2:
                pts = [(int(v["stacked"]), v) for k, v in arc2["new"].items() if k.startswith(f"{steps}_")]
                pts.sort()
                xs = np.array([p[0] for p in pts]) + 6
                ax.errorbar(xs, [p[1]["minus_control"] for p in pts], yerr=np.array([[p[1]["minus_control"] - p[1]["ci"][0], p[1]["ci"][1] - p[1]["minus_control"]] for p in pts]).T,
                            fmt="s", color=ORANGE, ms=5, capsize=3, label="new ARC-AGI-2 tasks stacked" if steps == 0 else None)
            ax.axhline(0, color=GRAY, lw=1, ls="--")
            ax.set_xlabel("tasks stacked", color=MUTED, fontsize=9)
            style(ax, f"{steps} adaptation steps")
        axes[0].set_ylabel("stacked minus control (points)", color=MUTED, fontsize=9)
        axes[0].legend(frameon=False, fontsize=8, loc="lower left")
        fig.suptitle("New tasks do not get cheaper", x=0.01, ha="left", fontsize=12, color=INK)
        fig.tight_layout()
        fig.savefig(args.out / "transfer.png", dpi=200)
        plt.close(fig)

    # reuse
    wake = load(RUNS / "arc30_refine3_given_moved_more_s0" / "wake_stream.json")
    if wake:
        by = wake["all"]["tasks_by_step"]
        order = [("read", "reading reproduces\nthe pairs"), ("reuse", "a stored code\nreproduces them"), ("new", "a newly fitted\ncode does"), ("none", "nothing does")]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        x = np.arange(len(order))
        acc = [100 * (by[k]["vote2"] or 0) for k, _ in order]
        ax.bar(x, acc, 0.55, color=[BLUE, BLUE, ORANGE, "#dadce0"])
        for i, (k, _) in enumerate(order):
            ax.text(x[i], acc[i] + 2, f"{acc[i]:.0f}%\n{by[k]['tasks']} tasks", ha="center", fontsize=9, color=INK)
        ax.set_xticks(x, [n for _, n in order], fontsize=8)
        ax.set_ylim(0, 115)
        ax.set_ylabel("tests solved (%)", color=MUTED, fontsize=9)
        style(ax, "Frozen model: a reused code is right, a hastily fitted one is not")
        fig.tight_layout()
        fig.savefig(args.out / "reuse.png", dpi=200)
        plt.close(fig)

    # codes
    codes = load(REPORT / "codes_usage.json")
    if codes:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        for name, v in codes.items():
            color = GRAY if v["free"] else BLUE
            ax.scatter(v["tasks_per_code"], v["heldout"], s=40, color=color, zorder=3)
            ax.annotate(v["label"], (v["tasks_per_code"], v["heldout"]), textcoords="offset points", xytext=(5, 3), fontsize=7, color=MUTED)
        ax.axvline(28, color=ORANGE, ls="--", lw=1)
        ax.text(29, 14, "a primitive of a hand-written\nARC language: 28 tasks", fontsize=7, color=ORANGE)
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 60], ["1", "3", "10", "30", "60"])
        ax.set_xlabel("tasks that use one code (median)", color=MUTED, fontsize=9)
        ax.set_ylabel("unseen examples of training tasks (%)", color=MUTED, fontsize=9)
        style(ax, "Codes can be forced to be shared, at a cost")
        fig.tight_layout()
        fig.savefig(args.out / "codes.png", dpi=200)
        plt.close(fig)
    print("wrote", sorted(p.name for p in args.out.glob("*.png")))


if __name__ == "__main__":
    main()
