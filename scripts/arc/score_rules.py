#!/usr/bin/env python3
"""Ways of picking the two answers of a test from the guesses of a per-task sleep run with --scores.

The saved file holds, per test, the distinct guesses, the number of views behind each, and the table L[view, guess] of the
log-probability each view gives each guess. A rule turns that into one score per guess; the two best are the answers.

  count        the number of views that produced the guess (the plain vote)
  mean         the mean over views of L (every view multiplied in, however far off it is)
  median       the median over views of L
  clipM        the mean over views of max(L - the view's best L, -M): how far behind the view's own favourite the guess is,
               counted at most M. Small M approaches the plain vote, large M the mean.
  shareT       the mean over views of softmax(L / T) over the guesses: every view spreads one vote over the guesses
  rank         the mean over views of the guess's rank in the view's ordering

Several members (files, or one member in parts joined by +) are scored together when their saved tables hold the per-cell
log-probabilities: a guess of one member is then scored by every member that kept its output shape (`--together`).

    python scripts/arc/score_rules.py runs/a/sleep/x.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def rules(table: np.ndarray, count: np.ndarray) -> dict[str, np.ndarray]:
    """table (V,C) with nan where a view cannot hold a guess; count (C,). Every rule gives a score per guess, larger is better."""

    held = ~np.isnan(table)
    filled = np.where(held, table, -np.inf)
    behind = filled - filled.max(axis=1, keepdims=True)                      # 0 for the view's favourite, negative for the rest
    out = {"count": count.astype(float), "mean": np.nanmean(table, axis=0), "median": np.nanmedian(table, axis=0)}
    for m in (2, 5, 10, 20, 50, 100):
        out[f"clip{m}"] = np.maximum(behind, -m).mean(axis=0)
    for t in (1, 3, 10, 30):
        share = np.exp(behind / t)
        out[f"share{t}"] = (share / share.sum(axis=1, keepdims=True)).mean(axis=0)
    out["rank"] = -np.argsort(np.argsort(-filled, axis=1), axis=1).mean(axis=0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    for item in args.files:
        tasks, saved = {}, {}
        for part in item.split("+"):
            tasks.update({task["index"]: task for task in json.loads(Path(part).read_text())["per_task"]})
            with np.load(Path(part).with_suffix(".scores.npz")) as f:
                saved.update({key: f[key] for key in f.files})
        solved: dict[str, list] = {}
        for index, task in sorted(tasks.items()):
            per_rule: dict[str, list] = {}
            for j in range(task["tests"]):
                key = f"{index}_{j}_"
                if key + "table" not in saved:                                # no valid guess at all
                    for name in solved or {"count": 0}:
                        per_rule.setdefault(name, []).append((0.0, 0.0, 0.0))
                    continue
                right = saved[key + "right"]
                for name, score in rules(saved[key + "table"], saved[key + "count"]).items():
                    order = np.argsort(-score, kind="stable")
                    per_rule.setdefault(name, []).append((float(right[order[0]]), float(right[order[:2]].any()), float(right[order[:3]].any())))
                per_rule.setdefault("any guess", []).append((float(right.any()),) * 3)
            for name, values in per_rule.items():
                solved.setdefault(name, []).append(np.mean(values, axis=0))
        print(f"{item}: {len(tasks)} tasks")
        for name, values in solved.items():
            one, two, three = 100 * np.mean(values, axis=0)
            print(f"  {name:10s} one guess {one:5.1f}   two guesses {two:5.1f}   three {three:5.1f}")


if __name__ == "__main__":
    main()
