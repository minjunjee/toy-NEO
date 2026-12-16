#!/usr/bin/env python3
"""Pick the two answers of every test from the guesses of several per-task sleeps, every guess scored by every member.

Each member (a result of scripts/arc/sleep_per_task.py --scores; parts joined by +) saved its distinct guesses, the table
L[view, guess] of the log-probability each of its views gives each of its guesses, and for its main output shapes every
view's log-probability of each colour at each cell. So a guess that only another member produced can be scored by this
member's views too: the log-probabilities of its cells are added up (a shape the member did not keep cannot be scored and
counts as as far behind as a guess can be).

For every member and guess a rule gives one number between 0 and 1; the numbers are added over the members and the two
best guesses are the answers.

  votes     the share of the member's views that produced exactly this guess (the plain vote, every member one voice)
  clipM     how far behind its own favourite a view finds the guess, in log-probability, at most M: the mean over the views
            of 1 - min(behind, M) / M. With small M close to the plain vote, with large M every view is multiplied in.
  shareT    every view spreads one vote over all the guesses in proportion to exp(log-probability / T); the mean over views
  cellM     the same as clipM cell by cell: for every cell of the guess, how far behind the view's favourite colour for that
            cell the guess's colour is, at most M; the mean over cells and views of 1 - min(behind, M) / M. A guess close to
            what most views say in most cells scores high even when no view produced it whole. Guesses whose shape the
            member did not keep, and views that cannot hold the shape, count as 0.

`--cells` adds guesses no view produced as a whole: for every member and its most frequent output shape, the grid whose
every cell has the colour with the highest mean probability over the member's views. They are scored like the others.

The rule is chosen on one half of the tasks and read on the other (`--halves`): the tasks are split by their index.

    python scripts/arc/score_together.py runs/a/sleep/x.json runs/b/sleep/y.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from evals.arc import crop  # noqa: E402


def load(item: str) -> tuple[dict, dict]:
    tasks, saved = {}, {}
    for part in item.split("+"):
        tasks.update({task["index"]: task for task in json.loads(Path(part).read_text())["per_task"]})
        with np.load(Path(part).with_suffix(".scores.npz")) as f:
            saved.update({key: f[key] for key in f.files})
    return tasks, saved


def member_table(saved: dict, key: str, grids: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """L[view, guess] of one member for the given guesses (nan: the view cannot hold it, or the member kept no table for its shape),
    and the number of the member's views that produced each."""

    if key + "table" not in saved:              # the member had no valid guess for this test
        return np.full((1, len(grids)), np.nan, dtype=np.float32), np.zeros(len(grids))
    own = {grid.tobytes(): i for i, grid in enumerate(saved[key + "grids"])}
    table, count = saved[key + "table"], saved[key + "count"]
    shapes = {}
    while f"{key}shape{len(shapes)}" in saved:
        shapes[tuple(int(x) for x in saved[f"{key}shape{len(shapes)}"])] = len(shapes)
    out, votes = np.full((table.shape[0], len(grids)), np.nan, dtype=np.float32), np.zeros(len(grids))
    others: dict[int, list] = {}                 # guesses of other members, by the kept shape they have
    for c, grid in enumerate(grids):
        if grid.tobytes() in own:
            out[:, c], votes[c] = table[:, own[grid.tobytes()]], count[own[grid.tobytes()]]
            continue
        g = crop(grid)
        if g.shape in shapes:
            others.setdefault(shapes[g.shape], []).append((c, g))
    for number, items in others.items():
        cells, rest, holds = saved[f"{key}cells{number}"], saved[f"{key}rest{number}"], saved[f"{key}holds{number}"]
        rows, cols = np.arange(cells.shape[1])[None, :, None], np.arange(cells.shape[2])[None, None, :]
        for start in range(0, len(items), 64):
            part = items[start: start + 64]
            stack = np.stack([g for _, g in part]).astype(np.int64)                         # (C,h,w)
            scores = cells[:, rows, cols, stack].sum(axis=(2, 3), dtype=np.float32) + rest[:, None]     # (V,C)
            scores[~holds] = np.nan
            out[:, [c for c, _ in part]] = scores
    return out, votes


def cell_rules(saved: dict, key: str, grids: list[np.ndarray], limits: tuple[float, ...] = (1.0, 3.0, 10.0)) -> dict[str, np.ndarray]:
    """For every guess, the mean over the member's views and the guess's cells of how close the guess's colour is to the view's
    favourite colour of that cell (1 the favourite, 0 at least `limit` behind in log-probability)."""

    out = {f"cell{limit:g}": np.zeros(len(grids)) for limit in limits}
    shapes = {}
    while f"{key}shape{len(shapes)}" in saved:
        shapes[tuple(int(x) for x in saved[f"{key}shape{len(shapes)}"])] = len(shapes)
    behind_of: dict[int, np.ndarray] = {}
    for c, grid in enumerate(grids):
        g = crop(grid)
        number = shapes.get(g.shape)
        if number is None:
            continue
        if number not in behind_of:
            cells = saved[f"{key}cells{number}"].astype(np.float32)
            behind_of[number] = cells.max(axis=-1, keepdims=True) - cells                      # (V,h,w,10), 0 at the favourite colour
        holds = saved[f"{key}holds{number}"]
        behind = np.take_along_axis(behind_of[number], np.broadcast_to(g.astype(np.int64)[None, ..., None], (*behind_of[number].shape[:3], 1)), axis=-1)[..., 0]
        for limit in limits:
            near = (1.0 - np.minimum(behind, limit) / limit).mean(axis=(1, 2))                 # (V,)
            out[f"cell{limit:g}"][c] = float(np.where(holds, near, 0.0).mean())
    return out


def cell_guess(saved: dict, key: str, size: int) -> np.ndarray | None:
    """The grid of the member's most frequent output shape whose every cell has the colour with the highest mean probability over the views."""

    if key + "cells0" not in saved or not saved[key + "holds0"].any():
        return None
    cells = saved[key + "cells0"][saved[key + "holds0"]].astype(np.float32)          # (V,h,w,10)
    best = np.exp(cells).mean(axis=0).argmax(axis=-1).astype(np.uint8)
    out = np.full((size, size), 10, dtype=np.uint8)
    out[: best.shape[0], : best.shape[1]] = best
    return out


def rules(table: np.ndarray, votes: np.ndarray) -> dict[str, np.ndarray]:
    filled = np.where(np.isnan(table), -np.inf, table)
    best = filled.max(axis=1, keepdims=True)
    behind = np.where(np.isfinite(best), best - filled, np.inf)                   # 0 for the view's favourite
    out = {"votes": votes / max(len(table), 1)}
    for m in (2, 5, 10, 20, 50, 100, 200):
        out[f"clip{m}"] = (1.0 - np.minimum(behind, m) / m).mean(axis=0)
    for t in (1, 3, 10, 30):
        share = np.exp(-behind / t)
        out[f"share{t}"] = (share / np.maximum(share.sum(axis=1, keepdims=True), 1e-30)).mean(axis=0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--halves", action="store_true", help="also report the two halves of the tasks (every other task in the order of their index)")
    parser.add_argument("--cell-rules", action="store_true", help="also the cell-by-cell rules (slow)")
    parser.add_argument("--cells", action="store_true", help="add, per member, the guess made cell by cell from the mean probabilities of its views")
    parser.add_argument("--out", type=Path, help="save, per rule, the per-task scores (one, two, three guesses)")
    args = parser.parse_args()
    members = [load(item) for item in args.files]
    shared = sorted(set.intersection(*(set(tasks) for tasks, _ in members)))
    solved: dict[str, list] = {}
    for index in shared:
        per_rule: dict[str, list] = {}
        for j in range(members[0][0][index]["tests"]):
            key = f"{index}_{j}_"
            grids, right = {}, {}
            for _, saved in members:
                if key + "grids" in saved:
                    for grid, is_right in zip(saved[key + "grids"], saved[key + "right"]):
                        grids.setdefault(grid.tobytes(), grid)
                        right[grid.tobytes()] = bool(is_right)
            answer = next((saved[key + "answer"] for _, saved in members if key + "answer" in saved), None)
            if args.cells and grids and answer is not None:
                for _, saved in members:
                    made = cell_guess(saved, key, answer.shape[-1])
                    if made is not None and made.tobytes() not in grids:
                        grids[made.tobytes()], right[made.tobytes()] = made, bool((made == answer).all())
            if not grids:
                per_rule.setdefault("any guess", []).append((0.0, 0.0, 0.0))
                continue
            order = list(grids)
            is_right = np.array([right[k] for k in order])
            total: dict[str, np.ndarray] = {}
            for _, saved in members:
                listed = [grids[k] for k in order]
                for name, score in {**rules(*member_table(saved, key, listed)), **(cell_rules(saved, key, listed) if args.cell_rules else {})}.items():
                    total[name] = total.get(name, 0.0) + score
            for name, score in total.items():
                best = np.argsort(-score, kind="stable")
                per_rule.setdefault(name, []).append((float(is_right[best[0]]), float(is_right[best[:2]].any()), float(is_right[best[:3]].any())))
            per_rule.setdefault("any guess", []).append((float(is_right.any()),) * 3)
        for name in list(dict.fromkeys([*solved, *per_rule])):
            values = per_rule.get(name) or [(0.0, 0.0, 0.0)]
            solved.setdefault(name, []).append(np.mean(values, axis=0))
    for item, (tasks, _) in zip(args.files, members):
        print(f"{item}: vote1 {100 * np.mean([tasks[i]['vote1'] for i in shared]):.1f} vote2 {100 * np.mean([tasks[i]['vote2'] for i in shared]):.1f}")
    print(f"together on {len(shared)} tasks")
    halves = [("all", np.ones(len(shared), dtype=bool))]
    if args.halves:
        first = np.arange(len(shared)) % 2 == 0
        halves += [("first half", first), ("second half", ~first)]
    for name, values in solved.items():
        values = np.array(values)
        line = "   ".join(f"{label}: one {100 * values[keep, 0].mean():5.1f} two {100 * values[keep, 1].mean():5.1f}" for label, keep in halves)
        print(f"  {name:10s} {line}")
    if args.out:
        args.out.write_text(json.dumps({"tasks": shared, "rules": {name: np.array(values).tolist() for name, values in solved.items()}}) + "\n")


if __name__ == "__main__":
    main()
