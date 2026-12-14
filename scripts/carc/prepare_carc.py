#!/usr/bin/env python3
"""Compositional-ARC (Mondorf et al., ICLR 2026) as files the ARC data pipeline reads.

An episode of the benchmark has 12 study pairs (six that show one transformation each, two per indicator; six that show two
transformations together) and 10 query pairs that show the three transformations together. A grid holds one object, or two of
which one is never transformed. Nothing of the transformations is given to the learner but the grids.

What this script adds is one rule that knows nothing of the benchmark's transformations: attend to what changed. A grid is cut
into objects (cells of one colour that touch, diagonals included). Of a pair's objects the one that is not the same in the
output is the attended object; an object the episode has shown unchanged next to a changing one is known to stay, and settles
the pairs where nothing or everything seems to change (and the queries at test time, whose outputs are not given). The pair is
then written as: input, the attended object alone; output, the output without the objects that stay; context, the whole input.

Written files (10 x 10 canvases):
  <name>_steps.npz   pairs that show one transformation, two pairs to a task: the one-operation episodes of the hard EM model.
                     `head` holds the true transformation of every task, for the table of codes only, never for training.
  <name>_tasks.npz   pairs that show two or three transformations: two pairs to a task (study), ten to a task (queries).
  <name>_train_pairs.npz  (--episodes) the 22 pairs of every episode together (layers, targets, contexts): DATASETS["carc_episodes"]
                     draws some of them in a random order, so nothing says how many transformations a pair shows.
  <name>_train_mixed.npz  (--mixed) every pair a task of its own, shuffled: nothing says how many transformations a pair shows.
  <name>w_train_*.npz  (--whole) the steps and tasks files with whole grids, nothing cut out: the comparison without attention.
  <name>_episodes.npz  the episodes as given (study_x, study_y, query_x, query_y) and the three true transformations,
                     for evaluation.

    python scripts/carc/prepare_carc.py --root /data/minjun_dev/toy-NEO/arc/carc/split_seed_1860 --out data/carc --name carc1860
"""
from __future__ import annotations

import argparse
import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage

KINDS = ("shape_transformation", "color_transformation", "indicator_transformation")
EIGHT = np.ones((3, 3), dtype=bool)


def name_of(t: dict) -> str:
    return t["type"] + ":" + ",".join(f"{k}={v}" for k, v in sorted(t["kwargs"].items()))


def objects(grid: np.ndarray) -> list[np.ndarray]:
    """The grid's objects as masks: cells of one colour that touch, diagonals included."""
    found = []
    for colour in np.unique(grid):
        if colour:
            labels, count = ndimage.label(grid == colour, structure=EIGHT)
            found += [labels == k + 1 for k in range(count)]
    return found


def stays(pairs) -> set:
    """Objects an episode has shown unchanged next to a changing one, as (colour, cells)."""
    known = set()
    for x, y in pairs:
        parts = objects(x)
        same = [bool((y[m] == x[m]).all()) for m in parts]
        if len(parts) > 1 and sum(same) == len(parts) - 1:
            known |= {(x * m).tobytes() for m, s in zip(parts, same) if s}
    return known


def attend(x: np.ndarray, y: np.ndarray | None, known: set) -> tuple[np.ndarray, np.ndarray, int]:
    """(the attended object alone, the objects that stay, how it was settled: 0 one object, 1 by the change, 2 by what is known to stay, 3 unsettled)."""
    parts = objects(x)
    if len(parts) == 1:
        return x.copy(), np.zeros_like(x), 0
    how = 3
    pick = 0
    changed = [i for i, m in enumerate(parts) if y is not None and not (y[m] == x[m]).all()]
    if len(changed) == 1:
        pick, how = changed[0], 1
    else:
        free = [i for i, m in enumerate(parts) if (x * m).tobytes() not in known]
        if len(free) == 1:
            pick, how = free[0], 2
    layer = x * parts[pick]
    return layer, x - layer, how


def episode(line: str):
    e = json.loads(line)
    study = [(np.array(a, dtype=np.uint8), np.array(b, dtype=np.uint8)) for a, b in e["study_examples"]]
    query = [(np.array(a, dtype=np.uint8), np.array(b, dtype=np.uint8)) for a, b in e["queries"]]
    known = stays(study)
    rows, settled, agree = [], [0, 0, 0, 0], 0
    for x, y in study + query:
        layer, rest, how = attend(x, y, known)
        settled[how] += 1
        rows.append((layer, np.where(rest != 0, 0, y).astype(np.uint8), x))
    for x, y in query:                              # the choice a test would make, without the output
        blind, _, _ = attend(x, None, known)
        seen, _, _ = attend(x, y, known)
        agree += int((blind == seen).all())
    return rows, [name_of(e["meta_data"][k]) for k in KINDS], settled, agree, study, query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--processes", type=int, default=96)
    parser.add_argument("--episodes", action="store_true", help="also write <name>_train_pairs.npz: the 22 pairs of every episode together, in the file's order")
    parser.add_argument("--mixed", action="store_true", help="also write <name>_train_mixed.npz: every pair a task of its own, shuffled")
    parser.add_argument("--whole", action="store_true", help="also write <name>w_train_steps.npz and <name>w_train_tasks.npz: whole grids, nothing cut out")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for split in ("train", "val", "test"):
        with gzip.open(args.root / f"{split}_systematicity.jsonl.gz", "rt") as f:
            lines = f.readlines()
        with Pool(args.processes) as pool:
            done = pool.map(episode, lines, chunksize=64)
        for _, kinds, _, _, _, _ in done:
            names += [k for k in kinds if k not in names]
        settled = np.sum([d[2] for d in done], axis=0)
        agree = sum(d[3] for d in done)
        print(f"{split}: {len(done)} episodes; pairs settled as one object {settled[0]}, by the change {settled[1]}, by what is known to stay {settled[2]}, "
              f"unsettled {settled[3]}; queries where the choice made without the output is the same {agree} of {10 * len(done)}", flush=True)
        heads = np.array([[names.index(k) for k in d[1]] for d in done], dtype=np.int32)
        np.savez(args.out / f"{args.name}_{split}_episodes.npz",
                 study_x=np.stack([np.stack([x for x, _ in d[4]]) for d in done]), study_y=np.stack([np.stack([y for _, y in d[4]]) for d in done]),
                 query_x=np.stack([np.stack([x for x, _ in d[5]]) for d in done]), query_y=np.stack([np.stack([y for _, y in d[5]]) for d in done]),
                 transformations=heads, names=np.array(names))
        if split != "train":
            continue
        ten = np.array([10, 10, 10, 10], dtype=np.uint8)
        for kind, slots, per in (("steps", [(0, 1), (2, 3), (4, 5)], 3), ("tasks", [(6, 7), (8, 9), (10, 11), tuple(range(12, 22))], 4)):
            inputs, outputs, contexts, task, head = [], [], [], [], []
            for number, d in enumerate(done):
                for group, members in enumerate(slots):
                    for m in members:
                        layer, target, whole = d[0][m]
                        inputs.append(layer); outputs.append(target); contexts.append(whole); task.append(number * per + group)
                    if kind == "steps":
                        head.append(names.index(d[1][group]))
            extra = {"head": np.array(head, dtype=np.int32), "primitives": np.array(names)} if kind == "steps" else {}
            np.savez(args.out / f"{args.name}_train_{kind}.npz", inputs=np.stack(inputs), outputs=np.stack(outputs), contexts=np.stack(contexts),
                     shapes=np.tile(ten, (len(inputs), 1)), context_shapes=np.tile(ten[:2], (len(inputs), 1)), task=np.array(task, dtype=np.int32), **extra)
            print(f"  {kind}: {len(inputs)} pairs in {task[-1] + 1} tasks", flush=True)
            if args.whole:                          # the same tasks with nothing cut out: the whole input and the whole output
                whole_in = np.stack([(d[4] + d[5])[m][0] for d in done for members in slots for m in members])
                whole_out = np.stack([(d[4] + d[5])[m][1] for d in done for members in slots for m in members])
                np.savez(args.out / f"{args.name}w_train_{kind}.npz", inputs=whole_in, outputs=whole_out, contexts=whole_in,
                         shapes=np.tile(ten, (len(inputs), 1)), context_shapes=np.tile(ten[:2], (len(inputs), 1)), task=np.array(task, dtype=np.int32), **extra)
        if args.episodes:                           # every episode's 22 pairs together, for choosing codes by the episode
            np.savez(args.out / f"{args.name}_train_pairs.npz", layers=np.stack([np.stack([r[0] for r in d[0]]) for d in done]),
                     targets=np.stack([np.stack([r[1] for r in d[0]]) for d in done]), contexts=np.stack([np.stack([r[2] for r in d[0]]) for d in done]))
            print(f"  pairs by episode: {len(done)} episodes of {len(done[0][0])} pairs", flush=True)
        if args.mixed:                              # every pair a task of its own, in no order: nothing says how many transformations a pair shows
            rows = [r for d in done for r in d[0]]
            order = np.random.default_rng(0).permutation(len(rows))
            np.savez(args.out / f"{args.name}_train_mixed.npz", inputs=np.stack([rows[i][0] for i in order]), outputs=np.stack([rows[i][1] for i in order]),
                     contexts=np.stack([rows[i][2] for i in order]), shapes=np.tile(ten, (len(rows), 1)), context_shapes=np.tile(ten[:2], (len(rows), 1)),
                     task=np.arange(len(rows), dtype=np.int32))
            print(f"  mixed: {len(rows)} pairs, each a task", flush=True)
    print("transformations:", names)


if __name__ == "__main__":
    main()
