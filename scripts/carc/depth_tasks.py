#!/usr/bin/env python3
"""Tasks that need a program of exactly L steps, for a thinking programmer over the frozen 20-transformation model.

A task is one object per grid on an empty 10x10 canvas and a sequence of L transformations of the harder Compositional-ARC variant,
applied with the authors' own functions (vmlc/visual_grammar/primitive_transforms.py, the widened settings of its data config).
Three study pairs show only the input and the output after all L steps; two queries are asked. A task is kept when:
  1. nothing leaves the grid: every step of every input is valid (the authors' functions return None when a step would leave it,
     and mirror and rotation return None on an object they leave unchanged);
  2. it cannot be done in fewer steps: a breadth-first search over the distinct transformations from the first study input finds
     no sequence shorter than L reaching its output (rotation types 0 and 8 are the same function there and count once);
  3. objects are not ambiguous: 4 to 6 cells, not symmetric about either axis.

    python scripts/carc/depth_tasks.py --lengths 2 4 6 8 --per-length 200 --out data/carc/depth_tasks.npz
"""
from __future__ import annotations

import argparse
import sys
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "/data/minjun_dev/ext/C-ARC-hard")
from vmlc.visual_grammar import Group  # noqa: E402
from vmlc.visual_grammar.primitive_transforms import grow, mirror, rotation, set_color, translation  # noqa: E402

TRANSFORMS = ([("translation", translation, {"direction": d, "step_size": s}) for d in ("x", "y") for s in (-2, -1, 1, 2)]
              + [("mirror", mirror, {"direction": d}) for d in ("x", "y")]
              + [("rotation", rotation, {"rotation_type": r}) for r in (0, 8)]
              + [("set_color", set_color, {"new_color": c}) for c in (1, 2, 3, 4)]
              + [("grow", grow, {"direction": d}) for d in ("-x", "+x", "-y", "+y")])
NAMES = [f"{n}:" + ",".join(f"{k}={v}" for k, v in kw.items()) for n, _, kw in TRANSFORMS]
DISTINCT = [i for i, (n, _, kw) in enumerate(TRANSFORMS) if not (n == "rotation" and kw["rotation_type"] == 8)]
SIZE = 10


def step(state, i):
    coords, colour = state
    out = TRANSFORMS[i][1](Group(coordinates=[tuple(c) for c in sorted(coords)], color=colour), **TRANSFORMS[i][2])
    if out is None or not out.coordinates:
        return None
    return frozenset(map(tuple, out.coordinates)), out.color


def grid(state) -> np.ndarray:
    g = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for r, c in state[0]:
        g[r, c] = state[1]
    return g


def random_object(rng) -> tuple | None:
    n = int(rng.integers(4, 7))
    cells = {(0, 0)}
    while len(cells) < n:
        r, c = list(cells)[int(rng.integers(len(cells)))]
        dr, dc = [(0, 1), (1, 0), (0, -1), (-1, 0)][int(rng.integers(4))]
        if 0 <= r + dr < 4 and 0 <= c + dc < 4:
            cells.add((r + dr, c + dc))
    h, w = max(r for r, _ in cells) + 1, max(c for _, c in cells) + 1
    top, left = int(rng.integers(0, SIZE - h + 1)), int(rng.integers(0, SIZE - w + 1))
    colour = int(rng.integers(1, 10))
    state = (frozenset((r + top, c + left) for r, c in cells), colour)
    g = Group(coordinates=sorted(state[0]), color=colour)
    if mirror(g, "x") is None or mirror(g, "y") is None or rotation(g, 0) is None:
        return None
    return state


def min_depth(start, goal, limit: int) -> int:
    """Fewest distinct transformations from start to goal, or limit + 1 when none within limit."""
    if start == goal:
        return 0
    seen, frontier = {start}, [start]
    for depth in range(1, limit + 1):
        nxt = []
        for s in frontier:
            for i in DISTINCT:
                t = step(s, i)
                if t is None or t in seen:
                    continue
                if t == goal:
                    return depth
                seen.add(t); nxt.append(t)
        frontier = nxt
    return limit + 1


def episode(args) -> dict | None:
    length, seed = args
    rng = np.random.default_rng(seed)
    for _ in range(200):
        program = [int(i) for i in rng.integers(0, len(TRANSFORMS), size=length)]
        objects = []
        while len(objects) < 5:
            o = random_object(rng)
            if o is not None:
                objects.append(o)
        ends = []
        for o in objects:
            s = o
            for i in program:
                s = step(s, i)
                if s is None:
                    break
            if s is None:
                break
            ends.append(s)
        if len(ends) < 5:
            continue
        if min_depth(objects[0], ends[0], length - 1) < length:
            continue
        return {"program": program, "x": np.stack([grid(o) for o in objects]), "y": np.stack([grid(s) for s in ends])}
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2, 4, 6, 8])
    parser.add_argument("--per-length", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tries", type=int, nargs="+", help="tasks tried per kept task, one value per length (default 3)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = {"study_x": [], "study_y": [], "query_x": [], "query_y": [], "program": [], "length": []}
    longest = max(args.lengths)
    tries = args.tries or [3] * len(args.lengths)
    for length, factor in zip(args.lengths, tries):
        jobs = [(length, args.seed * 1_000_003 + length * 100_003 + j) for j in range(args.per_length * factor)]
        with Pool(64) as pool:
            got = [e for e in pool.map(episode, jobs, chunksize=4) if e is not None][: args.per_length]
        for e in got:
            out["study_x"].append(e["x"][:3]); out["study_y"].append(e["y"][:3]); out["query_x"].append(e["x"][3:]); out["query_y"].append(e["y"][3:])
            out["program"].append(e["program"] + [-1] * (longest - length)); out["length"].append(length)
        print(f"length {length}: {len(got)} tasks of {len(jobs)} tries", flush=True)
    np.savez(args.out, **{k: np.array(v) for k, v in out.items()}, names=np.array(NAMES))
    print("written", args.out)


if __name__ == "__main__":
    main()
