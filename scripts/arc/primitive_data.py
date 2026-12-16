#!/usr/bin/env python3
"""Episodes of single grid transformations and their compositions, on inputs taken from all re-ARC tasks.

A code that only names one task can be learned when every task has a code of its own. Here a transformation is a task
whose examples come from every kind of grid: the input grids of all re-ARC training tasks. A code that is to reproduce a
transformation's pairs must then do the same thing on any grid. The transformations are simple and known; the point is
the pressure on the code, not the transformations.

Single transformations (each one task):
  the seven symmetries of the square other than the identity; a shift by one cell in each of the four directions (cells that
  leave the grid are lost, new cells take the most frequent colour); enlarging two and three times; cropping to the box of
  the cells that differ from the most frequent colour; gravity (every such cell falls to the bottom of its column); tiling
  two by two; a mirror copy to the right and one below; keeping only the most frequent other colour; removing it; recolouring
  every other colour to the least frequent one present; drawing a one-cell border in that colour.
Compositions: `--pairs-of` random ordered pairs of two different single transformations, each one task of its own.
A pair is kept only when input and output fit the canvas and differ.

The output is a train file in the layout of rearc_train_<size>.npz (inputs, outputs, shapes, task, names).

    python scripts/arc/primitive_data.py --source data/arc/rearc_train_16.npz --out data/arc/primitives_16.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

PAD = 10


def background(g: np.ndarray) -> int:
    return int(np.bincount(g.flatten(), minlength=10).argmax())


def others(g: np.ndarray) -> np.ndarray:
    counts = np.bincount(g.flatten(), minlength=10)
    counts[background(g)] = 0
    return counts


def shift(g, dy, dx):
    out = np.full_like(g, background(g))
    h, w = g.shape
    ys, xs = slice(max(dy, 0), h + min(dy, 0)), slice(max(dx, 0), w + min(dx, 0))
    yt, xt = slice(max(-dy, 0), h + min(-dy, 0)), slice(max(-dx, 0), w + min(-dx, 0))
    out[ys, xs] = g[yt, xt]
    return out


def crop(g):
    mask = g != background(g)
    if not mask.any():
        return None
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return g[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]


def gravity(g):
    bg = background(g)
    out = np.full_like(g, bg)
    for c in range(g.shape[1]):
        col = g[:, c][g[:, c] != bg]
        if len(col):
            out[-len(col):, c] = col
    return out


def keep_main(g):
    counts = others(g)
    if counts.max() == 0:
        return None
    main = int(counts.argmax())
    return np.where(g == main, g, background(g))


def remove_main(g):
    counts = others(g)
    if counts.max() == 0:
        return None
    return np.where(g == int(counts.argmax()), background(g), g)


def least(g):
    counts = others(g)
    present = np.flatnonzero(counts)
    return None if len(present) < 2 else int(present[np.argmin(counts[present])])


def recolor_all(g):
    c = least(g)
    return None if c is None else np.where(g != background(g), c, g)


def border(g):
    c = least(g)
    if c is None or min(g.shape) < 3:
        return None
    out = g.copy()
    out[0, :] = out[-1, :] = out[:, 0] = out[:, -1] = c
    return out


SINGLE = {
    "rot90": lambda g: np.rot90(g, 1), "rot180": lambda g: np.rot90(g, 2), "rot270": lambda g: np.rot90(g, 3),
    "flip_lr": lambda g: g[:, ::-1], "flip_ud": lambda g: g[::-1], "transpose": lambda g: g.T, "antitranspose": lambda g: np.rot90(g, 2).T,
    "shift_up": lambda g: shift(g, -1, 0), "shift_down": lambda g: shift(g, 1, 0), "shift_left": lambda g: shift(g, 0, -1), "shift_right": lambda g: shift(g, 0, 1),
    "enlarge2": lambda g: np.kron(g, np.ones((2, 2), dtype=g.dtype)), "enlarge3": lambda g: np.kron(g, np.ones((3, 3), dtype=g.dtype)),
    "crop": crop, "gravity": gravity, "tile2": lambda g: np.tile(g, (2, 2)),
    "mirror_right": lambda g: np.concatenate([g, g[:, ::-1]], axis=1), "mirror_down": lambda g: np.concatenate([g, g[::-1]], axis=0),
    "keep_main": keep_main, "remove_main": remove_main, "recolor_all": recolor_all, "border": border,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=600)
    parser.add_argument("--pairs-of", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    with np.load(args.source) as f:
        grids, shapes = f["inputs"], f["shapes"]
    size = grids.shape[-1]
    names = list(SINGLE)
    programs = [[n] for n in names]
    seen = set()
    while len(programs) < len(names) + args.pairs_of:
        a, b = rng.choice(len(names), 2, replace=False)
        if (a, b) not in seen:
            seen.add((a, b))
            programs.append([names[a], names[b]])
    xs, ys, sh, task, kept = [], [], [], [], []
    for program in programs:
        found, tries = 0, 0
        while found < args.per_task and tries < 20 * args.per_task:
            tries += 1
            i = int(rng.integers(len(grids)))
            g = grids[i, : shapes[i, 0], : shapes[i, 1]]
            out = g
            for step in program:
                out = None if out is None else SINGLE[step](out)
            if out is None or out.shape[0] > size or out.shape[1] > size or out.size == 0 or (out.shape == g.shape and (out == g).all()):
                continue
            x, y = np.full((size, size), PAD, np.uint8), np.full((size, size), PAD, np.uint8)
            x[: g.shape[0], : g.shape[1]], y[: out.shape[0], : out.shape[1]] = g, out
            xs.append(x); ys.append(y); sh.append((g.shape[0], g.shape[1], out.shape[0], out.shape[1])); task.append(len(kept))
            found += 1
        if found >= 4:
            kept.append("+".join(program))
        else:                                    # too few examples fit: drop what was added
            for _ in range(found):
                xs.pop(); ys.pop(); sh.pop(); task.pop()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, inputs=np.stack(xs), outputs=np.stack(ys), shapes=np.asarray(sh, np.uint8), task=np.asarray(task, np.int32), names=np.asarray(kept))
    single = sum("+" not in k for k in kept)
    print(f"{args.out}: {len(kept)} transformations ({single} single, {len(kept) - single} compositions), {len(xs)} pairs")


if __name__ == "__main__":
    main()
