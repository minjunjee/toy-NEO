#!/usr/bin/env python3
"""A world of rules of several steps, for the question whether short rules learned first bring long ones within reach.

A 10x10 grid holds one pattern of coloured cells on background 0. 58 operations act on the whole pattern: moves by one cell, slides to a
wall, turns in its own box, painting it in one colour, an outline, filling the gaps of its box, a copy or a mirror image next to it,
dropping an outer row or column. A rule is a program of 1 to 4 operations; a pair (x, y) shows only its start and its end.

Moves and paint alone would make long programs short ones in disguise, so the true depth of every rule is measured: the length of the
shortest program that gives the same output on `PROBES` inputs (`depth_of`). Rules are kept only when it equals their length.

`rules(seed, share)` gives the stream of one seed: 64 rules of depth 2, then 64 of depth 3 and 64 of depth 4. A `share` of the deeper ones
holds rules met before: one of depth 3 is a rule of depth 2 and one more operation, one of depth 4 two rules of depth 2 or a rule of depth
3 and one more operation. The others hold no two operations in a row that a rule of depth 2 has. Test rules of depth 3 and 4, half of each
sort, are never met.

    python scripts/steps/world.py --out data/steps
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

S, CELLS, COLOURS = 10, 100, 10
MOVES = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
SIDES = ("up", "down", "left", "right")
TURNS = ("flip_lr", "flip_ud", "rot90", "rot180", "rot270", "transpose", "antitranspose")
OPS = ([f"move_{dr}_{dc}" for dr, dc in MOVES] + [f"slide_{s}" for s in SIDES] + list(TURNS) + [f"paint_{c}" for c in range(1, 10)] + [f"outline_{c}" for c in range(1, 10)]
       + [f"fill_{c}" for c in range(1, 10)] + [f"copy_{s}" for s in SIDES] + [f"mirror_{s}" for s in SIDES] + [f"drop_{s}" for s in SIDES])
PROBES = 24


# ---------------------------------------------------------------- operations on grids (N,10,10), all at once

def box(g):
    """First and last row and column of the pattern: r0, r1, c0, c1 (N,)."""
    rows, columns = (g != 0).any(2).int(), (g != 0).any(1).int()
    return rows.argmax(1), S - 1 - rows.flip(1).argmax(1), columns.argmax(1), S - 1 - columns.flip(1).argmax(1)


def fetched(g, r, c, inside):
    """The grid whose cell takes the value of cell (r, c) of g where `inside`, 0 elsewhere."""
    at = (r.clamp(0, S - 1) * S + c.clamp(0, S - 1)).expand(len(g), S, S).flatten(1)
    return g.flatten(1).gather(1, at).view(-1, S, S) * inside


def shifted(g, dr, dc):
    n = torch.arange(S, device=g.device)
    r, c = n[None, :, None] - dr[:, None, None], n[None, None, :] - dc[:, None, None]
    return fetched(g, r, c, (r >= 0) & (r < S) & (c >= 0) & (c < S))


def turned(g, kind: str, r0, r1, c0, c1):
    """The pattern turned in its box, the box keeping its top left corner; cells of a wide box may leave the grid."""
    n = torch.arange(S, device=g.device)
    h, w = (r1 - r0 + 1)[:, None, None], (c1 - c0 + 1)[:, None, None]
    a, b = n[None, :, None] - r0[:, None, None], n[None, None, :] - c0[:, None, None]
    i, j = {"flip_lr": (a, w - 1 - b), "flip_ud": (h - 1 - a, b), "rot180": (h - 1 - a, w - 1 - b), "transpose": (b, a), "rot90": (h - 1 - b, a), "rot270": (b, w - 1 - a), "antitranspose": (h - 1 - b, w - 1 - a)}[kind]
    tall, wide = (h, w) if kind in ("flip_lr", "flip_ud", "rot180") else (w, h)
    return fetched(g, i + r0[:, None, None], j + c0[:, None, None], (a >= 0) & (a < tall) & (b >= 0) & (b < wide))


def operate(op: int, g):
    """One operation on every grid: (grids, whether it could act: nothing left the grid and something changed)."""
    kind, *rest = OPS[op].split("_")
    r0, r1, c0, c1 = box(g)
    h, w, zero = r1 - r0 + 1, c1 - c0 + 1, torch.zeros_like(r0)
    fits = torch.ones_like(r0, dtype=torch.bool)
    if kind in ("move", "slide", "copy", "mirror"):
        if kind == "move":
            dr, dc = zero + int(rest[0]), zero + int(rest[1])
        else:
            dr, dc = {"slide": {"up": (-r0, zero), "down": (S - 1 - r1, zero), "left": (zero, -c0), "right": (zero, S - 1 - c1)}}.get(kind, {"up": (-h, zero), "down": (h, zero), "left": (zero, -w), "right": (zero, w)})[rest[0]]
        fits = (r0 + dr >= 0) & (r1 + dr < S) & (c0 + dc >= 0) & (c1 + dc < S)
        part = turned(g, "flip_ud" if rest[0] in ("up", "down") else "flip_lr", r0, r1, c0, c1) if kind == "mirror" else g
        out = shifted(part, dr, dc) + (g if kind in ("copy", "mirror") else 0)
    elif OPS[op] in TURNS:
        out = turned(g, OPS[op], r0, r1, c0, c1)
        fits = torch.ones_like(fits) if OPS[op] in ("flip_lr", "flip_ud", "rot180") else (r0 + w <= S) & (c0 + h <= S)
    elif kind == "paint":
        out = torch.where(g != 0, int(rest[0]), g)
    elif kind == "outline":
        near = F.max_pool2d((g != 0).float()[:, None], 3, 1, 1)[:, 0] > 0
        out = torch.where(near & (g == 0), int(rest[0]), g)
        fits = (r0 > 0) & (r1 < S - 1) & (c0 > 0) & (c1 < S - 1)
    else:
        n = torch.arange(S, device=g.device)
        rows, columns = n[None, :, None], n[None, None, :]
        at = lambda v: v[:, None, None]  # noqa: E731
        if kind == "fill":
            out = torch.where((rows >= at(r0)) & (rows <= at(r1)) & (columns >= at(c0)) & (columns <= at(c1)) & (g == 0), int(rest[0]), g)
        else:
            gone = {"up": rows == at(r0), "down": rows == at(r1), "left": columns == at(c0), "right": columns == at(c1)}[rest[0]]
            out = g * ~gone
            fits = (h if rest[0] in ("up", "down") else w) > 1
    return out, fits & (out != g).flatten(1).any(1)


def run(program, g):
    """The operations one after another: (grids, every step could act)."""
    ok = torch.ones(len(g), dtype=torch.bool, device=g.device)
    for op in program:
        g, fine = operate(op, g)
        ok &= fine
    return g, ok


# ---------------------------------------------------------------- patterns to start from

def _shapes() -> np.ndarray:
    """Every set of 2 to 6 cells of a 3x3 box that hangs together, corners counted, pushed to the top left: (n,3,3) bool."""
    found = set()
    for code in range(1, 512):
        cells = [(i // 3, i % 3) for i in range(9) if code >> i & 1]
        if not 2 <= len(cells) <= 6:
            continue
        seen, todo = set(), [cells[0]]
        while todo:
            r, c = todo.pop()
            if (r, c) not in seen:
                seen.add((r, c)); todo += [(a, b) for a, b in cells if abs(a - r) <= 1 and abs(b - c) <= 1]
        if len(seen) == len(cells):
            top, left = min(r for r, _ in cells), min(c for _, c in cells)
            found.add(tuple(sorted((r - top, c - left) for r, c in cells)))
    out = np.zeros((len(found), 3, 3), bool)
    for k, cells in enumerate(sorted(found)):
        for r, c in cells:
            out[k, r, c] = True
    return out


SHAPES = _shapes()


def patterns(n: int, device="cpu", generator=None):
    """n grids with a small pattern of one or two colours anywhere."""
    draw = lambda high, size: torch.randint(high, size, device=device, generator=generator)  # noqa: E731
    shapes = torch.from_numpy(SHAPES).to(device)
    shape = shapes[draw(len(shapes), (n,))]
    colours = 1 + draw(9, (n, 2))
    second = (draw(2, (n, 1, 1)).bool() & draw(2, (n, 3, 3)).bool()).long()
    painted = colours.gather(1, second.flatten(1)).view(n, 3, 3) * shape
    h, w = shape.any(2).sum(1), shape.any(1).sum(1)
    top, left = ((torch.rand(n, device=device, generator=generator) * (S - v + 1)).long() for v in (h, w))
    g = torch.zeros(n, S, S, dtype=torch.long, device=device)
    g[:, :3, :3] = painted
    return shifted(g, top, left)


def grown(n: int, most: int, device="cpu", generator=None):
    """Patterns after 0 to `most` random operations: the states that programs pass through."""
    g = patterns(n, device, generator)
    left = torch.randint(most + 1, (n,), device=device, generator=generator)
    for step in range(most):
        op = torch.randint(len(OPS), (n,), device=device, generator=generator)
        for k in range(len(OPS)):
            row = torch.nonzero((op == k) & (left > step)).flatten()
            if len(row):
                out, ok = operate(k, g[row])
                g[row] = torch.where(ok[:, None, None], out, g[row])
    return g


def pairs(program, n: int, device="cpu", generator=None, tries: int = 400, grow: int = 0):
    """n pairs (n,100), (n,100) of a program from small patterns, or None when too few patterns allow it."""
    xs, ys, got = [], [], 0
    for _ in range(tries):
        g = grown(4096, grow, device, generator) if grow else patterns(4096, device, generator)
        y, ok = run(program, g)
        ok &= (y != g).flatten(1).any(1)
        xs.append(g[ok]); ys.append(y[ok]); got += int(ok.sum())
        if got >= n:
            return torch.cat(xs)[:n].flatten(1), torch.cat(ys)[:n].flatten(1)
    return None


# ---------------------------------------------------------------- how deep a rule truly is

@torch.no_grad()
def depth_of(x, y, upto: int) -> int:
    """Length of the shortest program of at most `upto` operations that turns every x (m,100) into its y, or upto + 1."""
    m = len(x)
    goal = y.view(m, S, S)

    def hits(states, alive) -> bool:
        """Whether any of the k programs behind `states` (k,m,10,10) is right on all inputs."""
        return bool(((states == goal).flatten(2).all(2) & alive).all(1).any())

    def further(states, alive):
        k, outs, oks = len(states), [], []
        for op in range(len(OPS)):
            out, ok = operate(op, states.flatten(0, 1))
            outs.append(out.view(k, m, S, S)); oks.append(ok.view(k, m) & alive)
        out, ok = torch.stack(outs, 1).flatten(0, 1), torch.stack(oks, 1).flatten(0, 1)
        keep = ok.all(1)                                                    # a program that cannot act on one of the inputs is another rule
        return out[keep], ok[keep]
    level = (x.view(1, m, S, S), torch.ones(1, m, dtype=torch.bool, device=x.device))
    for length in range(1, upto + 1):
        if length < 3:
            level = further(*level)
            if hits(*level):
                return length
            continue
        # the last length: only what one operation makes of each state is needed, a few states at a time, first on four inputs alone
        found = False
        for states, alive in zip(level[0].split(512), level[1].split(512)):
            for op in range(len(OPS)):
                out, ok = operate(op, states[:, :4].flatten(0, 1))
                near = ((out.view(-1, min(4, m), S, S) == goal[:4]).flatten(2).all(2) & ok.view(-1, min(4, m))).all(1)
                if near.any():
                    out, ok = operate(op, states[near].flatten(0, 1))
                    found |= hits(out.view(-1, m, S, S), ok.view(-1, m))
        return length if found else length + 1
    return upto + 1


class Maker:
    """Draws rules of a wanted depth."""

    def __init__(self, seed: int, device) -> None:
        self.rnd, self.device = random.Random(f"steps/{seed}"), device
        self.generator = torch.Generator(device).manual_seed(1000 + seed)
        self.used = set()

    def accept(self, program, support: int, queries: int):
        """(program, x, y) when the program has as many true steps as operations and enough patterns allow it."""
        if program in self.used:
            return None
        got = pairs(program, support + queries, self.device, self.generator, tries=40)
        if got is None or depth_of(got[0][:PROBES], got[1][:PROBES], len(program) - 1) != len(program):
            return None
        self.used.add(program)
        return program, got[0], got[1]


def rules(seed: int, share: float, device, count: int = 64, tests: int = 32, support: int = 3, queries: int = 64) -> dict:
    """{"2": [...], "3": [...], "4": [...], "test holding": [...], "test not holding": [...]} of (program, x, y); the rules of depth 2 are the
    same for every share of a seed."""
    make, everything, out = Maker(seed, device), range(len(OPS)), {}

    def gather(n: int, draw) -> list:
        got = []
        while len(got) < n:
            rule = make.accept(draw(), support, queries)
            if rule:
                got.append(rule)
        return got
    out["2"] = gather(count, lambda: tuple(make.rnd.choices(everything, k=2)))
    chunks = {p for p, _, _ in out["2"]}
    rnd = make.rnd

    def plain(length: int):
        while True:
            p = tuple(rnd.choices(everything, k=length))
            if not any(p[i: i + 2] in chunks for i in range(length - 1)):
                return p

    def holding(length: int):
        a = rnd.choice(sorted(chunks))
        if length == 3:
            one = (rnd.choice(everything),)
            return a + one if rnd.random() < 0.5 else one + a
        if rnd.random() < 0.5 or not out.get("3"):
            return a + rnd.choice(sorted(chunks))
        three, one = rnd.choice([p for p, _, _ in out["3"]]), (rnd.choice(everything),)
        return three + one if rnd.random() < 0.5 else one + three
    for length in (3, 4):
        held = round(share * count)
        out[str(length)] = gather(held, lambda: holding(length)) + gather(count - held, lambda: plain(length))  # noqa: B023
    out["test holding"] = gather(tests // 2, lambda: holding(3)) + gather(tests // 2, lambda: holding(4))
    out["test not holding"] = gather(tests // 2, lambda: plain(3)) + gather(tests // 2, lambda: plain(4))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--shares", type=int, nargs="+", default=[100, 50, 25, 0])
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--tests", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for seed, share in itertools.product(args.seeds, args.shares):
        started = time.time()
        got = rules(seed, share / 100, torch.device(args.device), args.count, args.tests)
        groups = [g for g, rs in got.items() for _ in rs]
        programs = [p for rs in got.values() for p, _, _ in rs]
        x, y = (torch.stack([r[k] for rs in got.values() for r in rs]).to(torch.uint8).cpu().numpy() for k in (1, 2))
        np.savez_compressed(args.out / f"s{seed}_share{share}.npz", x=x, y=y, groups=np.array(groups), programs=np.array([p + (-1,) * (4 - len(p)) for p in programs]))
        print(json.dumps({"seed": seed, "share": share, "rules": {g: groups.count(g) for g in dict.fromkeys(groups)}, "seconds": round(time.time() - started, 1),
                          "a few": [" ".join(OPS[o] for o in p) for p in programs[:: max(1, len(programs) // 6)]]}), flush=True)


if __name__ == "__main__":
    main()
