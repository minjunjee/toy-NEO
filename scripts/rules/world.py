#!/usr/bin/env python3
"""A world of single rules for one question: how many example pairs does a new rule need, as the number of known rules grows?

A 10x10 grid holds 3 or 4 one-colour objects that never touch, not even diagonally, on background 0. A rule is a pair: which objects
(26 `WHERE` parts: a colour, the largest, the topmost, exactly k cells, ...) and what happens to each of them (71 `WHAT` parts: a
recolouring, a move, a turn, a slide to a border, an outline, ...). A pair (x, y) shows one rule once. The learner is told only that
pairs belong to the same rule; the names of the parts are used to build the data and to group the report.

By construction the pair alone shows which objects a rule touched (`observed`): the result of a changed object never touches another
object, so the objects of x that hold or touch a changed cell are exactly the chosen ones.

Split of the rules (`split`), fixed before any training:
  reserved parts   4 WHERE and 11 WHAT parts, one or more of every family, that no known rule ever uses
  new pairing      24 rules of unreserved parts that are left out of every known set: only the pairing is new
  new what         every reserved WHAT part with two unreserved WHERE parts
  new where        every reserved WHERE part with four unreserved WHAT parts
  known            the first R rules of a seeded permutation of all other rules, so the known sets of a seed are nested

`python scripts/rules/world.py --out data/rules` writes the list of valid rules, the split and the pairs of the test rules.
"""
from __future__ import annotations

import argparse
import json
import random
from functools import lru_cache
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

S = 10
CELLS = S * S
FULL = (1 << CELLS) - 1
COLUMN = [sum(1 << (r * S + c) for r in range(S)) for c in range(S)]
MAX_OBJECTS = 4

WHERE = ([f"colour_{c}" for c in range(1, 10)] + ["largest", "smallest", "topmost", "bottommost", "leftmost", "rightmost", "widest", "tallest",
                                                   "all", "on_border", "off_border"] + [f"cells_{k}" for k in range(2, 7)] + ["odd_colour"])
MOVES = [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3) if (dr, dc) != (0, 0)] + [(-3, 0), (3, 0), (0, -3), (0, 3)]
WHAT = ([f"recolour_{c}" for c in range(1, 10)] + [f"move_{dr}_{dc}" for dr, dc in MOVES]
        + ["flip_lr", "flip_ud", "rot90", "rot180", "rot270", "transpose", "antitranspose", "erase", "slide_up", "slide_down", "slide_left", "slide_right",
           "extend_up", "extend_down", "extend_left", "extend_right", "copy_up", "copy_down", "copy_left", "copy_right"]
        + [f"outline_{c}" for c in range(1, 10)] + ["fill_box", "keep_top", "keep_bottom", "keep_left", "keep_right"])
NEW_WHERE = ["colour_5", "bottommost", "cells_4", "tallest"]
NEW_WHAT = ["recolour_7", "move_2_-1", "move_-1_2", "move_0_-2", "rot270", "antitranspose", "slide_left", "extend_down", "copy_up", "outline_4", "keep_left"]


# ---------------------------------------------------------------- objects as sets of cells, held as 100-bit integers

def bits(cells) -> int:
    m = 0
    for r, c in cells:
        m |= 1 << (r * S + c)
    return m


def cells_of(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


def grown(mask: int) -> int:
    """The cells of a set and their eight neighbours."""
    h = mask | ((mask & ~COLUMN[S - 1]) << 1) | ((mask & ~COLUMN[0]) >> 1)
    return (h | (h << S) | (h >> S)) & FULL


def _connected(cells: frozenset) -> bool:
    todo, seen = [next(iter(cells))], set()
    while todo:
        r, c = todo.pop()
        if (r, c) in seen:
            continue
        seen.add((r, c))
        todo += [p for p in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)) if p in cells]
    return len(seen) == len(cells)


def _shapes() -> list[tuple[int, int, tuple]]:
    """(height, width, cells): every 4-connected set of 2 to 6 cells that fills a box of at most 3x3 side to side."""
    out = []
    for h, w in product(range(1, 4), repeat=2):
        spots = list(product(range(h), range(w)))
        for code in range(1, 1 << len(spots)):
            cells = [spots[i] for i in range(len(spots)) if code >> i & 1]
            if not 2 <= len(cells) <= 6 or {r for r, _ in cells} != set(range(h)) or {c for _, c in cells} != set(range(w)):
                continue
            if _connected(frozenset(cells)):
                out.append((h, w, tuple(cells)))
    return out


SHAPES = _shapes()


class Spot:
    """A shape at a place: its cells and the properties the WHERE parts ask about."""
    __slots__ = ("mask", "grown", "size", "top", "bottom", "left", "right", "h", "w", "border", "cells")

    def __init__(self, h: int, w: int, cells: tuple, r0: int, c0: int) -> None:
        self.cells = tuple((r0 + r, c0 + c) for r, c in cells)
        self.mask = bits(self.cells)
        self.grown = grown(self.mask)
        self.size, self.h, self.w = len(cells), h, w
        self.top, self.left, self.bottom, self.right = r0, c0, r0 + h - 1, c0 + w - 1
        self.border = r0 == 0 or c0 == 0 or self.bottom == S - 1 or self.right == S - 1


SPOTS = [Spot(h, w, cells, r, c) for h, w, cells in SHAPES for r in range(S - h + 1) for c in range(S - w + 1)]
_first, OF_SIZE = 0, {k: [] for k in range(2, 7)}                       # size -> for each shape of that size, the range of its spots
for _h, _w, _cells in SHAPES:
    _n = (S - _h + 1) * (S - _w + 1)
    OF_SIZE[len(_cells)].append((_first, _first + _n))
    _first += _n


# ---------------------------------------------------------------- the two halves of a rule

@lru_cache(maxsize=None)
def result(spot: int, what: int):
    """What a WHAT part makes of the object at a spot: (cells in the object's own colour, cells in a fixed colour, that colour), or
    None when it leaves the grid or changes nothing. The colour condition (a fixed colour must differ from the object's) is the
    caller's."""
    o, name = SPOTS[spot], WHAT[what]
    kind, *rest = name.split("_")
    r0, c0, h, w = o.top, o.left, o.h, o.w
    own, fixed, colour = None, 0, 0
    if kind == "recolour":
        return 0, o.mask, int(rest[0])
    if kind == "erase":
        return 0, 0, 0
    if kind == "outline":
        if o.border:
            return None
        return o.mask, o.grown & ~o.mask, int(rest[0])
    if kind == "fill":
        own = [(r, c) for r in range(r0, r0 + h) for c in range(c0, c0 + w)]
    elif kind == "keep":
        side = rest[0]
        own = [(r, c) for r, c in o.cells if {"top": r == o.top, "bottom": r == o.bottom, "left": c == o.left, "right": c == o.right}[side]]
    elif kind in ("flip", "rot90", "rot180", "rot270", "transpose", "antitranspose"):
        turn = {"flip_lr": lambda r, c: (r, w - 1 - c), "flip_ud": lambda r, c: (h - 1 - r, c), "rot180": lambda r, c: (h - 1 - r, w - 1 - c),
                "transpose": lambda r, c: (c, r), "antitranspose": lambda r, c: (w - 1 - c, h - 1 - r), "rot90": lambda r, c: (c, h - 1 - r),
                "rot270": lambda r, c: (w - 1 - c, r)}[name]
        own = [(r0 + a, c0 + b) for a, b in (turn(r - r0, c - c0) for r, c in o.cells)]
    else:
        if kind == "move":
            dr, dc = int(rest[0]), int(rest[1])
        else:
            side = rest[0]
            if kind == "slide":
                dr, dc = {"up": (-r0, 0), "down": (S - 1 - o.bottom, 0), "left": (0, -c0), "right": (0, S - 1 - o.right)}[side]
            else:                                                       # extend by one cell, or copy right next to itself
                step = {"extend": (1, 1), "copy": (h, w)}[kind]
                dr, dc = {"up": (-step[0], 0), "down": (step[0], 0), "left": (0, -step[1]), "right": (0, step[1])}[side]
        own = [(r + dr, c + dc) for r, c in o.cells]
        if kind in ("extend", "copy"):
            own = list(own) + list(o.cells)
    if any(not (0 <= r < S and 0 <= c < S) for r, c in own):
        return None
    made = bits(own)
    # the change must hold or touch the object, or the pair alone could not show which object changed (`observed`)
    return (made, fixed, colour) if grown(made ^ o.mask) & o.mask else None


def _only(values: list, best) -> tuple | None:
    chosen = [i for i, v in enumerate(values) if v == best]
    return (chosen[0],) if len(chosen) == 1 else None


def chosen(where: int, objects: list[tuple[int, int]]) -> tuple | None:
    """The objects [(spot, colour)] a WHERE part picks, or None when it does not apply (no object, every object unless the part is
    `all`, or no single largest, topmost, ...)."""
    name = WHERE[where]
    spots = [SPOTS[s] for s, _ in objects]
    colours = [c for _, c in objects]
    if name == "all":
        return tuple(range(len(objects)))
    if name.startswith("colour_"):
        picked = [i for i, c in enumerate(colours) if c == int(name[7:])]
    elif name.startswith("cells_"):
        picked = [i for i, o in enumerate(spots) if o.size == int(name[6:])]
    elif name == "on_border":
        picked = [i for i, o in enumerate(spots) if o.border]
    elif name == "off_border":
        picked = [i for i, o in enumerate(spots) if not o.border]
    elif name == "odd_colour":
        single = [i for i, c in enumerate(colours) if colours.count(c) == 1]
        return (single[0],) if len(single) == 1 and len(set(colours)) == 2 else None
    else:
        key, best = {"largest": ("size", max), "smallest": ("size", min), "topmost": ("top", min), "bottommost": ("bottom", max), "leftmost": ("left", min),
                     "rightmost": ("right", max), "widest": ("w", max), "tallest": ("h", max)}[name]
        values = [getattr(o, key) for o in spots]
        return _only(values, best(values))
    return tuple(picked) if 0 < len(picked) < len(objects) else None


def outcome(what: int, objects: list[tuple[int, int]], picked: tuple) -> bytes | None:
    """The output grid when a WHAT part acts on the picked objects, or None when it cannot: an object would leave the grid, stay as it
    is, or touch another object."""
    parts = []
    for i in picked:
        made = result(objects[i][0], what)
        if made is None or (made[2] and made[2] == objects[i][1]):
            return None
        parts.append(made)
    still = 0
    for i, (s, _) in enumerate(objects):
        if i not in picked:
            still |= SPOTS[s].mask
    reach = [grown(own | fixed) for own, fixed, _ in parts]
    for a, i in enumerate(picked):
        if reach[a] & still:
            return None
        for b, j in enumerate(picked):
            if a != b and reach[a] & (SPOTS[objects[j][0]].mask | parts[b][0] | parts[b][1]):
                return None
    grid = bytearray(CELLS)
    for i, (s, colour) in enumerate(objects):
        if i not in picked:
            for k in cells_of(SPOTS[s].mask):
                grid[k] = colour
    for i, (own, fixed, colour) in zip(picked, parts):
        for k in cells_of(own):
            grid[k] = objects[i][1]
        for k in cells_of(fixed):
            grid[k] = colour
    return bytes(grid)


def render(objects: list[tuple[int, int]]) -> bytes:
    grid = bytearray(CELLS)
    for s, colour in objects:
        for k in cells_of(SPOTS[s].mask):
            grid[k] = colour
    return bytes(grid)


# ---------------------------------------------------------------- drawing pairs

def draw(where: int, rnd: random.Random) -> list[tuple[int, int]] | None:
    """Objects for a WHERE part. A colour, a size or an odd colour is planted (it would rarely turn up by chance); the rest is chance."""
    name, n = WHERE[where], rnd.choice((3, 4))
    sizes = [rnd.randint(2, 6) for _ in range(n)]
    colours = [rnd.randint(1, 9) for _ in range(n)]
    if name.startswith("cells_") or name.startswith("colour_"):
        want, planted = int(name.split("_")[1]), set(rnd.sample(range(n), rnd.choice((1, 2))))
        if name.startswith("cells_"):
            sizes = [want if i in planted else rnd.choice([k for k in range(2, 7) if k != want]) for i in range(n)]
        else:
            colours = [want if i in planted else rnd.choice([c for c in range(1, 10) if c != want]) for i in range(n)]
    elif name == "odd_colour":
        a, b = rnd.sample(range(1, 10), 2)
        odd = rnd.randrange(n)
        colours = [b if i == odd else a for i in range(n)]
    taken, objects = 0, []
    for size, colour in zip(sizes, colours):
        for _ in range(12):
            first, last = rnd.choice(OF_SIZE[size])
            s = rnd.randrange(first, last)
            if not SPOTS[s].mask & taken:
                taken |= SPOTS[s].grown
                objects.append((s, colour))
                break
        else:
            return None
    return objects


def pair(where: int, what: int, rnd: random.Random, tries: int = 4000):
    """(x, y, objects, picked) for one rule, or None when no drawing fits it."""
    for _ in range(tries):
        objects = draw(where, rnd)
        if objects is None:
            continue
        picked = chosen(where, objects)
        if picked is None:
            continue
        y = outcome(what, objects, picked)
        if y is not None:
            return render(objects), y, objects, picked
    return None


def _many(job):
    """n pairs of one rule -> x, y (n,100) uint8, objects (n,4,2) int16 padded with -1. Shorter when the rule runs out of tries."""
    where, what, n, seed = job
    rnd = random.Random(f"{where}/{what}/{seed}")
    x, y, objs = np.zeros((n, CELLS), np.uint8), np.zeros((n, CELLS), np.uint8), np.full((n, MAX_OBJECTS, 2), -1, np.int16)
    for i in range(n):
        got = pair(where, what, rnd)
        if got is None:
            return x[:i], y[:i], objs[:i]
        x[i], y[i] = np.frombuffer(got[0], np.uint8), np.frombuffer(got[1], np.uint8)
        objs[i, : len(got[2])] = got[2]
    return x, y, objs


def pairs(rules: list[tuple[int, int]], n: int, seed: str, workers: int = 64, objects: bool = False):
    """n pairs of every rule: x, y (R,n,100) uint8, and with `objects` the objects behind them (R,n,4,2)."""
    piece = min(n, 512)
    jobs = [(a, b, min(piece, n - s), f"{seed}/{s}") for a, b in rules for s in range(0, n, piece)]
    if workers > 1:
        with Pool(min(workers, len(jobs))) as pool:
            got = pool.map(_many, jobs, chunksize=max(1, len(jobs) // (8 * workers)))
    else:
        got = [_many(j) for j in jobs]
    for job, g in zip(jobs, got):
        if len(g[0]) != job[2]:
            raise RuntimeError(f"rule {WHERE[job[0]]} + {WHAT[job[1]]} ran out of tries")
    x = np.concatenate([g[0] for g in got]).reshape(len(rules), n, CELLS)
    y = np.concatenate([g[1] for g in got]).reshape(len(rules), n, CELLS)
    return (x, y, np.concatenate([g[2] for g in got]).reshape(len(rules), n, MAX_OBJECTS, 2)) if objects else (x, y)


# ---------------------------------------------------------------- what the pair alone shows

def observed(x, y):
    """(..., 100) grids (torch, integer) -> bool (..., 100): the cells of the objects of x that hold or touch a changed cell. Uses
    nothing but the pair."""
    import torch
    import torch.nn.functional as F
    shape = x.shape
    a, b = x.reshape(-1, 1, S, S), y.reshape(-1, 1, S, S)
    there = (a != 0).float()
    seen = F.max_pool2d((a != b).float(), 3, 1, 1) * there
    for _ in range(8):                                                  # objects fit in a 3x3 box and never touch: eight steps fill them
        seen = F.max_pool2d(seen, 3, 1, 1) * there
    return (seen > 0).reshape(shape)


# ---------------------------------------------------------------- the split and the best possible answer

def _acceptance(rule):
    """Share of drawings that fit a rule, from 600 drawings."""
    rnd, hits = random.Random(f"acceptance/{rule}"), 0
    for _ in range(600):
        objects = draw(rule[0], rnd)
        picked = None if objects is None else chosen(rule[0], objects)
        hits += picked is not None and outcome(rule[1], objects, picked) is not None
    return hits / 600


def split(workers: int = 64, floor: float = 0.01) -> dict:
    every = [(a, b) for a in range(len(WHERE)) for b in range(len(WHAT))]
    with Pool(workers) as pool:
        share = pool.map(_acceptance, every, chunksize=8)
    valid = [r for r, s in zip(every, share) if s >= floor]
    new_where, new_what = {WHERE.index(n) for n in NEW_WHERE}, {WHAT.index(n) for n in NEW_WHAT}
    plain = [r for r in valid if r[0] not in new_where and r[1] not in new_what]
    rnd = random.Random("split")
    pairing, used_where, used_what = [], {}, set()
    for r in rnd.sample(plain, len(plain)):                             # every WHAT part at most once, every WHERE part at most twice
        if len(pairing) < 24 and r[1] not in used_what and used_where.get(r[0], 0) < 2:
            pairing.append(r); used_what.add(r[1]); used_where[r[0]] = used_where.get(r[0], 0) + 1
    what = [r for b in sorted(new_what) for r in rnd.sample([r for r in valid if r[1] == b and r[0] not in new_where], 2)]
    where = [r for a in sorted(new_where) for r in rnd.sample([r for r in valid if r[0] == a and r[1] not in new_what], 4)]
    pool_ = [r for r in plain if r not in set(pairing)]
    return {"valid": len(valid), "dropped": [f"{WHERE[a]} + {WHAT[b]}" for (a, b), s in zip(every, share) if s < floor],
            "tests": {"new pairing": pairing, "new what": what, "new where": where}, "pool": pool_}


def known(info: dict, count: int, seed: int) -> list[tuple[int, int]]:
    order = random.Random(f"known/{seed}").sample(range(len(info["pool"])), len(info["pool"]))
    if count > len(order):
        raise ValueError(f"only {len(order)} rules can be known")
    return [tuple(info["pool"][i]) for i in order[:count]]


def parts_known(info: dict, count: int, seed: int) -> dict:
    """How much of the test rules the known set covers: the share of them whose WHERE part, WHAT part or both some known rule has."""
    have = known(info, count, seed)
    a, b = {r[0] for r in have}, {r[1] for r in have}
    return {kind: {"where": round(float(np.mean([r[0] in a for r in rules])), 3), "what": round(float(np.mean([r[1] in b for r in rules])), 3),
                   "both": round(float(np.mean([r[0] in a and r[1] in b for r in rules])), 3)} for kind, rules in info["tests"].items()}


def _best_answers(job):
    """The answerer that knows all 26 x 71 parts: keeps every rule the support pairs allow and answers each query with the output most
    of them give. -> {n: share of queries right}, over the given supports."""
    (where, what), objs, y, supports, queries = job
    objects = [[(int(s), int(c)) for s, c in row if s >= 0] for row in objs]
    picks = [[chosen(a, o) for a in range(len(WHERE))] for o in objects]
    def fits(i):
        truth = picks[i][where]
        return ({a for a in range(len(WHERE)) if picks[i][a] == truth}, {b for b in range(len(WHAT)) if outcome(b, objects[i], truth) == y[i].tobytes()})
    cache, out = {}, {}
    for n, sets in supports.items():
        right = []
        for rows in sets:
            left_a, left_b = set(range(len(WHERE))), set(range(len(WHAT)))
            for i in rows:
                if i not in cache:
                    cache[i] = fits(i)
                left_a &= cache[i][0]; left_b &= cache[i][1]
            for q in queries:
                votes = {}
                for a in left_a:
                    if picks[q][a] is None:
                        continue
                    for b in left_b:
                        o = outcome(b, objects[q], picks[q][a])
                        if o is not None:
                            votes[o] = votes.get(o, 0) + 1
                top = max(votes.values(), default=0)
                best = [o for o, v in votes.items() if v == top]
                right.append((y[q].tobytes() in best) / len(best) if best else 0.0)
        out[n] = float(np.mean(right))
    return out


def best_possible(rules, objs, y, supports, queries, workers: int = 64) -> list[dict]:
    jobs = [(tuple(r), objs[i], y[i], {n: s[i] for n, s in supports.items()}, queries) for i, r in enumerate(rules)]
    with Pool(min(workers, len(jobs))) as pool:
        return pool.map(_best_answers, jobs, chunksize=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--support", type=int, default=100, help="pairs of a test rule that supports are drawn from")
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--draws", type=int, default=3, help="supports drawn for every size below --support")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    info = split()
    rules = [r for kind in info["tests"] for r in info["tests"][kind]]
    kinds = [kind for kind in info["tests"] for _ in info["tests"][kind]]
    x, y, objs = pairs(rules, args.support + args.queries, "test", objects=True)
    rng = np.random.default_rng(0)
    sizes = [1, 2, 3, 5, 10, 30, args.support]
    supports = {n: np.stack([[rng.permutation(args.support)[:n] for _ in range(args.draws if n < args.support else 1)] for _ in rules]) for n in sizes}
    queries = list(range(args.support, args.support + args.queries))
    best = best_possible(rules, objs, y, supports, queries)
    info["best possible"] = {kind: {str(n): round(100 * float(np.mean([b[n] for b, k in zip(best, kinds) if k == kind])), 2) for n in sizes} for kind in info["tests"]}
    info["sizes"], info["support"] = sizes, args.support
    (args.out / "rules.json").write_text(json.dumps(info))
    np.savez_compressed(args.out / "test.npz", x=x, y=y, objects=objs, rules=np.array(rules), kinds=np.array(kinds), **{f"support_{n}": s for n, s in supports.items()})
    print(json.dumps({"valid rules": info["valid"], "rules that can be known": len(info["pool"]), "test rules": {k: len(v) for k, v in info["tests"].items()},
                      "best possible": info["best possible"], "test rules covered by the known set, seed 0": {r: parts_known(info, r, 0) for r in (8, 32, 128, 512)}}, indent=1))


if __name__ == "__main__":
    main()
