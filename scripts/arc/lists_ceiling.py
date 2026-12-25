#!/usr/bin/env python3
"""How many ARC-AGI-1 tasks could lists of hand-written operations solve if every operation were carried out perfectly? The ceiling for a network that practises these operations.

    check    tries that the search passes over no operation that leads to the goal
    search   writes down every list of operations that gives all demonstrations of a task. Reads the demonstrations and nothing else of a task
    count    opens the answers of the tests, once, and counts

The operations come from the source tree of the run (--operations: the folder with ops.py, bank.py, kinds.py, bank_practice.py and bank_index.npz, which is made first when it is missing):

    practised   the 27 kinds the run practises, KINDS and SIMPLE of bank_practice.py, each in all ten colours: lists of one, two and three
    all         every operation of bank.py, and the practised acts with numbers that bank.py does not have (OTHER_NUMBERS): lists of one and two

A list has to be defined on every demonstration, each of its operations has to change at least one of them, and it does not come back to the inputs on the way. No other list is left out: grids
that come out the same are followed once, with all ways to them; neighbouring colours that no demonstration has are followed once and put back in every combination; and `may_give` passes over operations
that cannot lead to the goal. No grid within 30 x 30 is too large; bank.result, which the practice of the run uses, drops those above 400 cells. Background: the commonest colour of each grid, as in the practice, or
black for the whole list (--background black). --leave-out also searches with every demonstration left out in turn, on a hundred tasks drawn at random.

    python scripts/arc/lists_ceiling.py search --operations <src> --data <ARC-AGI/data> --work <folder> --split evaluation --which practised --processes 2
    python scripts/arc/lists_ceiling.py count --operations <src> --data <ARC-AGI/data> --work <folder> --out docs/reports/neo-on-arc/evaluation-tasks-by-practised-operations.json
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import multiprocessing
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

DOCS = Path(__file__).resolve().parents[2] / "docs/reports"
STEPS = {"practised": 3, "all": 2}
OTHER_NUMBERS = [("enlarge", k) for k in (3, 4, 5)] + [("repeat", a, b) for a in range(1, 6) for b in range(1, 6) if max(a, b) > 2] + [("move", "m8|*|any", d, k) for d in "udlr" for k in range(2, 6)]
CHUNK = 4000                                                                   # grids that are held against the goal at once


# --- the operations -------------------------------------------------------------------------------------------------------------------------------------------

def load(folder: Path, data: Path, which: str) -> None:
    """The operations of a set and how each is known: practised, held colour (practised, but not in this colour as the network sees it), other number, or not practised."""
    global ops, OPS, KNOWN, KIND
    sys.path.insert(0, str(folder))
    import bank
    import bank_practice
    import kinds
    import ops
    bank.ARC = data / "training"
    practice = bank_practice.Practice()
    drawn, held = set(bank_practice.DRAWN), {i for v in practice.held.values() for i in v}
    KIND, OPS, KNOWN = kinds.general, [], []
    for i, o in enumerate(practice.bank.ops):
        if KIND(o) in drawn and not (o[0] == "paint" and o[1] == f"cells|*|={o[4]}" and o[2] == "self"):       # a colour painted in itself is no operation
            OPS.append(o), KNOWN.append("held colour" if i in held else "practised")
        elif which == "all":
            OPS.append(o), KNOWN.append("not practised")
    if which == "all":
        KNOWN = ["other number" if o in OTHER_NUMBERS else k for o, k in zip(OPS, KNOWN)]
        more = [o for o in OTHER_NUMBERS if o not in OPS]
        OPS, KNOWN = OPS + more, KNOWN + ["other number, not in the bank"] * len(more)

    class Seen(ops.View):
        """A grid that remembers the masks and panels it was asked for."""
        def where(self, things, place, own=False):
            key = id(things), place, own
            if key not in self._t:
                self._t[key] = super().where(things, place, own)
            return self._t[key]

        def which(self, name):
            kind, colour, prop = name.split("|")
            if name not in self._w and kind != "cells" and prop in ("any", "with hole"):            # as in ops.table, without the rest of the table
                ts = self.things(kind, colour if colour == "*" else int(colour))
                self._w[name] = ts if prop == "any" else [t for t in ts if t.holes.any()] if len(ts) <= 60 else []
            return super().which(name)
    globals()["Seen"], cuts = Seen, ops.cuts
    ops.cuts = lambda v, how: v._t[how] if how in v._t else v._t.setdefault(how, cuts(v, how))
    globals()["NEED"], globals()["COLOURS"], globals()["INDEX"] = [need(o) for o in OPS], [colours(o) for o in OPS], {o: i for i, o in enumerate(OPS)}


def colours(o) -> set:
    """The colours an operation names."""
    named = set(o[1:3]) if o[0] == "exchange" else {o[-1]} if o[0] in ("paint", "lay panels", "complete", "surround") else set()
    for kind, colour, which in (s.split("|") for s in o[1:] if isinstance(s, str) and s.count("|") == 2):
        named |= {int(c) for c in (colour, which[1:] * (which[0] == "=")) if c.isdigit()}
    return {c for c in named if isinstance(c, int)}


def renamed(o, to: dict) -> tuple:
    """The operation with other colours in the place of those it names."""
    if o[0] == "exchange":
        return ("exchange", *sorted(to.get(c, c) for c in o[1:]))
    out = list(o)
    for i, s in enumerate(o):
        if isinstance(s, str) and s.count("|") == 2:
            kind, colour, which = s.split("|")
            out[i] = "|".join((kind, str(to.get(int(colour), colour)) if colour.isdigit() else colour, f"={to.get(int(which[1:]), which[1:])}" if which[0] == "=" else which))
    return (*out[:-1], to.get(out[-1], out[-1])) if o[0] in ("paint", "lay panels", "complete", "surround") else tuple(out)


def after(view, op):
    try:
        g = ops.do(view, op)
    except (IndexError, ValueError):
        return None
    return None if g is None or g.size == 0 or max(g.shape) > 30 else np.ascontiguousarray(g)


# --- which operations can lead from a grid to the goal? --------------------------------------------------------------------------------------------------------

def need(o) -> tuple:
    """The condition of may_give that has to hold between a grid and the goal before this operation can lead from the one to the other."""
    act, end = o[0], o[-1]
    if act == "paint":
        return ("under" if o[3] == "under" else "to", end if isinstance(end, int) else "known")
    if act in ("keep", "erase"):
        return "to", "background"
    if act in ("complete", "complete figure", "complete about"):
        return "filled" if o[1][:6] == "period" else "from", end if act == "complete" else "background"
    if act == "move" and o[1][2:] == "|*|any" and isinstance(end, int):          # the whole figure moves
        return "shifted", o[2], end
    if act == "move":                                                          # along the columns or along the rows
        return "same cells" if end == "stop" else "moved", "columns" if o[2] in "ud" else "rows"
    if act == "copy":
        return "copied", o[2]
    if act in ("pull", "turn in place", "stamp"):
        return {"pull": ("same cells", "all"), "turn in place": ("moved", "all"), "stamp": ("copied",)}[act]
    if act in ("exchange", "turn"):
        return (act,)
    if act[:4] == "crop":
        return "crop", "figure" if o == ("crop", "cells|*|figure") else "all" if act in ("crop", "crop inner") else "alone"
    if act == "shrink" and end != "rim":
        return "shrink", end if end == "repeated lines" else "other"
    if act == "panels to cells" or act == "lay panels" and isinstance(end, int):
        return act, *o[1:]
    return "size", *o


def size(o, h: int, w: int):
    """The size of what this operation makes of a grid of h x w; None when the size alone does not tell it."""
    act = o[0]
    if act == "enlarge":
        return (h * o[1], w * o[1]) if isinstance(o[1], int) else None
    if act == "repeat":
        return h * o[1], w * o[2]
    if act == "join":
        return (h, 2 * w) if o[1] in "lr" else (2 * h, w)
    if act in ("panel", "lay panels"):
        n, along = (0, "") if o[1] == "lines" else (int(o[1][:-1]), o[1][-1])
        return None if not n else (h, w // n) if along == "h" else (h // n, w)
    if act == "half":
        return (h // 2, w) if o[1] in "ud" else (h, w // 2)
    return {"join four": (2 * h, 2 * w), "tile itself": (h * h, w * w), "surround": (h + 2, w + 2), "shrink": (h - 2, w - 2), "corner": (o[-1], o[-1])}[act]


def slid(h: int, w: int, way: str, k: int) -> list:
    """Of a grid of h x w that is pushed k cells this way: the slices of the cells it reaches, and of the cells they come from. None when it is pushed off."""
    dy, dx = ops.STEP[way]
    return [tuple(slice(max(s * d * k, 0), m + min(s * d * k, 0)) for d, m in ((dy, h), (dx, w))) for s in (1, -1)] if k * abs(dy) < h and k * abs(dx) < w else None


def may_give(S: np.ndarray, y: np.ndarray, background, needs) -> dict:
    """{condition: does it hold between each of the grids S, all of one size, and the goal y?}. A condition that no grid can meet is left out."""
    (N, h, w), (H, W), colour, at = S.shape, y.shape, np.arange(10), np.arange(len(S))
    flat = S.reshape(N, -1)
    place = flat + 10 * at[:, None]
    n, m = np.bincount(place.ravel(), minlength=10 * N).reshape(N, 10), np.bincount(y.ravel(), minlength=10)       # cells of every colour
    top = n == n.max(1, keepdims=True)
    bg = np.where(top[:, 0], 0, top.argmax(1)) if background is None else np.full(N, background)
    is_bg = colour == bg[:, None]
    out, every = {}, np.ones(N, bool)
    if (h, w) == (H, W):
        D = flat != y.ravel()
        many = D.sum(1, keepdims=True)                                          # cells that differ, and how many of them have a colour in the goal and in the grid
        come, go = D.astype(np.float32) @ (y.ravel()[:, None] == colour).astype(np.float32), np.bincount(place[D], minlength=10 * N).reshape(N, 10)
        to, of, known = come == many, go == many, ~((come > 0) & (n == 0) & ~is_bg).any(1)            # known: no colour comes in that the grid does not have
        for c in colour.tolist():
            out["to", c], out["under", c], out["from", c], out["filled", c] = to[:, c], to[:, c] & of[at, bg], of[:, c], of[:, c] & (m[c] == 0)
        out["to", "known"], out["under", "known"], out["to", "background"] = known, known & of[at, bg], to[at, bg]
        out["from", "background"], out["filled", "background"] = of[at, bg], of[at, bg] & (m[bg] == 0)
        out["same cells", "all"], out["moved", "all"], out["copied",] = (n == m).all(1), known & ((m <= n) | is_bg).all(1), known & ~((S != bg[:, None, None]) & (y == bg[:, None, None])).any((1, 2))
        if any(k[0] in ("moved", "same cells") and k[1] != "all" for k in needs):          # the same line by line
            for name, long, line in (("rows", h, np.arange(h).repeat(w)), ("columns", w, np.tile(np.arange(w), h))):
                a, b = np.bincount((place * long + line).ravel(), minlength=10 * N * long).reshape(N, 10, long), np.bincount(y.ravel().astype(int) * long + line, minlength=10 * long).reshape(10, long)
                out["same cells", name], out["moved", name] = (a == b).all((1, 2)), known & ((b <= a) | is_bg[:, :, None]).all((1, 2))
        some = np.flatnonzero(out["copied",])
        for way in {k[1] for k in needs if k[0] == "copied" and len(k) > 1}:    # every new cell has its colour somewhere behind it
            got, out["copied", way] = S[some] == y, np.zeros(N, bool)
            for k in range(1, max(h, w)):
                if move := slid(h, w, way, k):
                    got[:, move[0][0], move[0][1]] |= S[some][:, move[1][0], move[1][1]] == y[move[0]]
            out["copied", way][some] = got.all((1, 2))
        out["exchange",] = (np.sort(n, 1) == np.sort(m)).all(1)
    if (h, w) in ((H, W), (W, H)):
        out["turn",] = (n == m).all(1)
    if H <= h and W <= w:
        figure = S != bg[:, None, None]
        out["crop", "figure"] = every
        for a, long in ((2, H), (1, W)):                                        # the box of the figure has the size of the goal
            seen = figure.any(a)
            out["crop", "figure"] = out["crop", "figure"] & (seen.shape[1] - seen.argmax(1) - seen[:, ::-1].argmax(1) == long)
        out["shrink", "repeated lines"] = ((S[:, 1:] != S[:, :-1]).any(2).sum(1) == H - 1) & ((S[:, :, 1:] != S[:, :, :-1]).any(1).sum(1) == W - 1)
        out["shrink", "other"] = every
    if H <= h and W <= w and any(k[0] == "crop" and k[1] != "figure" for k in needs):
        blank = y == bg[:, None, None]                                          # what a crop may leave blank when it takes the things alone
        out["crop", "all"], out["crop", "alone"] = np.zeros(N, bool), np.zeros(N, bool)
        for a in range(h - H + 1):
            for b in range(w - W + 1):
                same = S[:, a:a + H, b:b + W] == y
                out["crop", "all"] |= same.all((1, 2))
                out["crop", "alone"] |= (same | blank).all((1, 2))
    two, panels = (m == 0) | is_bg, None
    if H <= h and W <= w and (H, W) != (h, w):
        lines = [((S == S[:, :, :1]).all(2), S[:, :, 0]), ((S == S[:, :1]).all(1), S[:, 0])]             # rows, columns of one colour; ops.cuts cuts at the colour with most of them, background aside
        full = sum(np.bincount((of_ + 10 * at[:, None])[one], minlength=10 * N).reshape(N, 10) for one, of_ in lines)
        cut = np.where((full * ~is_bg).any(1), (full * ~is_bg).argmax(1), bg)[:, None]
        panels = [(~(one & (of_ == cut)) & np.concatenate((np.ones((N, 1), bool), (one & (of_ == cut))[:, :-1]), 1)).sum(1) for one, of_ in lines]             # so many panels down and across
    for key in needs:
        if key[0] == "panels to cells":
            if panels:
                out[key] = (panels[0] == H) & (panels[1] == W)
        elif key[0] == "shifted" and (h, w) == (H, W):
            move = slid(h, w, key[1], key[2])
            out[key] = (S[:, move[1][0], move[1][1]] == y[move[0]]).all((1, 2)) if move else every
        elif key[0] in ("size", "lay panels"):
            told = size(key[key[0] == "size":], h, w)
            if told == (H, W) or told is None and (H % h == 0 and W % w == 0 if key[1] == "enlarge" else panels):
                out[key] = (two | (colour == key[-1])).all(1) if key[0] == "lay panels" else every
                if told is None and key[1] != "enlarge":
                    out[key] = out[key] & (panels[0] * panels[1] > 1)
    return out


def conditions(shelf: Shelf, numbers: list, y: np.ndarray) -> np.ndarray:
    """Which conditions, in the order of shelf.needs and packed to bits, hold between the grids of these numbers and the goal y. None holds for -1."""
    out, by_size = np.zeros((len(numbers), len(shelf.needs)), bool), collections.defaultdict(list)
    for k, i in enumerate(numbers):
        if i >= 0:
            by_size[shelf.grids[i].shape].append(k)
    for same in by_size.values():
        for part in (same[k:k + CHUNK] for k in range(0, len(same), CHUNK)):
            holds = may_give(np.stack([shelf.grids[numbers[k]] for k in part]), y, shelf.background, shelf.needs)
            for c, key in enumerate(shelf.needs):
                if key in holds:
                    out[part, c] = holds[key]
    return np.packbits(out, axis=1)


def give(shelf: Shelf, asked: dict, y: np.ndarray) -> dict:
    """{number of a grid: which of the operations asked for it make the goal y of it}. asked: the operations by number, or a row of `conditions`."""
    out = {}
    for i, some in asked.items():
        if isinstance(some, np.ndarray):
            some = [o for holds, ops_ in zip(np.unpackbits(some).tolist(), shelf.needs.values()) if holds for o in ops_]
        v = Seen(shelf.grids[i], shelf.background)
        out[i] = {o for o in some if (g := after(v, OPS[o])) is not None and g.shape == y.shape and (g == y).all()}
    return out


# --- the search -----------------------------------------------------------------------------------------------------------------------------------------------

class Shelf:
    """The different grids that lists of the operations `use` make of one input, by number: 0 is the input, -1 stands for undefined."""

    def __init__(self, x: np.ndarray, background, use=()):
        self.number, self.grids, self.background, self.views, self.steps = {}, [], background, {}, {}
        self.use, self.needs, self.paintings = use, collections.defaultdict(list), collections.defaultdict(list)
        for i in use:
            self.needs[NEED[i]].append(i)
            if OPS[i][0] == "paint" and isinstance(OPS[i][4], int):
                self.paintings[OPS[i][1:4]].append((i, OPS[i][4]))
        self.put(x)

    def put(self, g) -> int:
        if g is None:
            return -1
        i = self.number.setdefault((g.shape, g.tobytes()), len(self.grids))
        if i == len(self.grids):
            self.grids.append(g)
        return i

    def step(self, i: int, o: int) -> int:
        if i < 0:
            return -1
        if (i, o) not in self.steps:
            if i not in self.views:
                self.views[i] = Seen(self.grids[i], self.background)
            self.steps[i, o] = self.put(after(self.views[i], OPS[o]))
        return self.steps[i, o]

    def row(self, i: int) -> list:
        """What every operation makes of grid i."""
        if i < 0:
            return [-1] * len(self.use)
        v, out = Seen(self.grids[i], self.background), {}
        for (things, place, layer), some in self.paintings.items():             # as in ops.do, with one mask for all colours
            ts = v.which(things)
            mask = v.where(ts, place)[0] if ts else None
            mask = mask & ~v.fig if ts and layer == "under" else mask
            for o, c in some:
                out[o] = self.put(np.where(mask, np.int8(c), v.g)) if ts else -1 if ts is None else i
        return [out[o] if o in out else self.put(after(v, OPS[o])) for o in self.use]


def copies(l: tuple, alike: list) -> list:
    """The list with every choice of colours, in the same order, in the place of those that no demonstration has. None when it does not have the first ones of a row of `alike`: every list comes out once."""
    named = set().union(*(COLOURS[o] for o in l))
    met = [[c for c in row if c in named] for row in alike]
    if any(m != row[:len(m)] for m, row in zip(met, alike)):
        return []
    old = [c for m in met for c in m]
    others = (dict(zip(old, itertools.chain(*new))) for new in itertools.product(*(itertools.combinations(row, len(m)) for m, row in zip(met, alike))))
    return [tuple(INDEX[renamed(OPS[o], to)] for o in l) for to in others] if old else [l]


def search(job: tuple) -> tuple:
    """All lists of a task that give every demonstration; asked for, also what the shortest lists that give all demonstrations but one make of that one (three times as slow)."""
    file, steps, background, leave_out = job
    start, pairs = time.time(), json.loads(file.read_text())["train"]          # the demonstrations; "test" is never looked at here
    X, Y = ([np.array(p[k], np.int8) for p in pairs] for k in ("input", "output"))
    alike, there = [[]], {c for g in X + Y for c in np.unique(g).tolist()}
    for c in range(1, 10):                                                     # rows of neighbouring colours that no demonstration has: the first ones of a row stand for the others, `copies` puts these
        alike = [*alike, []] if c in there else [*alike[:-1], [*alike[-1], c]]   # back in. A row ends at a colour that is there, because ties between colours go to the smaller number
    use = np.array([i for i, c in enumerate(COLOURS) if leave_out or not c & {c for row in alike for c in row[steps - 1:]}])
    n, shelves = len(pairs), [Shelf(x, background, use.tolist()) for x in X]
    goal, small_first = tuple(s.put(y) for s, y in zip(shelves, Y)), sorted(range(n), key=lambda j: X[j].size + Y[j].size)
    levels, back, lists, votes = [[(0,) * n]], [], {}, [{"length": None, "lists": 0, "right": False}] * n  # a state: the number of its grid in every demonstration; levels[k]: after k operations

    def ways(level: int, s: int):
        """Every list of operations into a state, with the states on its way."""
        if not level:
            yield (), (levels[0][0],)
            return
        for before, o in back[level - 1][s]:
            for l, passed in ways(level - 1, before):
                yield (*l, o), (*passed, levels[level][s])

    def note(length: int, hits: list) -> None:
        """hits: (a state after length - 1 operations, the last operation, the one demonstration it misses or None)."""
        found = [(*l, o) for s, o, but in hits if but is None and levels[length - 1][s] != goal for l, _ in ways(length - 1, s)]
        lists[length] = np.array(found if leave_out else [c for l in found for c in copies(l, alike)], np.int16).reshape(-1, length)
        for j in (j for j in range(n) if leave_out and not votes[j]["lists"]):  # as if demonstration j were not there: every operation has to change one of the others
            others, said = [i for i in range(n) if i != j], collections.Counter()
            for s, o, but in hits:
                if but in (None, j):
                    good = sum(all(any(a[i] != b[i] for i in others) for a, b in zip(passed, (*passed[1:], goal))) for _, passed in ways(length - 1, s))
                    if good:
                        said[shelves[j].step(levels[length - 1][s][j], o)] += good
            best = max((i for i in said if i >= 0), key=said.get, default=None)  # the commonest answer, the first found of equals
            votes[j] = {"length": length if said else None, "lists": sum(said.values()), "right": best == goal[j]}

    def narrow(most: int, leads) -> tuple:
        """The pairs of a state and an operation that are at the goal, or one operation before it (`leads`), in all demonstrations but `most`, and the grids they make. Small grids are tried first."""
        many = len(states) * len(use)
        left, missed, made = np.arange(many), np.zeros(many, int), np.empty((many, n), np.int32)
        for j in small_first:
            s, o = np.divmod(left, len(use))
            if j not in tables and 20 * len(left) > many:                       # what every operation makes of every grid
                kinds_, where = np.unique(states[:, j], return_inverse=True)
                tables[j] = np.array([shelves[j].row(i) for i in kinds_.tolist()], np.int32)[where.ravel()]
            made[left, j] = tables[j][s, o] if j in tables else [shelves[j].step(i, k) for i, k in zip(states[s, j].tolist(), use[o].tolist())]
            missed[left] += ~leads(j, made[left, j], left)
            left = left[missed[left] <= most]
        return left, made[left]

    def one_before(j: int, grids: np.ndarray, left: np.ndarray) -> np.ndarray:
        numbers = sorted(set(grids.tolist()) - {-1})
        last[j] = give(shelves[j], dict(zip(numbers, conditions(shelves[j], numbers, Y[j]))), Y[j])
        return np.isin(grids, [i for i, l in last[j].items() if l])

    def before_in_all() -> tuple:
        """As narrow(0, one_before) and faster: first the pairs for which one condition holds in every demonstration, then only operations that lead to the goals of the demonstrations before."""
        can, have = np.full((len(states) * len(use), (len(shelves[0].needs) + 7) // 8), 255, np.uint8), None

        def may(j: int, grids: np.ndarray, left: np.ndarray) -> np.ndarray:
            numbers, where = np.unique(grids, return_inverse=True)
            can[left] &= conditions(shelves[j], numbers.tolist(), Y[j])[where.ravel()]
            return can[left].any(1)
        left, made = narrow(0, may)
        for j in small_first:
            numbers, where = np.unique(made[:, j], return_inverse=True)
            if have is None:
                asked = np.zeros((len(numbers), can.shape[1]), np.uint8)
                np.bitwise_or.at(asked, where.ravel(), can[left])
                asked = dict(zip(numbers.tolist(), asked))
            else:
                asked = collections.defaultdict(set)
                for i, ops_ in zip(made[:, j].tolist(), have):
                    asked[i] |= ops_
            last[j] = give(shelves[j], asked, Y[j])
            have = [last[j][i] if have is None else have[k] & last[j][i] for k, i in enumerate(made[:, j].tolist())]
            some = np.array([bool(h) for h in have], bool)
            left, made, have = left[some], made[some], [h for h in have if h]
        return left, made
    for length in range(1, steps):
        states, tables, last, end = np.array(levels[-1], np.int32), {}, {}, length == steps - 1
        pairs_, made = narrow(int(leave_out) if end else n, lambda j, grids, left: grids == goal[j])
        miss = made != np.array(goal)
        before, by = np.divmod(pairs_, len(use))
        note(length, [(s, o, int(m.argmax()) if m.any() else None) for s, o, m in zip(before.tolist(), use[by].tolist(), miss) if m.sum() <= 1])
        if end:                                                                # the last operation is told by the goals: grids that no operation takes there are left at once
            pairs_, made = narrow(0 if all(v["lists"] for v in votes) else 1, one_before) if leave_out else before_in_all()
            before, by = np.divmod(pairs_, len(use))
        keep = ((made < 0).sum(1) <= leave_out) & (made != states[before]).any(1) & (made > 0).any(1)            # defined, something changed, not back at the inputs
        new, into = np.unique(made[keep], axis=0, return_inverse=True)
        back.append([[] for _ in new])
        for s, k, o in zip(into.ravel().tolist(), before[keep].tolist(), use[by[keep]].tolist()):
            back[-1][s].append((k, o))
        levels.append(list(map(tuple, new.tolist())))
        if end:
            hits = []
            for s, grids in enumerate(levels[-1]):
                have = [last[j].get(i, ()) for j, i in enumerate(grids)]
                many = collections.Counter(o for h in have for o in h)
                hits += [(s, o, None if c == n else next(j for j in range(n) if o not in have[j])) for o, c in sorted(many.items()) if c >= n - 1]
            note(steps, hits)
    return file.stem, {"lists": lists, "one left out": votes if leave_out else [], "seconds": round(time.time() - start, 1), "states": [len(l) for l in levels]}


def check(files: list, tries: int, rng=np.random.default_rng(0)) -> None:
    """Does may_give let through every operation that leads from a grid to a goal? Tried with every operation on random grids of the demonstrations, and on what two random operations make of them."""
    grids = [np.array(p[k], np.int8) for f in files for p in json.loads(f.read_text())["train"] for k in ("input", "output")]
    tried, never, needs = 0, [], set(NEED)
    for i, o in enumerate(OPS):
        done = 0
        for _ in range(20 * tries):
            g = grids[rng.integers(len(grids))]
            for _ in range(rng.integers(3)):
                z = after(Seen(g, None), OPS[rng.integers(len(OPS))])
                g = g if z is None else z
            for background in (None, 0):
                y = after(Seen(g, background), o)
                if y is not None:
                    holds = may_give(g[None], y, background, needs)
                    assert NEED[i] in holds and holds[NEED[i]][0], (o, g.tolist())
                    done += (y.shape != g.shape or (y != g).any()) and background is None
            if done >= tries:
                break
        tried += done
        never += [o] * (not done)
    print(f"{len(OPS)} operations, {tried} grids changed, every one let through; {len(never)} operations changed no grid: {never[:20]}")


# --- the count ------------------------------------------------------------------------------------------------------------------------------------------------

SETS = {"27 kinds, without the colours held out": ("practised", ("practised",)), "27 kinds": ("practised", ("practised", "held colour")),
        "27 kinds, also with other numbers": ("all", ("practised", "held colour", "other number", "other number, not in the bank")),
        "all operations": ("all", ("practised", "held colour", "other number", "not practised"))}
WHAT = ["Made by scripts/arc/lists_ceiling.py, which says what is searched. The search saw the demonstrations only; the tests were opened once, to count.",
        "table: lists of up to so many operations. fits: the tasks for which some list gives every demonstration. commonest answer right: for so many of them the commonest answer of the shortest fitting",
        "lists is right on every test grid; of all lists: the same with every fitting list. some list right: some fitting list is right on every test grid. right and solved by networks without codes: by each of",
        "six networks that were trained on the demonstrations of these tasks too (2026-12-22-mdlarc-best-setting-per-task.json). Of the networks before they learned these tasks (41.00 by votes,",
        "2026-12-21-arc-agi-1-base.md) the repository keeps no answers per task.",
        "background: the commonest colour of each grid, as the run practises it, or black in every grid. 27 kinds, without the colours held out: four kinds are never painted in two colours each, as the",
        "network sees them. It sees every task in many colours, so this row is stricter than what the run meets.",
        "one demonstration left out: the commonest answer of the shortest lists that give all other demonstrations, on the one left out, for tasks drawn at random. asked: demonstrations with such a list.",
        "kinds: [right tasks in which every shortest right list has the kind, right tasks in which some shortest right list has it].",
        "tasks: the evaluation tasks with a fitting list. list: the first shortest right one, or the first shortest one where none is right; right: whose answers are right on every test grid; networks: how",
        "many of the six networks solve the task."]


def answers(found: dict, file: Path, background) -> dict:
    """{length: (lists, right on each test grid, number of the answer to each)}; an operation that is undefined on a test grid gives no answer, -1. This is where the tests are opened."""
    shelves, goal = [], []
    for p in json.loads(file.read_text())["test"]:
        shelves.append(Shelf(np.array(p["input"], np.int8), background))
        goal.append(shelves[-1].put(np.array(p["output"], np.int8)))
    out = {}
    for length, lists in found["lists"].items():
        said = np.zeros((len(lists), len(goal)), np.int32)
        for k, l in enumerate(lists.tolist()):
            for j, s in enumerate(shelves):
                for o in l:
                    said[k, j] = s.step(int(said[k, j]), o)
        out[length] = lists, said == np.array(goal), said
    return out


def judged(answered: dict, allowed: np.ndarray, most: int) -> dict | None:
    """The fitting lists of allowed operations, up to `most` of them, held against the tests. None without such a list. Of equally common answers the first found counts."""
    parts = [tuple(x[allowed[a[0]].all(1)] for x in a) for length, a in sorted(answered.items()) if length <= most]
    parts = [p for p in parts if len(p[0])]
    if not parts:
        return None

    def commonest(some: list) -> bool:
        right, said = (np.concatenate([p[i] for p in some]) for i in (1, 2))
        votes = [collections.Counter(i for i in column.tolist() if i >= 0).most_common(1) for column in said.T]
        return all(v and right[said[:, j] == v[0][0], j].all() for j, v in enumerate(votes))
    good = [p[0][p[1].all(1)] for p in parts]
    first = next((g for g in good if len(g)), None)
    return {"shortest lists": len(parts[0][0]), "shortest lists wrong": len(parts[0][0]) - len(good[0]), "lists": sum(len(p[0]) for p in parts),
            "lists wrong": sum(len(p[0]) - len(g) for p, g in zip(parts, good)), "commonest": commonest(parts[:1]), "commonest of all": commonest(parts), "some": first is not None,
            "right lists": first, "list": [OPS[o] for o in (parts[0][0] if first is None else first)[0].tolist()]}


def count(args) -> dict:
    """The table over every search in --work, the tasks with their lists, the kinds in them, and how many of these tasks the networks without codes solve."""
    networks = json.loads((DOCS / "2026-12-22-mdlarc-best-setting-per-task.json").read_text())
    networks = {k: dict(zip(networks["tasks"], v)) for k, v in networks.items() if k not in ("tasks", "neo_once_rearc")}
    table, left_out, used, known, names, tasks = [], [], {}, {}, {}, collections.defaultdict(dict)
    for which in STEPS:
        load(args.operations, args.data, which)
        known[which], kind = dict(collections.Counter(KNOWN)), [" ".join(map(str, KIND(o))) for o in OPS]
        for split, background in itertools.product(("evaluation", "training"), ("commonest", "black")):
            file, one = (args.work / f"{split}-{which}-{background}{end}.pkl" for end in ("", "-one-left-out"))
            if one.exists():
                d = pickle.loads(one.read_bytes())
                votes = [(v, any(map(len, r["lists"].values()))) for r in d["tasks"].values() for v in r["one left out"]]
                for length, whole in itertools.product(range(1, d["steps"] + 1), (True, False)):
                    some = [v["right"] for v, all_ in votes if v["length"] == length and all_ == whole]
                    left_out += [{"tasks": split, "background": background, "searched": len(d["tasks"]), "demonstrations": len(votes), "operations": which, "length": length,
                                  "a list gives all demonstrations": whole, "asked": len(some), "missed": len(some) - sum(some)}] * bool(some)
            if not file.exists():
                continue
            d, solved, large = pickle.loads(file.read_bytes()), {}, set()
            assert d["operations"] == OPS and d["known"] == KNOWN
            for t, r in d["tasks"].items():
                if any(map(len, r["lists"].values())):
                    solved[t] = answers(r, args.data / split / f"{t}.json", None if background == "commonest" else 0)
                    if any(len(g) * len(g[0]) > 400 for part in json.loads((args.data / split / f"{t}.json").read_text()).values() for p in part for g in p.values()):
                        large.add(t)
            for name, (of, ways) in SETS.items():
                allowed = np.array([k in ways for k in KNOWN])
                for most in range(1, d["steps"] + 1) if of == which else ():
                    j = {t: v for t, a in solved.items() if (v := judged(a, allowed, most))}
                    right = [t for t, v in j.items() if v["some"]]
                    row = {"tasks": split, "background": background, "operations": name, "number of them": int(allowed.sum()), "up to": most, "searched": len(d["tasks"]), "fits": len(j),
                           "commonest answer right": sum(v["commonest"] for v in j.values()), "of all lists": sum(v["commonest of all"] for v in j.values()), "some list right": len(right),
                           "of these with a grid above 400 cells": len(large & set(right)), "tasks with a wrong shortest list": sum(v["shortest lists wrong"] > 0 for v in j.values())}
                    row |= {k: sum(v[k] for v in j.values()) for k in ("shortest lists", "shortest lists wrong", "lists", "lists wrong")}
                    if split == "evaluation" and right:
                        row["right and solved by networks without codes"] = [sum(v[t] for t in right) for v in networks.values()]
                        row["right and solved by none of them"] = sorted(t for t in right if not any(v[t] for v in networks.values()))
                    table.append(row)
                if of != which or name not in ("27 kinds", "all operations"):
                    continue
                key, black = f"{split}, {name}", ", only with a black background" * (background == "black")
                names[key + black] = " ".join(sorted(set(right) - set(names.get(key, "").split() if black else ())))
                for t, v in j.items() if split == "evaluation" else ():
                    if not black or t in names[key + black]:
                        tasks[t]["networks"] = sum(n[t] for n in networks.values())
                        whose = "commonest" if v["commonest"] else "some" if v["some"] else "none"
                        tasks[t][name + black] = {"list": v["list"], "right": whose, "shortest lists": v["shortest lists"], "wrong": v["shortest lists wrong"]}
                if not black:
                    some, every = (collections.Counter(k for t in right for k in how(*({kind[o] for o in l} for l in j[t]["right lists"].tolist()))) for how in (set().union, set.intersection))
                    used[key] = {k: [every[k], n] for k, n in sorted(some.items(), key=lambda x: (-every[x[0]], -x[1])) if every[k] or which == "practised"}
    return {"what": WHAT, "operations": known, "table": table, "one demonstration left out": left_out, "kinds": used, "tasks with a right list": names, "tasks": dict(sorted(tasks.items()))}


def lines(x, deep: int = 0) -> str:
    """JSON with one row of a table, one kind or one task to a line."""
    if deep == 2 or not isinstance(x, (dict, list)):
        return json.dumps(x)
    inside = [f"{json.dumps(k)}: {lines(v, deep + 1)}" for k, v in x.items()] if isinstance(x, dict) else [lines(v, deep + 1) for v in x]
    return "[{"[isinstance(x, dict)] + "\n" + ",\n".join(" " * (deep + 1) + i for i in inside) + "\n" + " " * deep + "]}"[isinstance(x, dict)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("do", choices=("check", "search", "count"))
    parser.add_argument("--operations", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--split", choices=("evaluation", "training"), default="evaluation")
    parser.add_argument("--which", choices=tuple(STEPS), default="practised")
    parser.add_argument("--background", choices=("commonest", "black"), default="commonest")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--only", nargs="*", help="these tasks")
    parser.add_argument("--leave-out", action="store_true", help="search also with every demonstration left out in turn, for a hundred tasks drawn at random")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    load(args.operations, args.data, args.which)
    files = [f for f in sorted((args.data / args.split).glob("*.json")) if not args.only or f.stem in args.only]
    if args.leave_out and not args.only:
        files = sorted(random.Random("one left out").sample(files, 100))
    if args.do == "check":
        check(files, 12 if args.which == "practised" else 2)
    if args.do == "search":
        steps, start, found, to = args.steps or STEPS[args.which], time.time(), {}, args.work / f"{args.split}-{args.which}-{args.background}{'-one-left-out' * args.leave_out}.pkl"
        with multiprocessing.get_context("fork").Pool(args.processes) as pool:
            for i, (task, r) in enumerate(pool.imap_unordered(search, [(f, steps, None if args.background == "commonest" else 0, args.leave_out) for f in files])):
                found[task] = r
                if i % 20 == 19 or i == len(files) - 1:
                    some, slowest = sum(any(map(len, r["lists"].values())) for r in found.values()), max((r["seconds"], t) for t, r in found.items())
                    print(i + 1, "tasks,", some, "with a list,", round(time.time() - start), "s; slowest", slowest, flush=True)
                    to.write_bytes(pickle.dumps({"operations": OPS, "known": KNOWN, "steps": steps, "tasks": found}))
    if args.do == "count":
        result = count(args)
        for r in result["table"] + result["one demonstration left out"]:
            print(json.dumps(r))
        args.out.write_text(lines(result) + "\n")


if __name__ == "__main__":
    main()
