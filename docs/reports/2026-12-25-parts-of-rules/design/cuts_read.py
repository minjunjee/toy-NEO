"""What does the back of a cut read, and can the value be handed over as a written grid? Counted by running, on each task's own RE-ARC grids.

For each of the 4,254 cuts of joined-parts.json, on GRIDS grids of its own task:
  names_input   the text of the back names the input I (the outside plan's 98%)
  size_only     ... but only inside height(I), width(I), shape(I), canvas-like uses; told by running: with a grid of the same size, all in one colour the grid does not hold much of
  exact         the written grid gives the value back exactly (decode(write(value)) == value)
  with_input    back(I, decode(W)) == output : the step sees the original input and the written grid
  alone         back(W, decode(W)) == output : the written grid stands in the place of the input as well
How a value is written: a grid as it is; cells and a place in one colour the picture does not use on an empty grid of the input's size; an object in its own colours, on an empty
grid whose empty cells are told apart from every colour (11th symbol, None here) or, `plain`, on the grid's commonest colour as the outside plan draws it. Objects are drawn all together.
They are read back by the DSL's own objects() in its eight forms, the first form that was right on all grids.
"""
import collections, json, random, sys, itertools, ast
from multiprocessing import Pool
from pathlib import Path
import joined_tasks as j
D = Path(__file__).resolve().parent / "made"; GRIDS = 8


def write(kind, grid, value, empty):
    """-> tuple grid or None. empty: the symbol of an empty cell; -1 = a symbol of its own"""
    h, w = len(grid), len(grid[0])
    if kind == "grid": return value
    if kind in ("cells", "place"):
        at = list(value) if kind == "cells" else [value]
        if any(not (0 <= r < h and 0 <= c < w) for r, c in at): return None
        s = set(at); return tuple(tuple(5 if (r, c) in s else 0 for c in range(w)) for r in range(h))
    things = list(value) if kind == "objects" else [value]
    on = {}
    if any(not (isinstance(m, tuple) and len(m) == 2) for t in things for m in t): return None
    if things and all(type(m[1]) is int and type(m[0]) is int for t in things for m in t):          # sets of bare cells: one colour, no more
        if any(empty == 5 for _ in (0,)): return None
        things = [[(5, m) for m in t] for t in things]
    if any(type(m[0]) is not int or not isinstance(m[1], tuple) or len(m[1]) != 2 or not all(type(q) is int for q in m[1]) or not 0 <= m[0] <= 9 for t in things for m in t): return None   # pairs of places are no picture
    for t in things:
        for cell, at in t:
            if not (0 <= at[0] < h and 0 <= at[1] < w): return None
            if at in on and on[at] != cell: return None
            on[at] = cell
    return tuple(tuple(on.get((r, c), empty) for c in range(w)) for r in range(h))


FORMS = list(itertools.product((True, False), (True, False)))                 # one colour an object, diagonal neighbours


def read(kind, W, empty, form, lang, bare=False):
    if kind == "grid": return W
    if bare: return None if kind != "objects" else frozenset(frozenset(at for _, at in t) for t in read(kind, W, empty, form, lang))
    if kind in ("cells", "place"):
        got = frozenset((r, c) for r, row in enumerate(W) for c, v in enumerate(row) if v == 5)
        return got if kind == "cells" else (next(iter(got)) if len(got) == 1 else None)
    cells = {(r, c): v for r, row in enumerate(W) for c, v in enumerate(row) if v != empty}
    if kind == "object": return frozenset((v, at) for at, v in cells.items())
    if form == "colour":                                                        # one thing a colour
        by = collections.defaultdict(set)
        for at, v in cells.items(): by[v].add((v, at))
        return frozenset(map(frozenset, by.values()))
    one, diag = form; left, out = dict(cells), []
    while left:
        at, v = left.popitem(); thing, todo = {(v, at)}, [(at, v)]
        while todo:
            (r, c), u = todo.pop()
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)) + (((1, 1), (1, -1), (-1, 1), (-1, -1)) if diag else ()):
                n = r + dr, c + dc
                if n in left and (not one or left[n] == u):
                    x = left.pop(n); thing.add((x, n)); todo.append((n, x))
        out.append(frozenset(thing))
    return frozenset(out)


def is_bare(kind, value):
    """objects that are sets of cells without colours"""
    return kind == "objects" and value is not None and all(isinstance(m, tuple) and len(m) == 2 and type(m[1]) is int for t in value for m in t)


def job(task):
    M = j.MAKER; L = M.language; cuts = [c for c in M.cuts if c["task"] == task]
    if not cuts: return []
    rng = random.Random("cuts " + task); idx = rng.sample(range(M.inputs.many(task)), 60); grids = []
    for i in idx:
        x, y = M.inputs.grid(task, i), M.inputs.grid(task, i, 1)
        if len(x) * len(x[0]) <= 400 or len(grids) < 2: grids.append((x, y))
        if len(grids) == GRIDS: break
    out = []
    for c in cuts:
        kind, name = c["kind"], c["value"]; front, back = L.part(task, name), L.part(task, "RETURN", (name,))
        lines = L.needed(task, "RETURN", (name,)); reads = any("I" in j.names_in(l) for _, l in lines)
        row = dict(task=task, value=name, kind=kind, f=c["front steps"], b=c["back steps"], names_input=reads)
        vals = [(x, y, j.run(front, x, seconds=2)) for x, y in grids]; vals = [t for t in vals if t[2] is not None and j.run(back, t[0], t[2], seconds=2) == t[1]]
        row["n"] = len(vals)
        if len(vals) < 3: out.append(row); continue
        # is only the size of the input read?
        blank = lambda x: tuple(tuple(0 for _ in r) for r in x)
        row["size_only"] = all(j.run(back, blank(x), v, seconds=2) == y for x, y, v in vals)
        if kind in ("number", "colour"):
            out.append(row); continue
        for tag, own in (("own", True), ("plain", False)):                      # an empty cell has a symbol of its own, or the grid's commonest colour
            def common(x): return -1 if own else collections.Counter(v for r in x for v in r).most_common(1)[0][0]
            Ws = [(x, y, v, write(kind, x, v, common(x)), common(x)) for x, y, v in vals]
            row["bare"] = is_bare(kind, vals[0][2]); row["pairs"] = kind == "object" and any(not (type(m[0]) is int) for _, _, v in vals for m in v)
            row[f"written {tag}"] = all(w is not None for *_, w, _ in Ws)
            row[f"exact {tag}"] = row[f"with_input {tag}"] = row[f"alone {tag}"] = False
            if not row[f"written {tag}"]: continue
            for form in ([None] if kind != "objects" else FORMS + ["colour"]):
                dec = [read(kind, w, e, form, L, is_bare(kind, v)) for _, _, v, w, e in Ws]
                row[f"exact {tag}"] |= all(d == v for d, (_, _, v, _, _) in zip(dec, Ws))
                row[f"with_input {tag}"] |= all(d is not None and j.run(back, x, d, seconds=2) == y for d, (x, y, *_ ) in zip(dec, Ws))
                if not own or kind in ("grid", "cells", "place"):
                    row[f"alone {tag}"] |= all(d is not None and j.run(back, w, d, seconds=2) == y for d, (x, y, v, w, e) in zip(dec, Ws))
            if kind == "grid": row["legal"] = all(j.legal(v) for _, _, v in vals)
        out.append(row)
    return out


if __name__ == "__main__":
    folder = D / "given"
    tasks = sorted({c["task"] for c in json.loads((folder / "parts.json").read_text())["cuts"]})
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 14, j.start, (folder, j.RE_ARC, None)) as p:
        rows = [r for part in p.imap_unordered(job, tasks, chunksize=2) for r in part]
    json.dump(rows, open(D / "cuts_read.json", "w")); print(len(rows))
