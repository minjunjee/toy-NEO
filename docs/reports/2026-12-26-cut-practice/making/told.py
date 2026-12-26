"""The repair of 26 December, before the start: only grids on which the text of a piece leaves no choice open (ties.py), and what is needed to refuse a question with a second reading. The list stays as final_list.py made it, but a
practised piece with fewer than LEAST told grids is taken off ("off" in cut_list.json). Reads what make_pieces.py and final_list.py wrote (kept as pieces_first.npz, cut_list_first.json) and writes pieces.npz and cut_list.json anew.
table, steady, at, shape, cells: as in make_pieces.py, for the practised and the kept-back pieces only; steady now also asks ties.told.
readings<n> (grids of piece n, readings): what else the pairs of piece n could mean to a network that sees everything from any side and in any colours: every practised piece, itself among them, from all eight sides, as it is or with one of
the colours it names replaced. On the same grid: 1 the same answer, 0 another one, 2 none. Kept are the readings that on 200 grids agree at least once and differ at least once."""
from places import *
import collections, json, multiprocessing, random, shutil, time
import numpy as np
from bank import mark
from cut import recolour, run, tup
from ties import named, told
MOST, LEAST = 2000, 400
with np.load(MADE / "pieces.npz") as f: first = "chosen" in f.files          # what make_pieces.py wrote, not yet this script
if first: shutil.copy(MADE / "pieces.npz", MADE / "pieces_first.npz"); shutil.copy(MADE / "cut_list.json", MADE / "cut_list_first.json")
with np.load(MADE / "pieces_first.npz") as f: OLD = {k: f[k] for k in f.files}
L = json.loads((MADE / "cut_list_first.json").read_text()); S = [str(s) for s in OLD["source"]]; USED = sorted(L["pieces"] + L["held"])
with np.load(SRC / "bank_pool.npz") as f: _b = {k: f[k] for k in f.files}
G = [tup(c.reshape(s).tolist()) for s, c in zip(_b["shape"], np.split(_b["cells"], np.cumsum(_b["shape"].prod(1))[:-1]))]; TASK = [str(t) for t in _b["task"]]
def side(g, k): a = np.rot90(np.array(g, np.int8), k % 4); return tup((a[:, ::-1] if k >= 4 else a).tolist())
def back(g, k): a = np.array(g, np.int8); a = a[:, ::-1] if k >= 4 else a; return tup(np.rot90(a, -(k % 4)).tolist())
def readings(s):
    """(side, colours): all eight sides, each with no colour or one named colour exchanged for another"""
    out = []
    for c in named(s):
        for z in range(10):
            to = list(range(10)); to[c], to[z] = z, c
            if z != c and to not in out: out.append(to)
    return [(k, to) for k in range(8) for to in [list(range(10))] + out if (k, to) != (0, list(range(10)))]
def read(s, g, k, to):
    away = {v: c for c, v in enumerate(to)}; y = run(s, recolour(back(g, k), away), .3); return None if y is None else recolour(side(y, k), dict(enumerate(to)))
def job(a):
    n, part = a; s = S[n]; out = []; slow = 0
    for i in part:
        t = time.time(); y = run(s, G[i], .3) if slow <= 25 else None; slow += time.time() - t > .2
        out.append((i, 0, None) if y is None or len(y) * len(y[0]) > 400 else (i, mark(np.array(y, np.int8)), y if y != G[i] and told(s, G[i], y) else None))
    return n, out
def again(a):
    """a: (n, first, [(piece, side, colours)], [(grid, answer of n)])"""
    n, first, rs, part = a; code = lambda z, y: 2 if z is None else int(z == y)  # noqa: E731
    return n, first, [(i, [code(read(S[m], G[i], k, to), y) for m, k, to in rs]) for i, y in part]
if __name__ == "__main__":
    t0 = time.time(); table, steady, keep = np.zeros_like(OLD["table"]), np.zeros_like(OLD["steady"]), collections.defaultdict(dict)
    with multiprocessing.Pool(90) as p:
        for n, out in p.imap_unordered(job, [(n, list(range(a, min(len(G), a + 200)))) for n in USED for a in range(0, len(G), 200)]):
            for i, m, y in out:
                table[i, n] = m
                if y is not None: keep[n][i] = y
        print("told grids found", {n: len(keep[n]) for n in USED}, round(time.time() - t0), "s", flush=True)
        for n in USED:                                                          # at most MOST grids a piece, one task after the other, as in make_pieces.py
            by, got = collections.defaultdict(list), []
            for i in sorted(keep[n]): by[TASK[i]].append(i)
            for v in by.values(): random.Random(n).shuffle(v)
            while len(got) < MOST and any(by.values()):
                for v in by.values():
                    if v and len(got) < MOST: got.append(v.pop())
            steady[got, n] = True
        off = [n for n in L["pieces"] if steady[:, n].sum() < LEAST]; print("fewer than", LEAST, "told grids, taken off:", {n: int(steady[:, n].sum()) for n in off}); steady[:, off] = False; table[:, off] = 0
        L["pieces"] = [n for n in L["pieces"] if n not in off]; L["off"] = off; more = {}; grid = {n: np.flatnonzero(steady[:, n]).tolist() for n in USED}
        few = {n: random.Random(n).sample(grid[n], min(200, len(grid[n]))) for n in L["pieces"]}; every = [(m, k, to) for m in L["pieces"] for k, to in [(0, list(range(10)))] + readings(S[m])]; of = {n: [r for r in every if r != (n, 0, list(range(10)))] for n in L["pieces"]}
        def ask(rs, grids, wide, deep):
            """code[n]: (grids of n, readings of n)"""
            code = {n: np.full((len(grids[n]), len(rs[n])), 2, np.uint8) for n in L["pieces"]}; at = {n: {i: x for x, i in enumerate(grids[n])} for n in L["pieces"]}
            jobs = [(n, f, rs[n][f:f + wide], [(i, keep[n][i]) for i in grids[n][a:a + deep]]) for n in L["pieces"] for f in range(0, len(rs[n]), wide) for a in range(0, len(grids[n]), deep)]; random.Random(0).shuffle(jobs)
            for n, f, v in p.imap_unordered(again, jobs, chunksize=2):
                for i, c in v: code[n][at[n][i], f:f + len(c)] = c
            return code
        code = ask(of, few, 60, 10); rs = {n: [r for r, c in zip(of[n], code[n].T) if (c == 0).any() and (c == 1).any()] for n in L["pieces"]}
        print("readings asked of a piece", len(every) - 1, "| kept (all, of the piece itself)", {n: (len(v), sum(m == n for m, _, _ in v)) for n, v in rs.items()}, round(time.time() - t0), "s", flush=True)
        code = ask(rs, grid, 30, 25)
    where = [(i, n) for n in range(len(S)) for i in (grid[n] if n in grid else ())]; made = [np.array(keep[n][i], np.int8) for i, n in where]
    np.savez_compressed(MADE / "pieces.npz", table=table, steady=steady, at=np.array(where, np.int32), shape=np.array([y.shape for y in made], np.int16), cells=np.concatenate([y.ravel() for y in made]), source=OLD["source"], home=OLD["home"], **{f"readings{n}": c for n, c in code.items()})
    json.dump(L, open(MADE / "cut_list.json", "w")); few = sorted((len(grid[n]), len({TASK[i] for i in grid[n]}), n) for n in L["pieces"] + L["held"])
    print(len(L["pieces"]), "pieces practised, fewest (grids, tasks, piece):", few[:8], "|", round(time.time() - t0), "s |", round(os.path.getsize(MADE / "pieces.npz") / 2 ** 20, 1), "MB")
    # the judge's conditions once more, on the new grids: a practised piece does the same on at most .35 of a kept-back one's grids; a kept-back one takes at most .2 of a practised one's
    T, Y = table, steady; same = lambda y, w, cols: float((T[np.ix_(w, cols)] == y[w][:, None]).any(1).mean())  # noqa: E731
    print("kept back, share where a practised piece does the same:", {n: round(same(T[:, n], np.flatnonzero(Y[:, n]), L["pieces"]), 2) for n in L["held"]}, "| practised, the largest share where a kept-back one does:", sorted(((round(same(T[:, n], np.flatnonzero(Y[:, n]), L["held"]), 2), n) for n in L["pieces"]), reverse=True)[:5])
