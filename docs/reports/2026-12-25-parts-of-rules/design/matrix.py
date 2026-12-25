"""Every front of the outside library with every back of the same kind (cells, object, objects, grid): is it a usable task, and can the second step do its work from what is WRITTEN DOWN?
A choice (cells, object, objects) is written as the chosen cells in their own colours on empty ground, the cells that fall off the grid cut away; the second step sees the current picture and that drawing.
A picture (grid) is written as it is and the second step sees it ALONE.
Dropped before joining, each counted: fronts that depend on the size of the grid alone, choices made on a turned or cut grid, fronts/backs that do the same as another one on common grids (merged).
matrix.py <processes>  ->  made/matrix.pkl"""
import collections, json, pickle, random, re, sys, time
from multiprocessing import Pool
import joined_tasks as j
from cuts_read import D, write, read, FORMS, is_bare
from second import clip
KINDS = ("cells", "object", "objects", "grid"); MOST, PAIRS, TRY = 300, 16, 40
TURN = re.compile(r"\b(dmirror|cmirror|hmirror|vmirror|rot90|rot180|rot270|tophalf|bottomhalf|lefthalf|righthalf|trim|crop|subgrid|downscale|upscale|compress)\b")
blank = lambda x: tuple(tuple(0 for _ in r) for r in x)

def drawing(kind, x, v):
    """what is written down, -1 = empty; None when it cannot be written"""
    if v is None: return None
    if kind == "grid": return v if j.legal(v) else None
    v = clip(kind, x, v)
    if not v: return None
    if kind == "cells": return tuple(tuple(x[r][c] if (r, c) in v else -1 for c in range(len(x[0]))) for r in range(len(x)))
    return write(kind, x, v, -1)

def grids_of(task, name, many=TRY):
    I = j.MAKER.inputs; rng = random.Random(f"{task} {name}"); out = []
    for i in rng.sample(range(I.many(task)), min(I.many(task), 4 * many)):
        x = I.grid(task, i)
        if len(x) * len(x[0]) <= MOST and len(x) > 1 and len(x[0]) > 1: out.append((i, x))
        if len(out) == many: break
    return out

def probes(kind): return [x for t in random.Random("probe " + kind).sample(sorted({c["task"] for c in j.MAKER.cuts}), 90) for _, x in grids_of(t, "probe", 1)][:60]

def about_front(c):
    L = j.MAKER.language; f = L.part(c["task"], c["value"]); kind = c["kind"]; own = [x for _, x in grids_of(c["task"], "own", 8)]
    vs = [j.run(f, x, seconds=1) for x in own]; ok = [(x, v) for x, v in zip(own, vs) if v is not None]
    size = kind != "grid" and len(ok) > 2 and all(j.run(f, blank(x), seconds=1) == v for x, v in ok)
    turned = kind != "grid" and bool(TURN.search(L.text(c["task"], c["value"])))
    ds = tuple(drawing(kind, x, j.run(f, x, seconds=0.5)) for x in probes(kind))
    return dict(c, size=size, turned=turned, sign=ds if sum(d is not None for d in ds) >= 8 else None)

def back_with(kind, L, back, x, w, v):
    """the output that the back gives from what is written down (the reading form that is right is looked for, as the network may)"""
    if kind == "grid": return [j.run(back, w, w, seconds=1)]
    if kind == "cells": return [j.run(back, x, clip(kind, x, v), seconds=1)]
    return [j.run(back, x, d, seconds=1) for f in (FORMS + ["colour"] if kind == "objects" else [None]) if (d := read(kind, w, -1, f, L, is_bare(kind, v))) is not None]

def pairing(a):
    b, c = a; M = j.MAKER; L = M.language; kind = b["kind"]; name = f"{b['front']} {c['back']}"
    front, back = L.part(b["task"], b["value"]), L.part(c["task"], "RETURN", (c["value"],)); settled = M.settled(b, c); why = ""
    tasks = sorted({b["task"], c["task"]}); random.Random(name).shuffle(tasks)
    for t in tasks:
        rows = []; tried = 0; bad = collections.Counter()
        for i, x in grids_of(t, name):
            tried += 1
            if tried > 8 and len(rows) < 2: break
            v = j.run(front, x, seconds=0.25); y = None if v is None else j.run(back, x, v, seconds=0.25)
            if not j.legal(y): bad["no grid"] += 1; continue
            if len(y) * len(y[0]) > MOST: bad["large"] += 1; continue
            if y == x: bad["input comes back"] += 1; continue
            if not settled(x, y): bad["not settled"] += 1; continue
            w = drawing(kind, x, v)
            if w is None: bad["cannot be written"] += 1; continue
            if w == x or w == y or all(q == -1 for r in w for q in r): bad["says nothing"] += 1; continue
            if y not in back_with(kind, L, back, x, w, v): bad["not enough"] += 1; continue
            rows.append((i, x, w, y))
            if len(rows) == PAIRS: break
        need = ("few" if len(rows) < 10 else "")
        if not need:
            pairs = [(x, y) for _, x, _, y in rows]; n = len(rows)
            whole = [M.whole(p) for p in tasks]
            need = j.why_not(pairs, [(lambda k, g=g: j.run(g, pairs[k][0], seconds=0.25)) for g in whole])
            if not need and len({w for *_, w, _ in rows}) < n // 2: need = "few different drawings"
        if not need: return b["front"], c["back"], t, rows, ""
        why = need if need != "few" else (bad.most_common(1)[0][0] if bad else "few")
    return b["front"], c["back"], None, None, why

if __name__ == "__main__":
    t0 = time.time(); T = json.load(open(D / "parts.json")); C = T["cuts"]; lib = {}
    for side in j.SIDES:
        lib[side] = {}
        for i in T["library"][side]:
            if C[i]["kind"] in KINDS: lib[side].setdefault(C[i][side], []).append(C[i])
    with Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, None)) as p:
        F = p.map(about_front, [v[0] for v in lib["front"].values()], chunksize=2); told = collections.Counter(); keep = {}; seen = {}; same = {}
        for f in F:
            told["fronts", f["kind"]] += 1
            if f["size"]: told["size only", f["kind"]] += 1; continue
            if f["turned"]: told["turned or cut", f["kind"]] += 1; continue
            key = (f["kind"], f.pop("sign")) if f["sign"] else (f["front"],)
            if key in seen: told["same as another", f["kind"]] += 1; same[f["front"]] = seen[key]; continue
            seen[key] = f["front"]; keep[f["front"]] = f
        fronts = list(keep.values()); [f.pop("sign", None) for f in fronts]; backs = [v[0] for v in lib["back"].values()]
        for b in backs: told["backs", b["kind"]] += 1
        jobs = [(f, b) for f in fronts for b in backs if f["kind"] == b["kind"]]; print(dict(told), "joinings to try", len(jobs), round(time.time() - t0), "s", flush=True)
        R = []
        for n, r in enumerate(p.imap_unordered(pairing, jobs, chunksize=8)):
            R.append(r)
            if n % 2000 == 0: print(n, sum(q[2] is not None for q in R), round(time.time() - t0), "s", flush=True)
    pickle.dump(dict(fronts=fronts, backs=backs, same=same, told=dict(told), results=R, programs={s: {k: sorted({c["task"] for c in v}) for k, v in lib[s].items()} for s in lib}), open(D / "matrix.pkl", "wb"))
    kind = {f["front"]: f["kind"] for f in fronts}
    for k in KINDS:
        q = [r for r in R if kind[r[0]] == k]; good = [r for r in q if r[2]]; pf, pb = collections.Counter(r[0] for r in good), collections.Counter(r[1] for r in good)
        print(k, "tried", len(q), "usable", len(good), "fronts", len(pf), "backs", len(pb), "partners median", sorted(pf.values())[len(pf) // 2] if pf else 0, sorted(pb.values())[len(pb) // 2] if pb else 0, collections.Counter(r[4] for r in q if not r[2]).most_common(6))
    print("all usable", sum(r[2] is not None for r in R), round(time.time() - t0), "s")
