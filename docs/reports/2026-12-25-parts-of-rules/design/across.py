"""When a choice is handed on as a DRAWING it has no type: every act that needs only (picture, drawing) can follow every choice, whether the hand-written program had it as cells, as one object or as several.
Counts the joinings of choices and acts of ANY of the three kinds, acts read from the drawing alone, inputs from the two programs or from programs that hold neither part; acts that do the same on 200 probes are merged.
across.py <processes>"""
import collections, pickle, random, sys, time
from multiprocessing import Pool
import joined_tasks as j, matrix as m
from cuts_read import D, read, FORMS
PAIRS, KINDS = 16, ("cells", "object", "objects")
def value(kind, w, form=FORMS[0]):
    if kind == "cells": return frozenset((r, c) for r, q in enumerate(w) for c, v in enumerate(q) if v != -1)
    if kind == "object": return frozenset((v, (r, c)) for r, q in enumerate(w) for c, v in enumerate(q) if v != -1)
    return read("objects", w, -1, form, j.MAKER.language)
def act(L, b, x, w, sec=0.25): return j.run(L.part(b["task"], "RETURN", (b["value"],)), x, value(b["kind"], w), seconds=sec)
def probes(n=200):
    rng = random.Random("probes"); out = []; tasks = sorted({c["task"] for c in j.MAKER.cuts}); fr = [f for f in K["fronts"] if f["kind"] != "grid"]
    while len(out) < n:
        f, t = rng.choice(fr), rng.choice(tasks); g = m.grids_of(t, "probe across", 1)
        if not g or len(g[0][1]) * len(g[0][1][0]) > 200: continue
        x = g[0][1]; w = m.drawing(f["kind"], x, j.run(j.MAKER.language.part(f["task"], f["value"]), x, seconds=0.3))
        if w and w != x and any(q != -1 for r in w for q in r): out.append((x, w))
    return out
def sign(b): return tuple(act(j.MAKER.language, b, x, w) for x, w in PROBE)
def pairing(a):
    f, b = a; M = j.MAKER; L = M.language; name = f"{f['front']} {b['back']} across"; front = L.part(f["task"], f["value"]); rng = random.Random(name); res = {}
    parents = [f["task"], b["task"]]; hold = set(K["programs"]["front"].get(f["front"], [])) | set(K["programs"]["back"].get(b["back"], [])) | set(parents)
    for where, tasks in (("own inputs", parents), ("inputs of others", rng.sample([t for t in TASKS if t not in hold], 6))):
        ok = False
        for t in tasks:
            rows = []; tried = 0
            for i, x in m.grids_of(t, name):
                tried += 1
                if tried > 8 and len(rows) < 2: break
                v = j.run(front, x, seconds=0.25); w = m.drawing(f["kind"], x, v)
                if w is None or w == x or all(q == -1 for r in w for q in r): continue
                y = act(L, b, x, w)
                if not j.legal(y) or len(y) * len(y[0]) > m.MOST or y == x or y == w or act(M.backwards, b, x, w) != y: continue
                rows.append((x, w, y))
                if len(rows) == PAIRS: break
            if len(rows) >= 10 and len({w for _, w, _ in rows}) >= len(rows) // 2 and not j.why_not([(x, y) for x, _, y in rows], [(lambda k, g=M.whole(p): j.run(g, rows[k][0], seconds=0.25)) for p in parents]): ok = True; break
        res[where] = ok
    return f["front"], b["back"], res
if __name__ == "__main__":
    t0 = time.time(); K = pickle.load(open(D / "matrix.pkl", "rb")); j.start(D, j.RE_ARC, None); PROBE = probes(); TASKS = sorted(t for t in {c["task"] for c in j.MAKER.cuts} if j.MAKER.split[t] == "known")
    FR = [f for f in K["fronts"] if f["kind"] != "grid"]; BA = [b for b in K["backs"] if b["kind"] != "grid"]
    with Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, None)) as p:
        S = p.map(sign, BA, chunksize=2); g = collections.defaultdict(list)
        for b, s in zip(BA, S):
            if sum(y is not None for y in s) >= 40: g[s].append(b)
        acts = [v[0] for v in g.values()]; print("acts", len(BA), "work on 40 of 200 probes", sum(map(len, g.values())), "different", len(acts), "largest groups", [[(b["back"], b["kind"], b["task"]) for b in v] for v in sorted(g.values(), key=len, reverse=True)[:8] if len(v) > 1], round(time.time() - t0), "s", flush=True)
        R = p.map(pairing, [(f, b) for f in FR for b in acts], chunksize=8)
    for w in ("own inputs", "inputs of others", "either"):
        good = [r for r in R if (r[2]["own inputs"] or r[2]["inputs of others"] if w == "either" else r[2][w])]; pf, pb = collections.Counter(r[0] for r in good), collections.Counter(r[1] for r in good)
        print(w, "tried", len(R), "usable", len(good), "choices", len(pf), "acts", len(pb), "partners median", sorted(pf.values())[len(pf) // 2], sorted(pb.values())[len(pb) // 2])
    pickle.dump(dict(acts=acts, groups=[[b["back"] for b in v] for v in g.values()], results=R), open(D / "across.pkl", "wb")); print(round(time.time() - t0), "s")
