"""Counted. (1) strict sharing: a half counts as shared only if the same half taken from ANOTHER task's program also does this task's job on 12 of this task's own RE-ARC pictures (the probes call acts equal that do nothing on them).
(2) reach: which of the 400 training tasks are written, right on 12 of 12 own RE-ARC pairs, by a choice and an act that are both in arm A (and by any two practised halves), when 'colour c' may be any colour?   reach.py <processes>"""
import collections, json, pickle, random, sys
sys.dont_write_bytecode = True; Q = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts"
sys.path[:0] = [Q + "/plan", Q + "/design", "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src"]
from multiprocessing import Pool
import numpy as np
import joined_tasks as j, matrix as m, across as a
from cuts_read import D
C = json.load(open("made/count.json")); ROWS = C["rows"]; T = json.load(open(Q + "/plan/made/parts_test.json")); PT = T["parts"]
kind = None
def own(task, n=12, most=400):
    I = j.MAKER.inputs; r = random.Random(f"own {task}"); out = []
    for i in r.sample(range(I.many(task)), min(I.many(task), 200)):
        x = I.grid(task, i)
        if len(x) * len(x[0]) <= most: out.append((x, I.grid(task, i, 1)))
        if len(out) == n: break
    return out
def marks(task, value, kd, x):
    try: w = m.drawing(kd, x, j.run(j.MAKER.language.part(task, value), x, seconds=0.5))
    except Exception: return None
    return w
def do(task, value, kd, x, w):
    try: y = j.run(j.MAKER.language.part(task, "RETURN", (value,)), x, a.value(kd, w), seconds=0.5)
    except Exception: return None
    return y if j.legal(y) else None
def strict(i):
    r = ROWS[i]; k = KIND[r["task"], r["value"]]; ps = own(r["task"]); got = {}
    if len(ps) < 5: return i, None, None
    for side, key in (("front", "ft"), ("back", "bt")):
        if r[key] < 2: got[side] = []; continue
        good = []
        for o in {(q["task"], q["value"]) for q in ROWS if q[side] == r[side] and q["task"] != r["task"]}:
            ko = KIND[o]
            if o[0] in good: continue
            ok = True
            for x, y in ps:
                w = marks(r["task"], r["value"], k, x)
                if side == "front": ok = w is not None and marks(*o, ko, x) == w
                else: ok = w is not None and do(*o, ko, x, w) == y
                if not ok: break
            if ok: good.append(o[0])
        got[side] = good
    return i, got["front"], got["back"]
def colours(g): return g
def halves(which):
    """(name, text id, function) of the choices and the acts of a set; 'cells of colour c', 'fill with c', 'fill the empty with c' for all ten colours"""
    cs = [("part", i) for i in which["choice"]] + [("cells of", c) for c in range(10)]; bs = [("part", i) for i in which["act"]] + [("fill", c) for c in range(10)] + [("underfill", c) for c in range(10)]
    return cs, bs
def ch(n, x):
    if n[0] == "cells of": w = tuple(tuple(v if v == n[1] else -1 for v in r) for r in x); return None if all(q == -1 for r in w for q in r) else w
    p = PT["choice"][n[1]]; return marks(p["task"], p["value"], p["kind"], x)
def ac(n, x, w):
    if n[0] == "fill": return tuple(tuple(n[1] if q != -1 else v for v, q in zip(r, s)) for r, s in zip(x, w))
    if n[0] == "underfill":
        g = collections.Counter(v for r in x for v in r).most_common(1)[0][0]; return tuple(tuple(n[1] if q != -1 and v == g else v for v, q in zip(r, s)) for r, s in zip(x, w))
    p = PT["act"][n[1]]; return do(p["task"], p["value"], p["kind"], x, w)
def reach(q):
    task, which = q; ps = own(task); cs, bs = halves(SETS[which]); left = None
    if len(ps) < 5: return task, which, None
    for x, y in ps:
        by = collections.defaultdict(list)
        for c in (cs if left is None else {c for c, _ in left}):
            w = ch(c, x)
            if w is not None: by[w].append(c)
        now = set()
        for w, v in by.items():
            for b in bs:
                need = [c for c in v if left is None or (c, b) in left]
                if need and ac(b, x, w) == y: now |= {(c, b) for c in need}
        left = now
        if not left: break
    return task, which, sorted(map(str, left))
def setup(*q):
    global KIND, SETS
    j.start(*q); KIND = {(c["task"], c["value"]): c["kind"] for c in j.MAKER.cuts}; ok = lambda s, i, p: not p.get("size only")  # noqa: E731
    SETS = {"A": {s: [i for i, p in enumerate(PT[s]) if len(p["tasks"]) > 1] for s in PT}, "all": {s: list(range(len(PT[s]))) for s in PT}}
if __name__ == "__main__":
    setup(D, j.RE_ARC, None); tasks = sorted(j.MAKER.split)
    with Pool(int(sys.argv[1]), setup, (D, j.RE_ARC, None)) as p:
        X = p.map(strict, [i for i, r in enumerate(ROWS) if r["ft"] > 1 or r["bt"] > 1], chunksize=2); print("strict done", flush=True)
        Y = p.map(reach, [(t, w) for w in SETS for t in tasks], chunksize=1)
    json.dump(dict(strict=X, reach=Y), open("made/reach.json", "w")); print("too few small pictures", sum(v is None for _, w, v in Y if w == "A")); [print(w, "tasks written by two halves of the set", sum(bool(v) for _, k, v in Y if k == w)) for w in ("A", "all")]
