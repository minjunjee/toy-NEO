"""Does ONE operation of our bank (7,004; the 22 practised kinds) do a whole made task, or a front that is a grid? All ten pairs of the task."""
import collections, json, random, sys
from multiprocessing import Pool
sys.path.insert(0, "../../chain/vocabulary"); sys.path.insert(0, "../../chain/plan/tree/src")
import numpy as np
import joined_tasks as j
from cuts_read import D
import bank as B, kinds, ops
src = open("../../chain/plan/tree/src/bank_practice.py").read(); ns = {"_figure": "cells|*|figure"}; exec(src[src.index("\nKINDS = "):src.index("\nHELD_OUT")], ns); KINDS = set(ns["KINDS"])
OPS = B._OPS + [("turn", t) for t in range(1, 8) if ("turn", t) not in B._OPS]
A = lambda g: np.array(g, np.int8)


def job(a):
    name, pairs = a; pairs = sorted(((A(x), A(y)) for x, y in pairs), key=lambda p: p[0].size)
    v = ops.View(pairs[0][0]); left = [o for o in OPS if (g := B.result(v, o)) is not None and g.shape == pairs[0][1].shape and (g == pairs[0][1]).all()]
    for x, y in pairs[1:]:
        if not left: break
        v = ops.View(x); left = [o for o in left if (g := B.result(v, o)) is not None and g.shape == y.shape and (g == y).all()]
    return name, [list(map(str, o)) for o in left[:5]], any(kinds.general(o) in KINDS for o in left)


if __name__ == "__main__":
    small = lambda ps: [(x, y) for x, y in ps if len(x) * len(x[0]) <= 400 and len(y) * len(y[0]) <= 400]
    fam = j.families_of(sorted((D / "given/stream").glob("*[0-9].npz"))); jobs = []
    for i, (n, t) in enumerate(fam[: int(sys.argv[2])]):
        p = small(t[0])
        if len(p) >= 6: jobs.append((("task", i, n[0]["kind"]), p))
    j.start(D / "given", j.RE_ARC, None); M = j.MAKER
    for name, own in M.library["front"]["grid"].items():
        c = own[0]; f = M.language.part(c["task"], c["value"]); p = []
        for i in range(40):
            x = M.inputs.grid(c["task"], i); y = j.run(f, x)
            if j.legal(y) and len(x) * len(x[0]) <= 400 and len(y) * len(y[0]) <= 400: p.append((x, y))
            if len(p) == 10: break
        if len(p) >= 6: jobs.append((("front", name, M.language.text(c["task"], c["value"])), p))
    with Pool(int(sys.argv[1])) as p: R = list(p.imap_unordered(job, jobs))
    json.dump(R, open(D / "overlap.json", "w"))
    for w in ("task", "front"):
        q = [r for r in R if r[0][0] == w]; print(w, len(q), "one operation of the bank does it:", sum(bool(r[1]) for r in q), "| of the 22 practised kinds:", sum(r[2] for r in q))
    for r in [r for r in R if r[1]][:40]: print(r)
