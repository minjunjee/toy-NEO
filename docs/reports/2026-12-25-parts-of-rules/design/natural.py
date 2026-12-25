"""The 400 ARC training tasks themselves: how many come apart into a choice and an act (or a picture and an act) that are enough as written down, and how many of those halves occur in another training task that has another rule.
Halves are compared by what they do on common probes, not by their text or type. natural.py <processes>"""
import collections, pickle, random, re, sys, time
from multiprocessing import Pool
import joined_tasks as j, matrix as m, across as a
from cuts_read import D
GRIDS = None
def one(c):
    M = j.MAKER; L = M.language; k = c["kind"]; f, b = L.part(c["task"], c["value"]), dict(task=c["task"], value=c["value"], kind=k); back = L.part(c["task"], "RETURN", (c["value"],)); txt = L.text(c["task"], c["value"]); rows = right = 0; size = 0
    for i, x in m.grids_of(c["task"], "natural", 8)[:8]:
        v = j.run(f, x, seconds=1); y = M.inputs.grid(c["task"], i, 1); w = m.drawing(k, x, v); rows += 1
        if w is None or w == x or w == y or (k != "grid" and all(q == -1 for r in w for q in r)): continue
        got = [j.run(back, w, w, seconds=1)] if k == "grid" else [j.run(back, x, a.value(k, w, g), seconds=1) for g in (a.FORMS if k == "objects" else a.FORMS[:1])]
        right += y in got; size += k != "grid" and j.run(f, m.blank(x), seconds=1) == v
    if rows < 3 or right < rows: return None                                # not enough as written down on every one of up to 8 grids
    if k != "grid" and size == rows: return None                             # chosen from the size of the grid alone
    fs = tuple(m.drawing(k, x, j.run(f, x, seconds=0.5)) for x in GRIDS)
    bs = tuple(j.run(back, x, x, seconds=0.5) for x in GRIDS) if k == "grid" else tuple(a.act(L, b, x, w, 0.5) for x, w in a.PROBE)
    fine = lambda s: hash(s) if sum(q is not None for q in s) >= 15 else None  # noqa: E731
    return c["task"], c["value"], "grid" if k == "grid" else "choice", fine(fs), fine(bs), bool(m.TURN.search(txt))
if __name__ == "__main__":
    t0 = time.time(); a.K = pickle.load(open(D / "matrix.pkl", "rb")); j.start(D, j.RE_ARC, None); a.PROBE = a.probes()
    GRIDS = [x for t in random.Random("grids").sample(sorted({c["task"] for c in j.MAKER.cuts}), 150) for _, x in m.grids_of(t, "natural probe", 1)]; cuts = [c for c in j.MAKER.cuts if c["kind"] in m.KINDS]
    with Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, None)) as p: R = [r for r in p.map(one, cuts, chunksize=8) if r]
    print("cuts tried", len(cuts), "enough as written down", len(R), "tasks", len({r[0] for r in R}), {k: len({r[0] for r in R if r[2] == k}) for k in ("choice", "grid")}, round(time.time() - t0), "s")
    F, B = collections.defaultdict(set), collections.defaultdict(set)
    for r in R:
        if r[3] is not None: F[r[2], r[3]].add(r[0])
        if r[4] is not None: B[r[2], r[4]].add(r[0])
    for k in ("choice", "grid", "either"):
        q = [r for r in R if k in (r[2], "either")]; f = {r[0] for r in q if r[3] is not None and len(F[r[2], r[3]]) > 1}; b = {r[0] for r in q if r[4] is not None and len(B[r[2], r[4]]) > 1}; both = {r[0] for r in q if None not in r[3:5] and len(F[r[2], r[3]]) > 1 and len(B[r[2], r[4]]) > 1}
        print(k, "tasks", len({r[0] for r in q}), "first half in another task", len(f), "second half in another task", len(b), "both, same cut", len(both), sorted(both)[:60])
    print("largest groups of second halves", [(k[0], sorted(v)[:8], len(v)) for k, v in sorted(B.items(), key=lambda kv: -len(kv[1]))[:12]]); print("largest groups of first halves", [(k[0], sorted(v)[:5], len(v)) for k, v in sorted(F.items(), key=lambda kv: -len(kv[1]))[:12]])
    pickle.dump(R, open(D / "natural.pkl", "wb"))
