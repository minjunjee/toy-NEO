"""My own cut of all 400 programs: which come apart into a choice (marks in the picture's own colours) and an act that is enough from (picture, marks), right on 12 of 12 own RE-ARC pairs.   recount1.py <processes>  -> out/cuts.json"""
import random, sys, json, collections
from multiprocessing import Pool
import mine as M
def own(t, n=12, most=400):
    p = [q for q in M.pictures(t) if len(q[0]) * len(q[0][0]) <= most]; random.Random("mine " + t).shuffle(p); return p[:n]
def job(t):
    ps = own(t); out = []
    if len(ps) < 5: return t, len(ps), out
    L, ret = M.PROG[t]
    for v, *_ in L:
        if v == ret: continue
        f, b, fl, bl = M.cut(t, v); ks = {M.kind(M.run(f, x, sec=1)) for x, _ in ps[:4]} - {None}
        if len(ks) != 1: continue
        k = ks.pop(); ways = [(True, True), (True, False), (False, True), (False, False)] if k == "objects" else [(True, True)]; ok = list(ways)
        for x, y in ps:
            w = M.marks(x, M.run(f, x, sec=1), k)
            if w is None or w == y: ok = []; break
            ok = [q for q in ok if M.run(b, x, M.value(w, k, *q), sec=1) == y]
            if not ok: break
        if not ok: continue
        if all(M.run(f, tuple(tuple(0 for _ in r) for r in x), sec=1) == M.run(f, x, sec=1) for x, _ in ps[:6]): continue        # chosen from the size of the grid alone
        out.append(dict(task=t, var=v, kind=k, way=list(ok[0]), fl=fl, bl=bl))
    return t, len(ps), out
if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as p: R = p.map(job, sorted(M.PROG), chunksize=1)
    rows = [r for _, _, v in R for r in v]; json.dump(rows, open("out/cuts.json", "w")); print("tasks", len(R), "with fewer than 5 small pairs", [t for t, n, _ in R if n < 5], "cuts", len(rows), "tasks that come apart", len({r["task"] for r in rows}))
    a = json.load(open("../made/count.json"))["rows"]; A, B = {r["task"] for r in a}, {r["task"] for r in rows}; print("colleague:", len(A), "both", len(A & B), "only theirs", sorted(A - B), "only mine", sorted(B - A))
