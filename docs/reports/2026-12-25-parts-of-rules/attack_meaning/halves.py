"""(1) In the 284 real tasks that come apart: how long is the half that two tasks share, how long is the half that stays private, and is the shared half one that the run practises (at most 8 lines)?
(2) In the made joinings: how often are the true marks simply 'the cells that change' (so that 'what stands between' is answered without any rule)?   halves.py <design folder> <processes>"""
import collections, pickle, random, statistics as st, sys, time
sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
from multiprocessing import Pool
import joined_tasks as j, matrix as m, across as a, pure as pu
from cuts_read import D
def changed(x, y): return tuple(tuple(p if p != q else -1 for p, q in zip(r, s)) for r, s in zip(x, y)) if len(x) == len(y) and len(x[0]) == len(y[0]) else None
def ground(x): c = collections.Counter(v for r in x for v in r).most_common(1)[0][0]; return tuple(tuple(v if v != c else -1 for v in r) for r in x)
def look(k):
    L = j.MAKER.language; f, b = FR[k[0]], AC[k[1]]; rng = random.Random(f"look {k}"); n = same = size = gr = cover = one = 0
    for t in rng.sample(TASKS, 8):
        for i, x in m.grids_of(t, f"look {k}", 1):
            w = m.drawing(f["kind"], x, j.run(L.part(f["task"], f["value"]), x, seconds=0.3))
            if w is None or w == x or all(q == -1 for r in w for q in r): continue
            y = a.act(L, b, x, w)
            if not j.legal(y) or y == x or y == w: continue
            n += 1; c = changed(x, y); size += c is not None; same += c == w; gr += w == ground(x)
    return k, n, size, same, gr
if __name__ == "__main__":
    t0 = time.time(); j.start(D, j.RE_ARC, None); L = j.MAKER.language; K = pickle.load(open(D / "matrix.pkl", "rb")); J = pickle.load(open(D / "pure.pkl", "rb"))["joinings"]; N = [r for r in pickle.load(open(D / "natural.pkl", "rb")) if r[2] == "choice"]; kind = {(c["task"], c["value"]): c for c in j.MAKER.cuts}
    FR = {f["front"]: f for f in K["fronts"]}; AC = {b["back"]: b for b in pickle.load(open(D / "across.pkl", "rb"))["acts"]}; TASKS = sorted(t for t in {c["task"] for c in j.MAKER.cuts} if j.MAKER.split[t] == "known"); pick = random.Random("look").sample(J, 1500)
    with Pool(int(sys.argv[2]), j.start, (D, j.RE_ARC, None)) as p: Q = p.map(pu.pure, [kind[r[0], r[1]] for r in N], chunksize=8); O = p.map(look, pick, chunksize=4)
    ok = [r for r, q in zip(N, Q) if q[2] > 0 and q[2] == q[3]]; F, B = collections.defaultdict(set), collections.defaultdict(set)
    for r in ok:
        if r[3] is not None: F[r[3]].add(r[0])
        if r[4] is not None: B[r[4]].add(r[0])
    short = lambda r, *w: sum(bool(l.strip()) for l in L.text(r[0], *w).split("\n")); tb, tf = max(B, key=lambda k: len(B[k])), max(F, key=lambda k: len(F[k]))
    print("tasks that come apart", len({r[0] for r in ok}), round(time.time() - t0), "s")
    for name, G, i, t in (("choice", F, 3, tf), ("act", B, 4, tb)):
        best = {}
        for r in ok:
            if r[i] is None or r[i] == t or len(G[r[i]]) < 2: continue
            c, b = short(r, r[1]), short(r, "RETURN", (r[1],)); s, p = (c, b) if name == "choice" else (b, c)
            if r[0] not in best or s / (s + p) > best[r[0]][0]: best[r[0]] = (s / (s + p), s, p)
        v = list(best.values()); print(f"tasks sharing a {name}", len(v), "| best cut for the claim: lines in the shared half, median", st.median(x[1] for x in v), "private half", st.median(x[2] for x in v), "| shared half holds more than half of the lines in", sum(x[0] > .5 for x in v), "| shared half of at most 8 lines (practised)", sum(x[1] <= 8 for x in v), "| private half longer than 4 lines", sum(x[2] > 4 for x in v))
    import re
    P = [r for r in ok if (q := L.text(r[0], "RETURN", (r[1],))) and len([l for l in q.split("\n") if l.strip()]) <= 2 and re.search(r"\bfill\(I, [A-Z]+, v0\)", q)]
    d = {}; [d.__setitem__(r[0], short(r, r[1])) for r in P]; print("tasks ending in 'paint what was chosen in one fixed colour'", len(d), "| lines of the choice in front of it: median", st.median(d.values()), "sorted", sorted(d.values()), "| that choice is shared with another task", sum(any(r[3] is not None and len(F[r[3]]) > 1 for r in P if r[0] == t) for t in d))
    O = [o for o in O if o[1] >= 3]; n, size, same, gr = (sum(o[i] for o in O) for i in (1, 2, 3, 4)); print("made joinings looked at", len(O), "pairs", n, "| picture and answer of one size", size, "| true marks are exactly the cells that change", same, f"= {100 * same / n:.0f}% of all, {100 * same / size:.0f}% of those of one size", "| true marks are exactly everything that is not ground", gr, f"{100 * gr / n:.0f}%", "| joinings where they are the changed cells on every pair", sum(o[3] == o[1] for o in O), round(time.time() - t0), "s")
