"""Training turns every question and exchanges its colours anew. Which kept-back joinings, choices and acts of DESIGN.md are then a practised one seen in another view?
A part p is the view-twin of q when there is one view V (one of 8 turns, none or one exchange of two colours) with  p(x) = V^-1 q(V x)  on all of 60 probe pictures (at least 15 with an answer).
view_twins.py <design folder> <processes> <out.pkl>"""
import collections, hashlib, itertools, pickle, random, sys, time
sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
from multiprocessing import Pool
import joined_tasks as j, matrix as m, across as a, twins as tw
from cuts_read import D
TURNS = range(8)
def turn(g, w):                                                              # w: bit 2 = transpose, then w & 3 quarter turns
    if g is None: return None
    if w & 4: g = tuple(zip(*g))
    for _ in range(w & 3): g = tuple(zip(*g[::-1]))
    return tuple(tuple(r) for r in g)
def back(g, w):
    if g is None: return None
    for _ in range((4 - (w & 3)) % 4): g = tuple(zip(*g[::-1]))
    if w & 4: g = tuple(zip(*g))
    return tuple(tuple(r) for r in g)
def swap(g, s): return g if g is None or s is None else tuple(tuple(s[1] if c == s[0] else s[0] if c == s[1] else c for c in r) for r in g)
SWAPS = [None] + list(itertools.combinations(range(10), 2)); VIEWS = [(w, s) for s in SWAPS for w in TURNS]
def key(out): return None if sum(o is not None for o in out) < 15 else hashlib.md5(repr(out).encode()).hexdigest()
def go(q):
    side, p, s = q; L = j.MAKER.language; res = []
    for w in TURNS:
        out = []
        for x, d in PROBE:
            vx, vd = turn(swap(x, s), w), turn(swap(d, s), w)
            if side == "choice": o = m.drawing(p["kind"], vx, j.run(L.part(p["task"], p["value"]), vx, seconds=0.5))
            else: o = a.act(L, p, vx, vd, 0.5)
            out.append(swap(back(o, w), s) if o is not None else None)
        res.append(((w, s), key(tuple(out))))
    return side, p["front" if side == "choice" else "back"], res
if __name__ == "__main__":
    t0 = time.time(); j.start(D, j.RE_ARC, None); K = pickle.load(open(D / "matrix.pkl", "rb")); P = pickle.load(open(D / "pure.pkl", "rb")); J = P["joinings"]; a.K = K
    AC = {b["back"]: b for b in pickle.load(open(D / "across.pkl", "rb"))["acts"]}; FR = {f["front"]: f for f in K["fronts"]}; fs, bs = sorted({k[0] for k in J}), sorted({k[1] for k in J}); print("joinings", len(J), "choices", len(fs), "acts", len(bs))
    PROBE = [p for p in a.probes(150) if len(p[0]) * len(p[0][0]) <= 150][:60]; print("probes", len(PROBE))
    jobs = [("choice", FR[f], s) for f in fs for s in SWAPS] + [("act", AC[b], s) for b in bs for s in SWAPS]
    with Pool(int(sys.argv[2]), j.start, (D, j.RE_ARC, None)) as p: R = p.map(go, jobs, chunksize=4)
    of = dict(choice=collections.defaultdict(dict), act=collections.defaultdict(dict))
    for side, name, res in R:
        for v, k in res: of[side][name][v] = k
    pickle.dump(dict(of={s: dict(v) for s, v in of.items()}, J=J), open(sys.argv[3], "wb")); print(round(time.time() - t0), "s")
