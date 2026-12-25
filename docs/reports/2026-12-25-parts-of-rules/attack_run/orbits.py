"""How many different concrete rules does one part become when colours are renamed and the picture is turned (as every question of the run does)?  The bank's 379 operations are counted that way, the design's 280 choices and 120 acts are not.
For every choice: g(x) = the marks. Turned: way^-1 g(way x). Colour c matters when renaming c <-> another colour changes the answer on a probe. variants = (different turned forms) x 10!/(10-k)!  (k colours that matter)"""
import sys, pickle, random, collections, math
sys.dont_write_bytecode = True; sys.path.insert(0, "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/design")
from multiprocessing import Pool
import joined_tasks as j, matrix as m, across as a
from cuts_read import D
def turn(g, w):
    g = [list(r) for r in g]
    if w & 4: g = [r[::-1] for r in g]
    for _ in range(w & 3): g = [list(r) for r in zip(*g[::-1])]
    return tuple(map(tuple, g))
def back(g, w):
    g = [list(r) for r in g]
    for _ in range((4 - (w & 3)) % 4): g = [list(r) for r in zip(*g[::-1])]
    if w & 4: g = [r[::-1] for r in g]
    return tuple(map(tuple, g))
def ren(g, p): return tuple(tuple(p.get(c, c) for c in r) for r in g)
def study(f, probes):
    """f(probe) -> grid or None; probe = tuple of grids that are turned and renamed together"""
    base = [f(x) for x in probes]; ok = [i for i, y in enumerate(base) if y is not None]
    if len(ok) < 10: return None
    ok = ok[:40]; forms = {}
    for w in range(8):
        s = []
        for i in ok:
            y = f(tuple(turn(g, w) for g in probes[i])); s.append(None if y is None else back(y, w))
        forms[w] = s
    # two ways are the same form if they agree wherever both give something, on at least 5 probes
    classes = []
    for w, s in forms.items():
        for c in classes:
            both = [(p, q) for p, q in zip(s, c) if p is not None and q is not None]
            if len(both) >= 5 and all(p == q for p, q in both): break
        else: classes.append(s)
    matter = 0
    for c in range(10):
        diff = n = 0
        for i in ok:
            cols = {q for g in probes[i] for r in g for q in r}
            for other in random.Random(i * 10 + c).sample([q for q in range(10) if q != c], 2):
                if c not in cols and other not in cols and base[i] is not None and not any(c in r or other in r for r in base[i]): continue
                p = {c: other, other: c}; y = f(tuple(ren(g, p) for g in probes[i])); n += 1; diff += y is None or ren(y, p) != base[i]
        # renaming c with `other` breaks the rule when c OR other matters: a colour matters when at least 60% of its renamings break it
        matter += n >= 5 and diff / n >= 0.5
    return len(classes), matter
def choice(f):
    L = j.MAKER.language; p = L.part(f["task"], f["value"])
    def g(x):
        try: return m.drawing(f["kind"], x[0], j.run(p, x[0], seconds=0.2))
        except Exception: return None
    return f["front"], study(g, [(x,) for x in XS])
def act(b):
    L = j.MAKER.language
    def g(x):
        try: y = a.act(L, b, x[0], x[1], 0.2); return y if j.legal(y) else None
        except Exception: return None
    return b["back"], study(g, a.PROBE)
if __name__ == "__main__":
    a.K = K = pickle.load(open(D / "matrix.pkl", "rb")); A = pickle.load(open(D / "across.pkl", "rb")); P = pickle.load(open(D / "pure.pkl", "rb")); j.start(D, j.RE_ARC, None); a.PROBE = a.probes(120)
    XS = [x for t in random.Random("orb").sample(sorted({c["task"] for c in j.MAKER.cuts}), 160) for _, x in m.grids_of(t, "orb", 1) if len(x) * len(x[0]) <= 150]
    FR = [f for f in K["fronts"] if f["front"] in P["good"]]; used = {k[1] for k in P["joinings"]}; AC = [b for b in A["acts"] if b["back"] in used]
    with Pool(24, j.start, (D, j.RE_ARC, None)) as p: F = p.map(choice, FR, chunksize=1); B = p.map(act, AC, chunksize=1)
    for name, R in (("choices", F), ("acts", B)):
        ok = [r[1] for r in R if r[1]]; v = [t * math.perm(10, k) for t, k in ok]; print(name, len(R), "looked at", len(ok), "| turned forms", sorted(collections.Counter(t for t, _ in ok).items()), "| colours that matter", sorted(collections.Counter(k for _, k in ok).items()), "| concrete rules in all, a part with two colours counted as 90:", sum(v), "at most one colour counted:", sum(t * (10 if k else 1) for t, k in ok), "| middle", sorted(v)[len(v) // 2])
    pickle.dump((F, B), open("out/orbits.pkl", "wb"))
