"""CPU. Hand-made tasks "choose, then act" on real BARC grids, one operation of the project's library each, for the exchange of ONE code between two tasks.  -> squares.pkl
which: host shows (A, d1), donor on other grids shows (B, d2); the first code of the donor goes into the host's program; wanted (B, d1) on the host's asked grid. wrong part: the first code of a task with a third choice C.
do:    the second code goes over; wanted (A, d2). wrong part: the second code of a task with a third deed.
Real choices only: on every one of the five grids the fixed rule marks some things and not all; the wanted answer differs from the host's own answer and from what the wrong part would give."""
import sys, os, pickle, random, collections, json, numpy as np
from multiprocessing import Pool
HERE = H = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, H); from rule import changed
M = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks/final/marks"; sys.path.insert(0, M); os.chdir(M)
from hand import *
def choice(s): return s.split("|", 1)[1] if s.startswith("o") else s
SEL = [o[1] for o in OPS if o[0] == "erase"]; REAL = [s for s in SEL if s.split("|")[-1] not in ("any", "figure", "=0")]
KIND = {}
for s in REAL:
    for d in [("erase",)] + [("paint", "self", "over", c) for c in range(1, 10)] + [("paint", w, "under", c) for w in ("holes", "out8", "ray:h:until", "ray:v:until") for c in (1, 2, 3, 4, 8)]:
        o = (d[0], s, *d[1:]);
        if o in NUMBER: KIND[NUMBER[o]] = (s, d)
def fam(k):
    """operation -> True where it is told by the four shown pairs, keeps the size and is a real choice on all five grids"""
    if len(FAM[k][1]) < 5 or max(np.array(g).size for g in FAM[k][1][:5]) > 196: return k, []
    out = []
    for o in KIND:
        if (TABLE[k][:5, o] == 0).any() or not told(k, o): continue
        good = True
        for g in range(5):
            x, y = np.array(FAM[k][1][g]), after(k, g, o)
            if y is None or np.array(y).shape != x.shape: good = False; break
            m = changed(x, y); fig = x != np.bincount(x.ravel(), minlength=10).argmax()
            if not m.any() or m.sum() == fig.sum(): good = False; break
        if good: out.append(o)
    return k, out
if __name__ == "__main__":
    print(len(KIND), "operations,", len({v[0] for v in KIND.values()}), "choices,", len({v[1] for v in KIND.values()}), "deeds")
    with Pool(22) as w: got = dict(w.map(fam, range(len(FAM)), chunksize=4))
    BACK = {v: k for k, v in KIND.items()}; at = collections.defaultdict(list); [at[o].append(k) for k, os_ in got.items() for o in os_]; print(sum(len(v) > 0 for v in got.values()), "families with a real choice,", sum(map(len, got.values())), "tasks"); r = random.Random(0); SQ = []; seen = set()
    hosts = [k for k, v in got.items() if v]; out4 = lambda k, o: json.dumps(after(k, 4, o))  # noqa: E731
    def donor(o_ok, not_k):
        for _ in range(60):
            o = r.choice(OPLIST)
            if o_ok(*KIND[o]) and at[o]: k = r.choice(at[o]);
            else: continue
            if k != not_k: return k, o
    OPLIST = [o for o in at if at[o]]
    for part in ("which", "do"):
        n = 0; tries = 0; count = collections.Counter()
        while n < 260 and tries < 60000:
            tries += 1; k = r.choice(hosts); a = r.choice(got[k]); A, d1 = KIND[a]
            if part == "which":
                B = r.choice(REAL); C = r.choice(REAL); want, bad = BACK.get((B, d1)), BACK.get((C, d1))
                if len({A, B, C}) < 3 or count[B] > 25 or want not in got[k] or bad is None or after(k, 4, bad) is None: continue
                D, E_ = donor(lambda s, d: s == B and d != d1, k), donor(lambda s, d: s == C, k)
            else:
                ds = [d for s, d in KIND.values() if s == A]; d2, d3 = r.choice(ds), r.choice(ds); want, bad = BACK.get((A, d2)), BACK.get((A, d3))
                if len({d1, d2, d3}) < 3 or count[d2[:2]] > 80 or want not in got[k] or bad is None or after(k, 4, bad) is None: continue
                D, E_ = donor(lambda s, d: d == d2 and s != A, k), donor(lambda s, d: d == d3, k)
            if D is None or E_ is None or len({out4(k, a), out4(k, want), out4(k, bad)}) < 3: continue
            key = (part, k, a, want)
            if key in seen: continue
            seen.add(key); SQ.append(dict(part=part, host=(k, a), donor=D, wrong=E_, want=(k, want))); n += 1; count[B if part == "which" else d2[:2]] += 1
        print(part, n, "squares;", dict(count))
    need = sorted({t for q in SQ for t in (q["host"], q["donor"], q["wrong"], q["want"])}); T = {t: [(np.array(FAM[t[0]][1][g], np.int8), np.array(after(t[0], g, t[1]), np.int8)) for g in range(5)] for t in need}
    T = {t: [(x, y, changed(x, y)) for x, y in v] for t, v in T.items()}; print(len(need), "hand-made tasks"); pickle.dump(dict(squares=SQ, tasks=T, names={t: KIND[t[1]] for t in need}), open(HERE + "/squares.pkl", "wb"))
