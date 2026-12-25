"""What the wrong answers look like, in which way they are wrong, and whether the right one is still among the 80."""
from core import *
from votes import guarded, wins
import pickle


def exchange_of(a, b):
    """is b the grid a with exactly two colours changed places?"""
    if shape(a) != shape(b): return False
    a, b = np.array(a), np.array(b); d = np.flatnonzero(a.ravel() != b.ravel())
    if not len(d): return False
    p, q = int(a.ravel()[d[0]]), int(b.ravel()[d[0]]); t = np.arange(10); t[p], t[q] = q, p; return bool((t[a] == b).all())
def renamed(a, b):
    if shape(a) != shape(b): return False
    f, g = {}, {}
    return all(f.setdefault(p, q) == q and g.setdefault(q, p) == p for r, s in zip(a, b) for p, q in zip(r, s))
def moved(g):
    """the grid pushed by one cell round the edge, four ways: never practised, a control of the same looseness as a flip"""
    a = np.array(g); return [np.roll(a, s, x).tolist() for x in (0, 1) for s in (1, -1)]
KINDS = ["right size", "right answer, turned or flipped", "right answer, two colours exchanged", "right answer, colours renamed (any)", "right answer, turned and two colours exchanged", "right answer, pushed by one cell (control)",
         "the question's input itself", "the input, turned or flipped", "the input, two colours exchanged", "a demonstration's output itself", "a demonstration's output, turned or flipped", "a demonstration's output, two colours exchanged",
         "up to 2 cells wrong", "up to 5% of the cells wrong", "right cells changed, other colours", "size of the turned right answer"]


def look(t, i, a):
    x, y = EV[t]["test"][i], EV[t]["out"][i]; o = set(); TY = [turned(y, k) for k in range(1, 8)]; TX = [turned(x, k) for k in range(1, 8)]
    D = [p["output"] for p in EV[t]["train"]]
    if shape(a) == shape(y):
        o.add("right size"); n = int((np.array(a) != np.array(y)).sum()); m = np.array(y).size
        if n <= 2: o.add("up to 2 cells wrong")
        if n <= .05 * m: o.add("up to 5% of the cells wrong")
        if shape(x) == shape(y) and ((np.array(a) != np.array(x)) == (np.array(y) != np.array(x))).all(): o.add("right cells changed, other colours")
    elif shape(a) == shape(y)[::-1]: o.add("size of the turned right answer")
    if a in TY: o.add("right answer, turned or flipped")
    if exchange_of(y, a): o.add("right answer, two colours exchanged")
    if renamed(y, a): o.add("right answer, colours renamed (any)")
    if any(exchange_of(z, a) for z in TY if z != y): o.add("right answer, turned and two colours exchanged")
    if a in moved(y): o.add("right answer, pushed by one cell (control)")
    if a == x: o.add("the question's input itself")
    if a in TX and a != x: o.add("the input, turned or flipped")
    if exchange_of(x, a): o.add("the input, two colours exchanged")
    if a in D: o.add("a demonstration's output itself")
    elif any(a == turned(d, k) for d in D for k in range(1, 8)): o.add("a demonstration's output, turned or flipped")
    elif any(exchange_of(d, a) for d in D): o.add("a demonstration's output, two colours exchanged")
    return o


def looked(run):
    p = HERE / f"looked-{run}.pkl"
    if p.exists(): return pickle.load(open(p, "rb"))
    out = {q: [(n, ok, look(*q, g) if not ok else set()) for n, ok, _, g in c] for q, c in answers(run).items()}; pickle.dump(out, open(p, "wb")); return out


if __name__ == "__main__":
    RUN = {k: BEST[k] for k in BEST}; L = {k: looked(r) for k, r in RUN.items()}; S = {k: score(r) for k, r in RUN.items()}
    W = {k: per_task(lambda t, i: sum(n for n, ok, _ in L[k][t, i] if not ok) / 80) for k in RUN}
    print("WRONG ANSWERS: share of the 80 views, % (tasks weighted alike); last: mean of the two practised less mean of the two plain, 95%")
    print(f"{'':50}" + "".join(f"{k:>10}" for k in RUN)); print(f"{'wrong':50}" + "".join(f"{100*W[k].mean():10.2f}" for k in RUN))
    for q in KINDS:
        s = {k: per_task(lambda t, i: sum(n for n, ok, w in L[k][t, i] if q in w) / 80) for k in RUN}
        print(f"{q:50}" + "".join(f"{100*s[k].mean():10.2f}" for k in RUN) + f"   {show((s['replaced']+s['added']-s['plain']-s['six'])/2, 2):26} tasks with at least one: " + " ".join(str(int((s[k] > 0).sum())) for k in RUN))
    V = {k: guarded(r) for k, r in RUN.items()}
    print("\nHOW SCATTERED (all 80, no filter)")
    def ent(c): p = np.array([n for n, *_ in c]) / 80; return float(-(p * np.log2(p)).sum())
    M = dict(different=lambda c: len(c), bits=ent, largest=lambda c: c[0][0] / 80, wrong_different=lambda c: sum(not ok for _, ok, _ in c), once=lambda c: sum(n for n, *_ in c if n == 1) / 80)
    G = {"all 400": np.ones(400, bool)}; pl = (S["plain"] == 1) & (S["six"] == 1); pr = (S["replaced"] + S["added"]) / 2; G["solved by both plain, lost by one or both practised"] = pl & (pr < 1); G["kept by all four"] = pl & (pr == 1); G["solved by none of the four"] = (S["plain"] + S["six"] + S["replaced"] + S["added"]) == 0
    for m, f in M.items():
        v = {k: per_task(lambda t, i: f(L[k][t, i])) for k in RUN}
        for g, q in G.items(): print(f"  {m:16} {g:52} {int(q.sum()):3} tasks " + " ".join(f"{k} {v[k][q].mean():6.2f}" for k in RUN) + f" | practised less plain {np.mean((v['replaced']+v['added']-v['plain']-v['six'])[q])/2:.2f} [{boot((v['replaced']+v['added']-v['plain']-v['six'])[q]/2)[1]/100:.2f}, {boot((v['replaced']+v['added']-v['plain']-v['six'])[q]/2)[2]/100:.2f}]")
    print("\nVOTE OR NOT PRODUCED: questions that both plain runs win and the practised run loses")
    for k in ("replaced", "added"):
        c = collections.Counter(); r1, r0 = [], []; what = collections.Counter(); top = []
        for (t, i), v in V[k].items():
            if wins(*V["plain"][t, i][:2]) == 1 and wins(*V["six"][t, i][:2]) == 1 and wins(*v[:2]) < 1:
                allr = sum(n for n, ok, _ in L[k][t, i] if ok); r1.append(allr); r0.append((V["plain"][t, i][0] + V["six"][t, i][0]) / 2); p = 1 + sum(n >= v[0] for n in v[1]); c["not produced" if not allr else "place 3 to 5" if p <= 5 else "later"] += 1
                w = [(n, look(t, i, g)) for n, ok, g in v[3] if not ok][:2]; [what.update([x for x in s if x != "right size"] or ["none of these"]) for _, s in w]; top.append(sum(n for n, _ in w)); what["answers looked at"] += len(w); what["right size"] += sum("right size" in s for _, s in w)
        print(f"  {k}: {sum(c.values())} questions: {dict(c)}; right views in the practised run mean {np.mean(r1):.1f} median {np.median(r1):.0f}, in the plain runs mean {np.mean(r0):.1f} median {np.median(r0):.0f}; votes of its two answers {np.mean(top):.1f} of 80\n     the two answers handed in: {dict(what)}")
        c = collections.Counter()
        for (t, i), v in V["plain"].items():
            if wins(*V["replaced"][t, i][:2]) == 1 and wins(*V["added"][t, i][:2]) == 1 and wins(*v[:2]) < 1: c["not produced" if not v[0] else "outvoted"] += 1
    print("  the other way round, won by both practised and lost by plain:", dict(c))
    print("\nTHE SAME TASKS: how many of the 80 are right, thresholds. Questions with at least so many right views")
    for k in RUN: print(f"  {k:9}", " ".join(f">={m}: {sum(v[0] >= m for v in V[k].values()):3}" for m in (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80)))
    for m in (1, 4, 8, 16, 32, 64):
        h = {k: per_task(lambda t, i: V[k][t, i][0] >= m) for k in RUN}; print(f"  at least {m:2}: practised less plain NEO {show((h['replaced']+h['added'])/2-h['plain'],2)}, less all six {show((h['replaced']+h['added'])/2-h['six'],2)}")
