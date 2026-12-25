"""Checks after the first tables were seen: do two runs of one seed share their luck; does the size of the grids matter beyond what two seeds show; what a new draw of the 80 views would do; mended leaks."""
from features import *
from part3 import looked, look
from part1b import PAIRS
from votes import guarded, wins
import io, contextlib
Z = np.load(HERE / "best.npz"); rng = np.random.default_rng(0)
def corr(a, b): a, b = rankdata(a), rankdata(b); return np.corrcoef(a, b)[0, 1]
def test(a, b, n=5000): c = corr(a, b); return c, (1 + sum(abs(corr(rng.permutation(a), b)) >= abs(c) for _ in range(n))) / (n + 1)
def O(r):
    a = answers(r); return per_task(lambda t, i: sum(n for n, ok, *_ in a[t, i] if ok) / 80)
one = {r: O(r) for v in PAIRS.values() for r in v}; S = {r: score(r) for v in PAIRS.values() for r in v}
print("A. DO TWO KINDS OF MODEL TRAINED WITH THE SAME SEED SHARE THEIR LUCK (base setting)? seed 42 less seed 43, points")
plainpairs = [k for k in PAIRS if "practice" not in k and "22" not in k]; pract = [k for k in PAIRS if k not in plainpairs]
a = [100 * (S[PAIRS[k][0]] - S[PAIRS[k][1]]).mean() for k in plainpairs]; b = [100 * (S[PAIRS[k][0]] - S[PAIRS[k][1]]).mean() for k in pract]
print("  kinds without practice", [round(x, 2) for x in a], f"mean {np.mean(a):.2f}", "| kinds with practice", [round(x, 2) for x in b], f"mean {np.mean(b):.2f}")
def shared(ks, kt):
    out = []
    for x in ks:
        for y in kt:
            if x < y or ks is not kt: out.append(np.corrcoef(one[PAIRS[x][0]] - one[PAIRS[x][1]], one[PAIRS[y][0]] - one[PAIRS[y][1]])[0, 1])
    return np.array(out)
for n, x, y in (("without, without", plainpairs, plainpairs), ("with, with", pract, pract), ("without, with", plainpairs, pract)): v = shared(x, y); print(f"  correlation over 400 tasks of the seed difference (one view) between two kinds, {n}: mean {v.mean():+.3f}, from {v.min():+.3f} to {v.max():+.3f} ({len(v)} pairs of kinds); 0 = seeds share nothing, chance +-0.10")
sm = np.mean([S[PAIRS[k][0]] - S[PAIRS[k][1]] for k in plainpairs], 0); print("  mean seed difference of the seven kinds without practice, 95% over tasks", show(sm, 2))

print("\nB. SMALL GRIDS: rank correlation of the change with a feature; the same for pairs that differ in the seed alone (the right idea of chance)")
R6 = ["repro_rearc", "rearc_s43", "rearc_s44", "rearc_s45", "rearc_s46", "rearc_s47"]; o6 = {r: O(r) for r in R6}
P1 = {k: Z[f"one_{k}"] for k in ("plain", "six", "replaced", "added", "vector")}
for f in ("cells of an input, mean", "tokens of the demonstrations and the question", "cells of the largest grid shown", "colours in all, mean of a pair", "demonstrations"):
    x = np.array([F[t][0][f] for t in T]); s = [corr(x, one[u] - one[v]) for u, v in PAIRS.values()]; s6 = [corr(x, o6[u] - o6[v]) for u, v in itertools.combinations(R6, 2)]
    c, p = test(x, (P1["replaced"] + P1["added"] - P1["plain"] - P1["six"]) / 2, 20000)
    print(f"  {f:46} practised less plain (mean of two each) {c:+.3f} p={p:.5f} | each pair: " + " ".join(f"{m}-{n} {corr(x, P1[m]-P1[n]):+.2f}" for m in ("replaced", "added") for n in ("plain", "six")) + f" | six-plain {corr(x, P1['six']-P1['plain']):+.2f}, vector-plain {corr(x, P1['vector']-P1['plain']):+.2f} | seed pairs, base: |r| mean {np.mean(np.abs(s)):.2f} max {np.max(np.abs(s)):.2f}; best without NEO: mean {np.mean(np.abs(s6)):.2f} max {np.max(np.abs(s6)):.2f}")
x = np.array([F[t][0]["cells of an input, mean"] for t in T]); q = np.percentile(x, (33.3, 66.7))
for n, z in (("smallest third", x <= q[0]), ("middle", (x > q[0]) & (x <= q[1])), ("largest", x > q[1])): print(f"  inputs {n:15}{int(z.sum())} tasks: one view", " ".join(f"{k} {100*P1[k][z].mean():.1f}" for k in P1), "| two answers", " ".join(f"{k} {100*Z['S_'+k][z].mean():.1f}" for k in P1))

print("\nC. A NEW DRAW OF THE VIEWS: 80 views drawn again from every question's own 80 (400 draws); score mean and spread, filtered votes")
V = {k: guarded(r) for k, r in BEST.items()}
def redraw(k, m, draws=400):
    r = np.random.default_rng(1); tot = np.zeros((draws, 400)); 
    for (t, i), v in V[k].items():
        c = np.array([v[0]] + v[1] + [v[2]], float); d = r.multinomial(m, c / c.sum(), draws); y = d[:, :1]; w = d[:, 1:-1]
        up, tie = (w > y).sum(1), (w == y).sum(1); win = np.where(y[:, 0] == 0, 0, np.where(up + tie < 2, 1.0, np.where(up >= 2, 0.0, (2 - up) / (tie + 1)))); tot[:, INDEX[t]] += win / len(EV[t]["out"])
    return tot
for m in (80, 40, 20, 10):
    d = {k: redraw(k, m) for k in V}; print(f"  {m} views:", " ".join(f"{k} {100*d[k].mean():.2f} (spread {100*d[k].mean(1).std():.2f})" for k in V), "| two practised less two plain", show((d["replaced"].mean(0) + d["added"].mean(0) - d["plain"].mean(0) - d["six"].mean(0)) / 2, 2), "| less plain NEO alone", show((d["replaced"].mean(0) + d["added"].mean(0)) / 2 - d["plain"].mean(0), 2))

print("\nD. LEAKS MENDED: every wrong answer of a kind counted as a vote for the right one; points gained")
L = {k: looked(r) for k, r in BEST.items()}
leak = {"the right answer turned or flipped": {"right answer, turned or flipped"}, "the right answer with two colours exchanged": {"right answer, two colours exchanged"}, "both of them": {"right answer, turned or flipped", "right answer, two colours exchanged", "right answer, turned and two colours exchanged"},
        "right cells, other colours": {"right cells changed, other colours", "right answer, colours renamed (any)"}}
import common as ARC
def mended(k, w):
    out = {}
    G = {t: ARC.symbolic_guards(EV[t]["train"]) for t in T}; A = answers(BEST[k])
    for (t, i), c in A.items():
        y = 0; o = []
        for (n, ok, cp, g), (_, _, s) in zip(c, L[k][t, i]):
            if ok or s & w: y += n
            elif not cp and ARC.symbolic_guard_rejection(G[t], g, EV[t]["test"][i]) is None: o.append(n)
        out[t, i] = wins(y, o)
    return per_task(lambda t, i: out[t, i])
base = {k: mended(k, set()) for k in BEST}
for n, w in leak.items():
    m = {k: mended(k, w) - base[k] for k in BEST}; print(f"  {n:45}", " ".join(f"{k} +{100*m[k].mean():.2f}" for k in BEST), "| practised beyond plain", show((m["replaced"] + m["added"] - m["plain"] - m["six"]) / 2, 2))
print("\nE. WHERE THE INPUT COMES BACK TURNED, FLIPPED OR WITH TWO COLOURS EXCHANGED (task: votes of 80 in plain, six, replaced, added, vector)")
for q in ("the input, turned or flipped", "the input, two colours exchanged", "right answer, turned or flipped"):
    v = {k: per_task(lambda t, i: sum(n for n, ok, w in L[k][t, i] if q in w)) for k in BEST}; ts = sorted(range(400), key=lambda i: -(v["replaced"][i] + v["added"][i] + v["plain"][i] + v["six"][i]))[:12]; print(f"  {q}:", {T[i]: [int(round(v[k][i])) for k in BEST] for i in ts if v["replaced"][i] + v["added"][i] + v["plain"][i] + v["six"][i] > 0})
