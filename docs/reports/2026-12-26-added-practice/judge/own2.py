"""The third report's case, counted again without its helper code: LOO by run, equal fit with an interval, what is lost where the fit did not move, the correlations of the changes, small inputs."""
import json, pickle
from pathlib import Path
import numpy as np
J = Path(__file__).resolve().parent; C = J.parent / "cause"; Q = pickle.load(open(C / "lists.pkl", "rb")); KEY = [q["key"] for q in Q]; SET = np.array([k[0] for k in KEY]); own = np.load(J / "out/own1.npz")
R = dict(plain="neo_on_arc_rearc_s42", six="neo_on_arc_rearc_all6_s42", replaced="neo_on_arc_rearc_spliced_off_s42", added="neo_on_arc_rearc_spliced_off_added_practice_s42", vector="neo_once_rearc", plain43="neo_on_arc_rearc_s43", bank="neo_on_arc_rearc_bank_all6_s42", six43="neo_on_arc_rearc_all6_s43", replaced43="neo_on_arc_rearc_spliced_off_s43")
idx = {}
for s in ("loo", "one", "few", "new", "unseen", "test"):
    m = np.where(SET == s)[0]; u, i = np.unique([KEY[n][1] for n in m], return_inverse=True); idx[s] = (m, i, np.bincount(i), u)
def v(run, e, s): z = np.load(C / f"out/{R[run]}-e{e}.npz")["wrong"] == 0; m, i, n, _ = idx[s]; return np.bincount(i, z[m]) / n
rng = np.random.default_rng(7); D = rng.integers(0, 400, (4000, 400))
def ci(d): d = np.asarray(d, float); m = d[rng.integers(0, len(d), (4000, len(d)))].mean(1) * 100; return f"{100*d.mean():6.2f} [{np.percentile(m,2.5):6.2f}, {np.percentile(m,97.5):6.2f}]"
def rank(a): _, i, n = np.unique(a, return_inverse=True, return_counts=True); return (np.cumsum(n) - (n - 1) / 2)[i]
def cor(a, b): return np.corrcoef(rank(a), rank(b))[0, 1]
def corci(a, b): m = [cor(a[d], b[d]) for d in D[:1500]]; return f"{cor(a, b):+.2f} [{np.percentile(m,2.5):+.2f}, {np.percentile(m,97.5):+.2f}]"
L = {k: v(k, 330, "loo") for k in ("plain", "six", "replaced", "added", "vector")}; S = {k: own[f"S_{k}"] for k in L}; V = {k: own[f"V_{k}"] for k in L}; F = {k: own[f"F_{k}"] for k in ("plain", "six", "replaced", "added")}
print("LOO at 330:", {k: round(100 * x.mean(), 1) for k, x in L.items()}); [print(f"  {a} - {b} {ci(L[a] - L[b])}") for a in ("added", "replaced") for b in ("plain", "six")]
print("\nA. TASKS WHOSE FIT DID NOT MOVE: loss of official score there")
for a in ("added", "replaced"):
    for b in ("plain", "six"):
        d, s = L[a] - L[b], S[a] - S[b]
        for n, m in (("LOO exactly equal", d == 0), ("LOO all right in both", (L[a] == 1) & (L[b] == 1)), ("LOO equal or better", d >= 0), ("LOO lower", d < 0)): print(f"  {a} - {b}: {n:22} {m.sum():3} tasks, score {ci(s[m])}, of the loss of {100*s.mean():.2f} points {100*s[m].sum()/400:.2f} ({100*s[m].sum()/s.sum():.0f}%)")
print("\nB. EQUAL FIT, with an interval (tasks drawn again, everything recomputed): plain at the epoch where its LOO equals the practised run's; table 16 views -> won from all five runs")
won = json.load(open(C.parent / "lost/lost.json")) if False else None
m, i, n, u = idx["test"]; tq = [(KEY[x][1], KEY[x][2]) for x in m]; uq = sorted(set(tq)); pos = {q: k for k, q in enumerate(uq)}; qi = np.array([pos[q] for q in tq])
def k16(run, e): z = np.load(C / f"out/{R[run]}-e{e}.npz")["wrong"] == 0; return np.bincount(qi, z[m]).astype(int)
W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"); sol = json.load(open(W / R["plain"] / "assets/solutions.json")); w = {}
for k in L: f, = (W / R[k] / "runs").glob("*/evals/final"); sub = json.load(open(f / "submission.json")); w[k] = np.array([sol[t][i] in (sub[t][i]["attempt_1"], sub[t][i]["attempt_2"]) for t, i in uq], float)
edges = [0, 1, 2, 3, 5, 8, 12, 17]; a = np.concatenate([k16(k, 330) for k in L]); b = np.concatenate([w[k] for k in L]); p = np.zeros(17)
for lo, hi in zip(edges, edges[1:]): p[lo:hi] = b[(a >= lo) & (a < hi)].mean()
tt = sorted({t for t, _ in uq}); qt = np.array([tt.index(t) for t, _ in uq]); nq = np.bincount(qt); est = lambda run, e: np.bincount(qt, p[k16(run, e)]) / nq
E = (50, 100, 150, 200, 250, 300, 330)
X = {(r, e, s): (est(r, e) if s == "score" else v(r, e, s)) for r in ("plain", "six", "replaced", "added") for e in E for s in ("loo", "few", "new", "one", "test", "score")}
def gap(run, base, e, fit, dr=slice(None)):
    x = [X[base, q, fit][dr].mean() if fit in ("loo", "one", "test", "score") else X[base, q, fit].mean() for q in E]; y = [X[base, q, "score"][dr].mean() for q in E]; g = X[run, e, fit][dr].mean() if fit in ("loo", "one", "test", "score") else X[run, e, fit].mean(); return 100 * (X[run, e, "score"][dr].mean() - np.interp(g, x, y))
for run in ("added", "replaced"):
    for base in ("plain", "six"):
        for fit in ("loo", "one", "few", "new"):
            print(f"  {run} at 330 less {base} at equal {fit:4}: {gap(run, base, 330, fit):5.1f} [{np.percentile([gap(run, base, 330, fit, d) for d in D[:600]], 2.5):5.1f}, {np.percentile([gap(run, base, 330, fit, d) for d in D[:600]], 97.5):5.1f}]  at the same epoch {100*(X[run, 330, 'score'] - X[base, 330, 'score']).mean():5.1f}")
print("\nC. DO THE PRACTISED RUNS LOSE THE SAME TASKS? changes that share no run (rank correlation over 400 tasks, 95%)")
A2 = {k: (V[k] + F[k]) / 2 for k in F}
for name, Z in (("official score", S), ("right views, the 80 stored", V), ("right views, stored and new, 160", A2), ("LOO", L)):
    print(f"  {name:34} (replaced-plain, added-six) {corci(Z['replaced'] - Z['plain'], Z['added'] - Z['six'])}   (replaced-six, added-plain) {corci(Z['replaced'] - Z['six'], Z['added'] - Z['plain'])}   noise check: stored change against new change of the same two runs " + (f"{cor(V['added']-V['plain'], F['added']-F['plain']):+.2f}" if "right" in name else ""))
print("\nD. SMALL INPUTS (mean cells of the asked input, thirds of the 400 evaluation tasks; for few and new, thirds of their own tasks): two practised less two plain")
for s in ("loo", "few", "new", "test"):
    m, i, n, u = idx[s]; size = np.bincount(i, [len(Q[x]["x"]) * len(Q[x]["x"][0]) for x in m]) / n; d = (v("replaced", 330, s) + v("added", 330, s) - v("plain", 330, s) - v("six", 330, s)) / 2; q = np.quantile(size, (1/3, 2/3)); g = (size <= q[0], (size > q[0]) & (size <= q[1]), size > q[1]); print(f"  {s:5} " + "  ".join(f"{a} {ci(d[z])}" for a, z in zip(("smallest", "middle", "largest"), g)), f" rank correlation with size {cor(size, d):+.2f}")
size = None
print("\nE. UNSEEN BARC tasks at 330 against both runs without practice:", {f"{a}-{b}": ci(v(a, 330, 'unseen') - v(b, 330, 'unseen')) for a in ("added", "replaced", "six") for b in ("plain", "six") if a != b})
