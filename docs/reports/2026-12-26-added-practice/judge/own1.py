"""My own count, nothing imported from the reports. Official answers, right views; the differences, paired over tasks; how much more is lost on evaluation tasks in three measures."""
import gzip, json
from pathlib import Path
import numpy as np
W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"); A = Path(__file__).resolve().parent.parent
R = dict(plain="neo_on_arc_rearc_s42", six="neo_on_arc_rearc_all6_s42", replaced="neo_on_arc_rearc_spliced_off_s42", added="neo_on_arc_rearc_spliced_off_added_practice_s42", vector="neo_once_rearc")
sol = json.load(open(W / R["plain"] / "assets/solutions.json")); T = sorted(sol); QT = [(t, i) for t in T for i in range(len(sol[t]))]; at = {t: n for n, t in enumerate(T)}; ti = np.array([at[t] for t, _ in QT]); nq = np.bincount(ti)
rng = np.random.default_rng(12345); N = 10000
def pt(v): return np.bincount(ti, np.asarray(v, float)) / nq
def draws(d): return np.asarray(d, float)[rng.integers(0, len(d), (N, len(d)))].mean(1) * 100
def f3(x, m): return f"{x:6.2f} [{np.percentile(m, 2.5):6.2f}, {np.percentile(m, 97.5):6.2f}]"
def ci(d): return f3(100 * np.mean(d), draws(d))
def two(e, t): return f3(100 * (e.mean() - t.mean()), draws(e) - draws(t))
S, V = {}, {}
for k, r in R.items():
    f, = (W / r / "runs").glob("*/evals/final"); sub = json.load(open(f / "submission.json")); c = json.load(gzip.open(f / "candidates.json.gz"))
    S[k] = np.array([sol[t][i] in (sub[t][i]["attempt_1"], sub[t][i]["attempt_2"]) for t, i in QT], float); v = {(p["task_id"], p["pair_index"]): sum(x["count"] for x in p["candidates"] if x["grid"] == sol[p["task_id"]][p["pair_index"]]) for p in c["pairs"]}; V[k] = np.array([v[q] for q in QT])
    print(k, "score", round(100 * pt(S[k]).mean(), 2), "right views", round(100 * pt(V[k] / 80).mean(), 2))
for a, b in (("added", "plain"), ("replaced", "plain"), ("added", "six"), ("replaced", "six"), ("six", "plain")): print(f"{a} - {b}: score {ci(pt(S[a]) - pt(S[b]))}   right views {ci(pt((V[a] - V[b]) / 80))}")
both = lambda X: (pt(X["added"]) + pt(X["replaced"]) - pt(X["plain"]) - pt(X["six"])) / 2
print("two practised less two plain: score", ci(both(S)), " right views", ci(both(V) / 80))
K = ["plain", "six", "replaced", "added"]; edges = [0, 1, 2, 3, 4, 6, 8, 11, 16, 24, 32, 81]; a, b = np.concatenate([V[k] for k in K]), np.concatenate([S[k] for k in K]); p = np.zeros(81)
for lo, hi in zip(edges, edges[1:]): m = (a >= lo) & (a < hi); p[lo:hi] = b[m].mean()
fresh = {k: np.load(A / f"cause/out/views80-{R[k]}-e330.npy").sum(1) for k in K}
E, F = {k: p[V[k]] for k in K}, {k: p[fresh[k]] for k in K}
print("\nLUCK OF THE VIEWS? two practised less two plain\n  official votes, stored views          ", ci(both(S)), "\n  table in place of the vote, SAME views", ci(both(E)), "\n  table in place of the vote, NEW views ", ci(both(F)))
print("  new less stored, both by the table    ", ci(both(F) - both(E)), "\n  official less table, same views       ", ci(both(S) - both(E)))
for a in ("added", "replaced"): print(f"  {a} - plain: official {ci(pt(S[a]) - pt(S['plain']))} | table, same views {ci(pt(E[a]) - pt(E['plain']))} | table, new views {ci(pt(F[a]) - pt(F['plain']))}")
print("  right views, new draw: two practised less two plain", ci(both(fresh) / 80), "| each less plain", {k: ci(pt((fresh[k] - fresh["plain"]) / 80)) for k in K[1:]})
print("  won beyond the table, by run (points):", {k: round(100 * float((pt(S[k]) - pt(E[k])).mean()), 2) for k in K})
n = {}
for k in K:
    x = []
    for s in ("new0", "new1"):
        q = A / f"marks/views/check-{s}-{R[k]}.json"
        if q.exists(): d = {y.split()[0]: sum(z[1] for z in v) for y, v in json.load(open(q)).items()}; x.append([d[t] for t in sorted(d)])
    n[k] = np.array(x)
print("\nTRAINING TASKS, new grids (two a task), against EVALUATION TASKS: practised less plain, and how much more is lost on evaluation tasks")
for k in ("added", "replaced"):
    ev = (pt(V[k]) - pt(V["plain"])) / 80; tr = (n[k] - n["plain"]).mean(0) / 80; print(f"  {k:9} right views, stored: evaluation {ci(ev)}, training {ci(tr)}, more on evaluation {two(ev, tr)}")
    ev = (pt(fresh[k]) - pt(fresh["plain"])) / 80; print(f"  {k:9} right views, new:    evaluation {ci(ev)}, more on evaluation {two(ev, tr)}")
    ev, tr = pt(E[k]) - pt(E["plain"]), (p[n[k]] - p[n["plain"]]).mean(0); print(f"  {k:9} table, stored views: evaluation {ci(ev)}, training {ci(tr)}, more on evaluation {two(ev, tr)}")
    ev = pt(F[k]) - pt(F["plain"]); print(f"  {k:9} table, new views:    evaluation {ci(ev)}, more on evaluation {two(ev, tr)}")
np.savez(Path(__file__).parent / "out/own1.npz", **{f"S_{k}": pt(S[k]) for k in S}, **{f"V_{k}": pt(V[k]) / 80 for k in V}, **{f"F_{k}": pt(fresh[k]) / 80 for k in fresh})
