"""The official evaluation (80 views, two answers): the finished runs' files, and, once decoded, the same on new grids of the training tasks. Reads only.
A question's right views r of 80 -> the share of such questions that are won, over the evaluation files of the four runs; with it the score that the right views of the new grids would give."""
import collections, gzip, json, sys
from pathlib import Path
import numpy as np
M = Path(__file__).resolve().parent; W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work")
RUNS = {"plain": "neo_on_arc_rearc_s42", "all six": "neo_on_arc_rearc_all6_s42", "replaced": "neo_on_arc_rearc_spliced_off_s42", "added": "neo_on_arc_rearc_spliced_off_added_practice_s42"}
sol = json.loads((W / RUNS["plain"] / "assets/solutions.json").read_text())
def boot(d): d = np.asarray(d, float); m = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return f"{100 * d.mean():6.2f} [{100 * np.percentile(m, 2.5):6.2f}, {100 * np.percentile(m, 97.5):6.2f}]"
def opened(folder, sol):
    sub = json.loads((folder / "submission.json").read_text()); c = json.load(gzip.open(folder / "candidates.json.gz"))
    win = {(t, i): y in (g["attempt_1"], g["attempt_2"]) for t in sub for i, (g, y) in enumerate(zip(sub[t], sol[t]))}
    r = {(p["task_id"], p["pair_index"]): sum(x["count"] for x in p["candidates"] if x["grid"] == sol[p["task_id"]][p["pair_index"]]) for p in c["pairs"]}; return win, r
ev = {k: opened(next((W / r / "runs").glob("*/evals/final")), sol) for k, r in RUNS.items()}; T = sorted(sol)
per = {k: np.array([np.mean([v[0][t, i] for i in range(len(sol[t]))]) for t in T]) for k, v in ev.items()}
print("EVALUATION TASKS, 400"); [print(f"  {k:9} score {100 * per[k].mean():.2f}  minus plain {boot(per[k] - per['plain'])}  | right views of 80, mean share {100 * np.mean(list(ev[k][1].values())) / 80:.2f}  | questions with no right view {sum(x == 0 for x in ev[k][1].values())}, 1-7 {sum(0 < x < 8 for x in ev[k][1].values())}, 8-31 {sum(7 < x < 32 for x in ev[k][1].values())}, 32+ {sum(x > 31 for x in ev[k][1].values())}") for k in RUNS]
edges = [0, 1, 2, 4, 8, 16, 32, 81]; curve = {}
for lo, hi in zip(edges, edges[1:]): v = [w[q] for w, r in ev.values() for q in w if lo <= r[q] < hi]; curve[lo, hi] = np.mean(v); print(f"  right views {lo}-{hi - 1}: {len(v)} questions of the four runs, won {100 * np.mean(v):.0f}%")
f = lambda x: next(p for (lo, hi), p in curve.items() if lo <= x < hi)
A = M / f"views/check-evaluation-{RUNS['added']}.json"
if A.exists():
    v = {tuple(k.split()): sum(x[1] for x in z) for k, z in json.load(open(A)).items()}; a = np.array([v[t, str(i)] for t, i in ev["added"][1]]); b = np.array(list(ev["added"][1].values())); print(f"  check: right views counted by views.py against written ones, added: means {a.mean():.2f} {b.mean():.2f}, correlation {np.corrcoef(a, b)[0, 1]:.4f}, mean distance {np.abs(a - b).mean():.2f}; expected score from them {100 * np.mean([f(x) for x in a]):.2f}")
for s in ("new0", "new1"):
    n = {k: {q.split()[0]: sum(x[1] for x in z) for q, z in json.load(open(p)).items()} for k, r in RUNS.items() if (p := M / f"views/check-{s}-{r}.json").exists()}
    if "plain" not in n: continue
    print(f"\nTRAINING TASKS, 400, {s} (one new grid each)"); N = sorted(n["plain"]); e = {k: np.array([f(v[t]) for t in N]) for k, v in n.items()}; sh = {k: np.array([v[t] / 80 for t in N]) for k, v in n.items()}
    for k in n:
        x = np.array(list(n[k].values())); print(f"  {k:9} right views {100 * sh[k].mean():.2f}, minus plain {boot(sh[k] - sh['plain'])} | none {(x == 0).sum()}, 1-7 {((x > 0) & (x < 8)).sum()}, 8-31 {((x > 7) & (x < 32)).sum()}, 32+ {(x > 31).sum()} | score expected from the right views {100 * e[k].mean():.2f}, minus plain {boot(e[k] - e['plain'])}")
    S = json.load(open(M / f"sets/{s}-solutions.json")); won = {}
    for k, r in RUNS.items():
        d = M / f"views/runs/{r}-decode-{s}"
        if not (d / "submission.json").exists(): continue
        w, r2 = opened(d, S); won[k] = np.array([float(w[t, 0]) if (t, 0) in w else float(n[k][t] >= 32) for t in N]); print(f"  {k:9} decoded and voted {len(w)} questions, the others by their right views (none: lost, 32 or more: won) | SCORE {100 * won[k].mean():.2f}" + (f", minus plain {boot(won[k] - won['plain'])}, lost {int(((won[k] < won['plain'])).sum())}, won {int((won[k] > won['plain']).sum())}" if "plain" in won else "") + f" | right views written {np.mean([r2[q] for q in r2]):.1f}, counted {np.mean([n[k][q[0]] for q in r2]):.1f}")

two = {k: {s: {q.split()[0]: sum(x[1] for x in z) for q, z in json.load(open(M / f"views/check-{s}-{r}.json")).items()} for s in ("new0", "new1")} for k, r in RUNS.items() if all((M / f"views/check-{s}-{r}.json").exists() for s in ("new0", "new1"))}
if "plain" in two:
    print("\nTRAINING TASKS, both new grids, mean by task"); N = sorted(two["plain"]["new0"]); e = {k: np.array([np.mean([f(v[s][t]) for s in v]) for t in N]) for k, v in two.items()}; h = {k: np.array([np.mean([v[s][t] / 80 for s in v]) for t in N]) for k, v in two.items()}
    for k in two: print(f"  {k:9} right views {100 * h[k].mean():.2f}, minus plain {boot(h[k] - h['plain'])} | score expected {100 * e[k].mean():.2f}, minus plain {boot(e[k] - e['plain'])}")
print("\nEVALUATION TASKS, the same estimate"); e = {k: np.array([np.mean([f(v[1][t, i]) for i in range(len(sol[t]))]) for t in T]) for k, v in ev.items()}
for k in ev: print(f"  {k:9} score expected from the right views {100 * e[k].mean():.2f}, minus plain {boot(e[k] - e['plain'])} | right views, minus plain {boot(np.array([np.mean([(ev[k][1][t, i] - ev['plain'][1][t, i]) / 80 for i in range(len(sol[t]))]) for t in T]))}")
W2 = {}
for k, r in RUNS.items():
    v = []
    for s in ("new0", "new1"):
        d = M / f"views/runs/{r}-decode-{s}"
        if not (d / "submission.json").exists(): break
        S = json.load(open(M / f"sets/{s}-solutions.json")); c = {q.split()[0]: sum(x[1] for x in z) for q, z in json.load(open(M / f"views/check-{s}-{r}.json")).items()}; w, _ = opened(d, S); v.append([float(w[t, 0]) if (t, 0) in w else float(c[t] >= 32) for t in sorted(c)])
    else: W2[k] = np.array(v)
if "plain" in W2:
    print("\nTWO ANSWERS FROM 80 VIEWS, both new grids of the 400 training tasks, mean by task, and the loss beside the loss on the 400 evaluation tasks (the two groups of tasks drawn again apart)")
    for k, v in W2.items():
        a, b = (v - W2["plain"]).mean(0), per[k] - per["plain"]; g = np.random.default_rng(0); i, j = g.integers(0, 400, (2, 10000, 400)); m = 100 * (b[j].mean(1) - a[i].mean(1))
        print(f"  {k:9} new grids of training tasks {100 * v.mean():.2f}, minus plain {boot(a)} | evaluation tasks minus plain {boot(b)} | how much more is lost there {100 * (b.mean() - a.mean()):.2f} [{np.percentile(m, 2.5):.2f}, {np.percentile(m, 97.5):.2f}] | questions lost {int((v < W2['plain']).sum())}, won {int((v > W2['plain']).sum())} of 800")
