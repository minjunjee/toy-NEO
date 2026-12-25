"""Reads out/own-<run>.json: the right shares side by side and the differences to the run without practice, the same questions paired, tasks drawn again 10,000 times."""
import json, collections, sys
from pathlib import Path
import numpy as np
M = Path(__file__).resolve().parent; B = "neo_on_arc_rearc_s42"
RUNS = [B, "neo_on_arc_rearc_all6_s42", "neo_on_arc_rearc_spliced_off_s42", "neo_on_arc_rearc_spliced_off_added_practice_s42"]
d = {r: json.load(open(M / f"out/own-{r}.json"))["right"] for r in RUNS}; rows = json.load(open("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes/rows.json")); out = {}
def ci(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float); i = np.random.default_rng(0).integers(0, len(num), (10000, len(num))); v = 100 * num[i].sum(1) / den[i].sum(1); return 100 * num.sum() / den.sum(), *np.percentile(v, (2.5, 97.5))
f = lambda v: f"{v[0]:6.2f} [{v[1]:6.2f}, {v[2]:6.2f}]"
def line(name, kind, tasks):
    s = []
    for r in RUNS:
        a = [sum(d[r][kind][t]) for t in tasks]; n = [len(d[r][kind][t]) for t in tasks]; s.append(ci(a, n))
    dif = [ci([sum(d[r][kind][t]) - sum(d[B][kind][t]) for t in tasks], [len(d[B][kind][t]) for t in tasks]) for r in RUNS[1:]]
    out[f"{kind} | {name}"] = dict(tasks=len(tasks), right=s, minus_plain=dif)
    print(f"{name:34} {len(tasks):3} tasks | " + " | ".join(f"{v[0]:5.1f}" for v in s) + " || " + " | ".join(map(f, dif)))
print("columns: right % of", " | ".join(RUNS), "|| each minus the first, points [95%, tasks drawn again]")
for kind in ("new", "known", "one code", "evaluation"): line(kind, kind, sorted(d[B][kind]))
T = sorted(d[B]["new"])
for kind in ("new",):
    print("\nsplit of", kind)
    for title, g in (("colours the rule names", lambda t: str(min(2, len(rows[t]["colours the rule names"]))) + ("+" if len(rows[t]["colours the rule names"]) > 1 else "")), ("domain", lambda t: rows[t]["domain"]), ("steps", lambda t: rows[t]["depth third"]), ("answer has another size", lambda t: str(rows[t]["size changes"]))):
        k = collections.defaultdict(list); [k[g(t)].append(t) for t in T]
        for name in sorted(k): line(f"{title}: {name}"[:34], kind, k[name])
print("\ntasks: right on half or more of the 16 new grids"); W = {r: {t for t in T if sum(d[r]["new"][t]) >= 8} for r in RUNS}
for r in RUNS: print(f"  {r:48} {len(W[r])} | lost against the first {len(W[B] - W[r])}, won {len(W[r] - W[B])}")
for kind in ("new", "evaluation"):
    for r in RUNS[1:]:
        q = [(a, b) for t in d[B][kind] for a, b in zip(d[B][kind][t], d[r][kind][t])]; print(f"  {kind:10} questions right only in the plain run {sum(a > b for a, b in q)}, only in {r} {sum(b > a for a, b in q)}, of {len(q)}")
big = {r: collections.Counter() for r in RUNS[1:]}
print("\nhow the difference on new grids is spread over the tasks (grids of 16)")
for r in RUNS[1:]:
    x = np.array([sum(d[r]["new"][t]) - sum(d[B]["new"][t]) for t in T]); print(f"  {r:48} 8 or more fewer {(x <= -8).sum()}, 4 to 7 fewer {((x <= -4) & (x > -8)).sum()}, within 3 {(abs(x) <= 3).sum()}, 4 to 7 more {((x >= 4) & (x < 8)).sum()}, 8 or more more {(x >= 8).sum()}"); o = np.argsort(x); print("     largest losses", [(T[i], int(x[i])) for i in o[:8]], "gains", [(T[i], int(x[i])) for i in o[::-1][:8]])
json.dump(out, open(M / "out/compare.json", "w"), indent=1)
