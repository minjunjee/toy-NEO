"""How much of the lost score is the luck of the 80 drawn views? Views that gave no grid stay in the draw and get no vote. Real votes, no table: m of a question's stored 80 answers drawn WITHOUT replacement, the two commonest answers that are not a copy of the input handed in (ties shared out).
The mean over draws is an unbiased estimate of what an evaluation with m such views would score, so practised less plain can be followed towards 80. m = 80 is the official set of views under my vote."""
import gzip, json
from pathlib import Path
import numpy as np
W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"); J = Path(__file__).resolve().parent
R = dict(plain="neo_on_arc_rearc_s42", six="neo_on_arc_rearc_all6_s42", replaced="neo_on_arc_rearc_spliced_off_s42", added="neo_on_arc_rearc_spliced_off_added_practice_s42")
sol = json.load(open(W / R["plain"] / "assets/solutions.json")); T = sorted(sol); at = {t: n for n, t in enumerate(T)}; rng = np.random.default_rng(3); C = {}
for k, r in R.items():
    f, = (W / r / "runs").glob("*/evals/final"); C[k] = [(at[p["task_id"]], len(sol[p["task_id"]]), np.array([x["count"] for x in p["candidates"]] + [80 - sum(x["count"] for x in p["candidates"])]), np.array([x["grid"] == sol[p["task_id"]][p["pair_index"]] for x in p["candidates"]] + [False]), np.array([bool(x["input_copy"]) for x in p["candidates"]] + [True])) for p in json.load(gzip.open(f / "candidates.json.gz"))["pairs"]]
def won(c, ok, copy):
    """c: draws x answers. The share of two hand-ins that are right, ties shared out"""
    if not ok.any(): return np.zeros(len(c))
    y = c[:, ok].sum(1); o = c[:, ~ok & ~copy]; up, tie = (o > y[:, None]).sum(1), (o == y[:, None]).sum(1)
    return np.where(y == 0, 0.0, np.where(up >= 2, 0.0, np.where(up + tie < 2, 1.0, (2 - up) / (tie + 1))))
D = 400
def score(k, m):
    out = np.zeros((D if m < 80 else 1, 400))
    for t, n, c, ok, cp in C[k]:
        assert c.sum() == 80; d = c[None] if m == 80 else rng.multivariate_hypergeometric(c, m, D); out[:, t] += won(d, ok, cp) / n
    return out
B = rng.integers(0, 400, (5000, 400))
for m in (80, 70, 60, 50, 40, 30, 20):
    s = {k: score(k, m) for k in R}; e = {k: v.mean(0) for k, v in s.items()}; d = (e["replaced"] + e["added"] - e["plain"] - e["six"]) / 2; b = 100 * d[B].mean(1)
    print(f"{m} views: " + " ".join(f"{k} {100*v.mean():.2f}" for k, v in e.items()) + f" | two practised less two plain {100*d.mean():.2f} [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}] | added - plain {100*(e['added']-e['plain']).mean():.2f}, replaced - plain {100*(e['replaced']-e['plain']).mean():.2f}, added - six {100*(e['added']-e['six']).mean():.2f}, replaced - six {100*(e['replaced']-e['six']).mean():.2f} | spread of one draw of the mean difference {100*((s['replaced']+s['added']-s['plain']-s['six'])/2).mean(1).std():.2f}", flush=True)
