"""Does the leave-one-out number follow the score where it was not fitted: the finished base-setting runs? LOO measured by loo.py (330, 50, 100), scores read from the runs' score.json."""
import json, pickle
from pathlib import Path
import numpy as np
J = Path(__file__).resolve().parent; W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"); B = "neo_on_arc_base_"
Q = [q["key"] for q in pickle.load(open(J.parent / "cause/lists.pkl", "rb")) if q["key"][0] == "loo"]; u, i = np.unique([k[1] for k in Q], return_inverse=True); n = np.bincount(i); rng = np.random.default_rng(1)
sol = json.load(open(W / f"{B}s42/assets/solutions.json"))
def loo(r, e): f = J / f"out/loo-{r}-e{e}.npy"; return np.bincount(i, np.load(f)) / n if f.exists() else None
def score(r):
    f, = (W / r / "runs").glob("*/evals/final"); s = json.load(open(f / "submission.json")); return np.array([np.mean([y in (g["attempt_1"], g["attempt_2"]) for g, y in zip(s[t], sol[t])]) for t in u])
def ci(d): m = 100 * d[rng.integers(0, 400, (5000, 400))].mean(1); return f"{100*d.mean():6.1f} [{np.percentile(m,2.5):5.1f}, {np.percentile(m,97.5):5.1f}]"
K = {k: [B + x for x in v] for k, v in {"plain": ("s42", "s43"), "replaced": ("spliced_off_s42", "spliced_off_s43"), "practice first": ("spliced_off_practice_s42", "spliced_off_practice_s43"), "all six": ("all6_s42", "all6_s43"), "all six, replaced": ("spliced_off_all6_s42",), "all six, 22 kinds": ("spliced_off_bank_all6_s42", "spliced_off_bank_all6_s43"),
     "vectors": ("vectors_s42", "vectors_s43"), "vectors, replaced": ("spliced_off_vectors_s42",), "vectors, 22 kinds": ("spliced_off_bank_all6_vectors_s42",)}.items()}
X = {}
for k, v in K.items():
    for r in v:
        if loo(r, 330) is None: continue
        X[r] = (k, score(r), {e: loo(r, e) for e in (50, 100, 330)}); print(f"{r:52} score {100*X[r][1].mean():6.2f}  LOO " + "  ".join(f"e{e} {100*x.mean():5.1f}" for e, x in X[r][2].items() if x is not None))
m = lambda k, f: np.mean([f(X[r]) for r in K[k] if r in X], 0) if any(r in X for r in K[k]) else None
print("\npractised less the same kind without practice (mean over the seeds that exist), points")
for a, b in (("replaced", "plain"), ("practice first", "plain"), ("all six, replaced", "all six"), ("all six, 22 kinds", "all six"), ("vectors, replaced", "vectors"), ("vectors, 22 kinds", "vectors")):
    if m(a, lambda x: x[1]) is None or m(b, lambda x: x[1]) is None: continue
    print(f"  {a:18} less {b:8}: score {ci(m(a, lambda x: x[1]) - m(b, lambda x: x[1]))} | LOO " + "  ".join(f"e{e} {ci(m(a, lambda x: x[2][e]) - m(b, lambda x: x[2][e]))}" for e in (50, 100, 330) if all(x[2][e] is not None for r, x in X.items() if x[0] in (a, b))))
for name, rs in (("all base runs measured", list(X)), ("those with a codebook", [r for r in X if "vectors" not in r])):
    s = np.array([100 * X[r][1].mean() for r in rs])
    for e in (50, 100, 330): z = np.array([100 * X[r][2][e].mean() for r in rs]); print(f"{name}, {len(rs)}: correlation of LOO at epoch {e} with the score {np.corrcoef(z, s)[0, 1]:+.2f}")
