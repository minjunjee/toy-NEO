"""compare.py <run> <run> [..]      CPU. Two or more runs measured by marks.py: every mark with the distance between two runs. The exchange a second time on the squares that count in BOTH runs, so that a run which reads more tasks is not judged on harder squares."""
import json, pickle, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; rng = np.random.default_rng(0); FOUR = ("colour", "which and where", "which", "deed"); runs = sys.argv[1:]
J = {r: json.load(open(H / f"out/marks-{r}.json")) for r in runs}; D = {r: pickle.load(open(H / f"out/marks-{r}.pkl", "rb")) for r in runs}
for r in runs:
    j = J[r]; print(f"\n{r}, epoch {j['epoch']}, {j['seconds']} s"); print("  1 PART EXCHANGE", j["PART EXCHANGE %"], " by part", {p: (j["exchange"][p]["exchanged"] or [None])[0] for p in (*FOUR, "colour, real tasks")}, "| vectors", (j["the same with vectors %"] or [None])[0], "| another value", (j["the same with another value %"] or [None])[0])
    print("  2 PART SHARE", j["PART SHARE %"], "| rule share", j["RULE SHARE, hand-made tasks %"], "| grid share", j["grid share %"]); print("  3 RULE SHARE, real tasks", {k: (v["RULE SHARE, real tasks %"], "all but one part", v["all but one part %"]) for k, v in j["real"].items()}); print("  never-trained tasks right", j["NEVER-TRAINED TASKS RIGHT %"], "| hand-made tasks right", j["hand-made tasks right %"])
def shares(M): one, rule, r, c, no, gr = M.mean(0); d = one - no; return np.array([100 * (r + c - 2 * no) / d, 100 * (rule - no) / d])
for n, a in enumerate(runs):
    for b in runs[n + 1:]:
        both = D[a]["counts"] & D[b]["counts"]; A, B = D[a]["res"]["exchanged"], D[b]["res"]["exchanged"]; d = [np.array([float(B[k]) - float(A[k]) for k in both if k[0] == p]) for p in FOUR]
        if min(map(len, d)): bo = [np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in d]) for _ in range(2000)]; print(f"\n{b}\n   less {a}\n   PART EXCHANGE on the squares both count {[len(x) for x in d]}: {100 * np.mean([x.mean() for x in d]):+.1f} [{100 * np.percentile(bo, 2.5):.1f}, {100 * np.percentile(bo, 97.5):.1f}]   by part {[round(100 * float(x.mean()), 1) for x in d]}")
        v = []; La, Lb = D[a]["likeness"], D[b]["likeness"]
        if all(len(La[p]) == len(Lb[p]) for p in La):
            for i in range(501):
                x = [];
                for p in La: k = rng.integers(0, len(La[p]), len(La[p])) if i else np.arange(len(La[p])); x.append(shares(Lb[p][k]) - shares(La[p][k]))
                v.append(np.mean(x, 0))
            v = np.array(v); print(f"   PART SHARE {v[0, 0]:+.1f} [{np.percentile(v[1:, 0], 2.5):.1f}, {np.percentile(v[1:, 0], 97.5):.1f}]   rule share {v[0, 1]:+.1f} [{np.percentile(v[1:, 1], 2.5):.1f}, {np.percentile(v[1:, 1], 97.5):.1f}]")
