"""Never-trained tasks: do two tasks with the same concept word have more codes in common when both are answered right? Pairs of the same word against random pairs, split by how many of the two are answered right; every word the same weight is not possible in small cells, so pairs are pooled, at most 400 a word; intervals over tasks (resampled)."""
import io, contextlib
import numpy as np
from pathlib import Path
N = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()): exec((N / "concepts.py").read_text().split("for run in (")[0].replace("Path(__file__)", f"Path('{N}/concepts.py')"))
ALL = []
for line in open("/data/minjun_dev/toy-NEO/arc/barc/data_100k.jsonl"):
    try: r = json.loads(line); PP = r["examples"][:5]
    except (json.JSONDecodeError, KeyError): continue
    if len(PP) == 5 and all(len(p) == 2 and good(p[0]) and good(p[1]) for p in PP): ALL.append({x for x in r["seeds"] if x.endswith(".py")})
P = np.unique(np.sort(np.concatenate(pairs(by, 400)), 1), axis=0); R2 = rng.integers(0, len(T), (400000, 2)); R2 = R2[R2[:, 0] != R2[:, 1]]
apart = lambda V: np.array([not (ALL[bid[i]] & ALL[bid[j]]) for i, j in V.tolist()])
n0 = len(P); P = P[apart(P)]; R2 = R2[:150000]; R2 = R2[apart(R2)]; print("pairs of the same word", n0, "of which without any seed task in common", len(P))
def com(a, b): return np.array([sum(min(p.count(v), q.count(v)) for v in set(p)) for p, q in zip(a.tolist(), b.tolist())])
sizes = np.array([[len(p["output"]) * len(p["output"][0]) for p in Q[n]["pairs"][:1]][0] for n in idx])
for run in ("neo_on_arc_rearc_s42", "neo_on_arc_rearc_all6_s42", "neo_on_arc_rearc_spliced_off_s42", "neo_on_arc_rearc_spliced_off_added_practice_s42"):
    z = np.load(C / f"out/{run}-e330.npz"); a, r = z["codes"].astype(int)[idx][:, 0], (z["wrong"] == 0)[idx]; line = []
    cw, cr = com(a[P[:, 0]], a[P[:, 1]]), com(a[R2[:, 0]], a[R2[:, 1]]); kw, kr = r[P].sum(1), r[R2].sum(1)
    for k in (0, 1, 2):
        w = np.array([rng.multinomial(len(T), np.ones(len(T)) / len(T)) for _ in range(300)]); p = P[kw == k]; ww = w[:, p[:, 0]] * w[:, p[:, 1]]; bo = (ww * cw[kw == k]).sum(1) / ww.sum(1)
        line.append(f"{k} right: same word {cw[kw == k].mean():.3f} [{np.percentile(bo, 2.5):.3f}, {np.percentile(bo, 97.5):.3f}] ({(kw == k).sum()} pairs), any {cr[kr == k].mean():.3f}")
    print(f"{run:50}", " | ".join(line), flush=True)
