"""CPU. The held tasks on which step 1 is judged: never in many.txt, usable (prepare.py), marks of the three shown pairs named by a library choice. The library is used to CHOOSE THE EXAM, never in training. -> gate_held.pkl"""
import sys, os, pickle, collections, numpy as np
os.environ["OMP_NUM_THREADS"] = "1"; H0 = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H0, H0 + "/../paper"]
import held_nameable as h
def one(job):
    r = h.prepare.one(job)
    if r is None: return None
    g = r[1]; fit = [s for s in h.SEL if all((c := h.cells(x, s)) is not None and (c == m).all() for x, _, m in g[:3])]; x, _, m = g[3]
    if not fit: return None
    lab, n = h.things(x, np.bincount(x.ravel(), minlength=10).argmax()); z = [(lab == i).sum() for i in range(1, n + 1)]; return job, r, fit, bool(n) and bool(((lab == int(np.argmax(z)) + 1) == m).all()), float(np.mean([(c := h.cells(x, s)) is not None and bool((c == m).all()) for s in fit])), h.prepare.by_colour(g)
if __name__ == "__main__":
    with h.prepare.Procs(24) as w: R = [r for n, p in h.pools.items() for r in w.map(one, [(n, t) for t in range(len(p))], chunksize=20) if r]
    out = dict(tasks=[r[1] for r in R], fit=[r[2] for r in R], **{"always the largest": 100 * np.mean([r[3] for r in R]), "a fitting library choice": 100 * np.mean([r[4] for r in R]), "the colours marked in the shown pairs": 100 * np.mean([r[5] for r in R])}); pickle.dump(out, open(H0 + "/gate_held.pkl", "wb")); print(len(R), {k: round(v, 1) for k, v in out.items() if isinstance(v, (float, np.floating))}, "different ids", len({r[1][0] for r in R}))
