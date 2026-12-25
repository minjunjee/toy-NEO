"""Never-trained tasks answered by reading: how much of the practised run's gain lies in tasks whose whole rule is one practised operation? CPU only."""
import pickle, sys, os
from pathlib import Path
from multiprocessing import Pool
import numpy as np
S = Path(__file__).resolve().parents[1]; T = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42/src"); sys.path[:0] = [str(T)]
import common, ops, bank as B, bank_practice as BP
p = BP.practice(); b = p.bank
prac = [int(i) for k in BP.DRAWN for i in p.members[k]]; held = [i for i in range(len(b.ops)) if i not in set(prac)]
Q = pickle.load(open(S / "added_practice/cause/lists.pkl", "rb")); U = [(n, q) for n, q in enumerate(Q) if q["key"][0] == "unseen"]
def turns_ok(P):
    """a turn or an exchange of two colours gives every pair"""
    for k in range(4):
        for f in (0, 1):
            if (k or f) and all(np.array_equal(np.rot90(x[:, ::-1] if f else x, k), y) for x, y in P): return True
    d = set()
    for x, y in P:
        if x.shape != y.shape: return False
        d |= {(int(u), int(v)) for u, v in zip(x[x != y], y[x != y])}
    m = {}
    for u, v in d: 
        if m.setdefault(u, v) != v: return False
    return len(m) == 2 and all(m.get(v) == u for u, v in m.items())
def kind(nq):
    n, q = nq; P = [(np.asarray(r["input"], np.int8), np.asarray(r["output"], np.int8)) for r in q["pairs"]] + [(np.asarray(q["x"], np.int8), np.asarray(q["y"], np.int8))]
    if turns_ok(P): return n, "practised"
    V = [ops.View(x) for x, _ in P]; got = "neither"
    for name, I in (("practised", prac), ("same words, never practised", held)):
        for i in I:
            for v, (_, y) in zip(V, P):
                try: r = B.result(v, b.ops[i])
                except Exception: r = None
                if r is None or not np.array_equal(r, y): break
            else: return n, name
    return n, got
if __name__ == "__main__":
    print(len(prac), "practised", len(held), "others", len(U), "questions", flush=True)
    with Pool(24) as pool: K = dict(pool.map(kind, U, chunksize=20))
    sys.path[:0] = [str(S / "added_practice/cause")]
    def get(r):
        for f in (S / f"added_practice/next/out/{r}-e330.npz", S / f"added_practice/cause/out/{r}-e330.npz"):
            if f.exists(): return np.load(f)["wrong"] == 0
    rng = np.random.default_rng(0); x = get("neo_on_arc_rearc_bank_all6_s42"); pickle.dump(K, open(S / "after_best/unseen_kinds.pkl", "wb"))
    for k in ("practised", "same words, never practised", "neither", None):
        N = np.array([n for n in K if k is None or K[n] == k]); line = [f"{k or 'all'}: {len(N)} questions, practised run {100 * x[N].mean():.1f}"]
        for r in ("neo_on_arc_rearc_all6_s42", "neo_on_arc_rearc_all6_s43", "neo_once_rearc"):
            d = x[N].astype(float) - get(r)[N]; m = d[rng.integers(0, len(N), (4000, len(N)))].mean(1); line.append(f"less {r} {100 * get(r)[N].mean():.1f}: {100 * d.mean():+.1f} [{100 * np.percentile(m, 2.5):.1f}, {100 * np.percentile(m, 97.5):.1f}]")
        print(" | ".join(line))
