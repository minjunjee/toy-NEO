"""near.py   Practised pictures that are an exam picture up to the empty border: how large; and practised tasks whose marks are ALL the largest things (ties), by word"""
import pickle, collections, numpy as np; from check import *
if __name__ == "__main__":
    R = pickle.load(open(A + "/out/judged.pkl", "rb")); G = pickle.load(open(F + "/gate_held.pkl", "rb")); Q = pickle.load(open(F + "/squares.pkl", "rb")); D = pickle.load(open(F + "/data.pkl", "rb")); ex = [x for _, g in [*G["tasks"], *D["held"]] for x, _, _ in g] + [x for g in Q["tasks"].values() for x, _, _ in g]
    with Pool(8) as w: E = {c for _, b in w.map(both, [ex[i:i + 50] for i in range(0, len(ex), 50)]) for c in b}
    big = lambda c: len(c[1]) >= 9 and len(set(c[1])) > 1; hit = [(r["task"], p[0]) for r in R for p in r["trimmed"] if p in E and big(p)]; n = sum(len(r["trimmed"]) for r in R)  # noqa: E731
    print(len(hit), "of", n, "practised pictures; cells inside the border:", sorted(collections.Counter(a * b for _, (a, b) in hit).items()), "different training tasks", len({t for t, _ in hit}))
    z = [r for r in R if any(q[0] in ("*all largest", "largest", "*biggest box") for q in r["other names"])]; print(len(z), collections.Counter(r["word"] for r in z))
    t = collections.Counter((r["word"], r["turned"]) for r in R if r["word"] in SIDE); print(t)
    W = [r["word"] for r in R if "names" not in r]; T = [r["turned"] for r in R if "names" not in r]; i, j = np.triu_indices(len(W), 1); W, T = np.array(W), np.array(T); a, b = W[i] == W[j], T[i] == T[j]; print("pairs the log calls the same word:", a.sum(), "of these another word as shown:", (a & ~b).sum(), "| pairs called other words that are the same as shown:", (~a & b).sum(), "of", (~a).sum())
