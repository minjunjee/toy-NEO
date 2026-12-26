"""words.py <half|whole>  (processor) What each first code marks, in the library's words. -> table, and cells_<name>.pkl"""
import sys, os, pickle, collections, numpy as np
os.environ["OMP_NUM_THREADS"] = "1"; WAY = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); C = HERE + "/../final"; sys.path[:0] = [C + "/arc", C + "/paper"]
import held_nameable as h
R = pickle.load(open(f"{HERE}/meaning_{WAY}.pkl", "rb")); G = pickle.load(open(C + "/arc/gate_held.pkl", "rb")); D = pickle.load(open(C + "/arc/data.pkl", "rb"))
sets = {"nameable": [g for _, g in G["tasks"]], "usual": [g for _, g in D["held"][:400]]}
sets = {k: v for k, v in sets.items() if k in R}; SEL = h.SEL
def cells(x): return [None if c is None else c.ravel() for c in (h.cells(x, s) for s in SEL)]
def one(g): return [cells(x) for x, _, _ in g[:4]]
if __name__ == "__main__":
    word = lambda s: s.split("|", 1)[1] if s[0] in "om" else s  # noqa: E731
    hit = np.zeros((256, len(SEL))); seen = np.zeros(len(SEL)); info = {}; empty = np.zeros(256); every = np.zeros(256); npic = 0
    with h.prepare.Procs(24) as w:
        for name, T in sets.items():
            cs = list(w.map(one, T, chunksize=8)); M = R[name]["marks"]; info[name] = cs
            for i, g in enumerate(T):
                for j in range(4):
                    x = g[j][0]; m = np.unpackbits(M[4 * i + j], axis=0, count=x.size).astype(bool); fig = x.ravel() != np.bincount(x.ravel(), minlength=10).argmax(); npic += 1; empty += ~m.any(0); every += (m == fig[:, None]).all(0)
                    for k, c in enumerate(cs[i][j]):
                        if c is None or not c.any() or c.sum() == fig.sum(): continue
                        seen[k] += 1; hit[:, k] += (m == c[:, None]).all(0)
    pickle.dump(info, open(f"{HERE}/cells.pkl", "wb")); share = 100 * hit / seen; o = np.concatenate([R[n]["own"][:, 0] for n in sets]); use = np.bincount(o, minlength=256)
    print("pictures", npic, "| a code marks nothing on average in", round(100 * empty.mean() / npic, 1), "%")
    best = share.argmax(1); L = collections.defaultdict(list)
    for z in np.argsort(-use)[:60]: k = best[z]; print(f"code {z:3d} read by {use[z]:3d} tasks | best word {word(SEL[k]):28s} {share[z, k]:5.1f}% of {int(seen[k])} pictures | nothing {100 * empty[z] / npic:4.1f}% everything {100 * every[z] / npic:4.1f}% | next", [(word(SEL[q]), round(share[z, q])) for q in np.argsort(-share[z])[1:4]])
    for z in range(256):
        if use[z] and share[z, best[z]] >= 50: L[word(SEL[best[z]])].append(int(z))
    print("codes that are read and mark one word's cells on half of the pictures or more:", {k: v for k, v in L.items()}); print("best code for every word:"); 
    for k in np.argsort(-share.max(0)): print(f"  {SEL[k]:28s} pictures {int(seen[k]):4d}  best code {share[:, k].max():5.1f}%")
