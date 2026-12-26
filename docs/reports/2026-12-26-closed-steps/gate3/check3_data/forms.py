"""forms.py   choices.py says: every other form of the word that marks the shown pictures alike marks the asked ones alike too. Counted with the library itself, on what the loader drew and on the exam's tasks, before and after the repair of few()"""
import sys, pickle, os, itertools, numpy as np; A = os.path.dirname(os.path.abspath(__file__)); G3 = A + "/../gate3"; sys.path.insert(0, G3); import choices as C; from choices import ops, cells, word, REAL, ALL, tells; from multiprocessing import Pool
def broken(a):
    s, shown, asked = a; V = [ops.View(x) for x, _, _ in shown + asked]; M = [m for _, _, m in shown + asked]; k = len(shown); out = []
    for f in [f for f in ALL if f != s and word(f) == word(s)]:
        e = [(c := cells(v, f)) is not None and (c == m).all() for v, m in zip(V, M)]
        if all(e[:k]) and not all(e[k:]): out.append(f)
    return out
def riv(j):
    """rivals of the couple as choices.py makes them, and with all of its own word's forms kept"""
    s, use, X = j; V = [ops.View(x) for x in X]; M = {t: [cells(v, t) for v in V] for t in ALL if word(t) == word(s)}; r = [sum(1 << k for k in range(len(use)) if M[t][k] is not None and (M[t][k] == M[s][k]).all()) for t in M if t != s]; return [q for q in set(r) if bin(q).count("1") > 1 and q != (1 << len(use)) - 1]
if __name__ == "__main__":
    N = [(n[1], n[6][:n[4]], n[6][n[4]:]) for f in ("103", "1101", "2104", "3105") for ns in pickle.load(open(f"{A}/out/gate3_{f}_p8.pkl", "rb"))[1] for n in ns]
    P = pickle.load(open(G3 + "/practice.pkl", "rb")); D = [g for _, g in pickle.load(open(A + "/../../final/arc/data.pkl", "rb"))["train"]]; J = [(s, p[1], [D[p[0]][u][0] for u in p[1]]) for s, v in P["book"].items() for p in v]; old = [p[2] for v in P["book"].values() for p in v]
    with Pool(12) as w: B = w.map(broken, N, chunksize=50); R = w.map(riv, J, chunksize=100)
    print("drawn by the loader: another form fits the shown and misses an asked one:", sum(map(bool, B)), "of", len(B), [(n[0], b) for n, b in zip(N, B) if b][:6])
    lost = [i for i, (a, b) in enumerate(zip(old, R)) if set(b) - set(a[1])]; bad = tot = 0
    for i in lost:
        for a, b in C.splits(len(J[i][1])):
            if tells(a, b, old[i]): tot += 1; bad += not tells(a, b, (old[i][0], R[i]))
    print("written couples in which few() dropped a form:", len(lost), "of", len(J), "| of their allowed questions not told:", bad, "of", tot)
