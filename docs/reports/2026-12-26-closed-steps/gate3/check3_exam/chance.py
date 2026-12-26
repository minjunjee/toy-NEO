"""chance.py   (processor, a minute)  Can the new limits of gate 3 be met by chance, or by codes that tell only a few sorts of choice apart?  -> logs/chance.txt
Planted readers: a code is one choice of the library (it marks these cells, whatever the task wants), a reader has k of them. A task reads that one of the k codes that marks its own shown pictures best (likeness of the cells), so a reader with few codes groups the tasks as well as so few codes can.
The k choices: greedy (each next one makes the most tasks right), or drawn by lot. Looked at: (b) same first code, two real tasks with a common practised word / with nothing in common, and (c) one fixed code a word, marks right on new pictures. Then codes given out at random with the use the codes had at 1,855 updates."""
import sys, os, pickle, random, collections, itertools, json, numpy as np
os.environ["OMP_NUM_THREADS"] = "1"; sys.dont_write_bytecode = True; H = os.path.dirname(os.path.abspath(__file__)); C = H + "/../../final/arc"; sys.path.insert(0, H); from choices import word, cells, REAL, ALL, ops
G = pickle.load(open(C + "/gate_held.pkl", "rb")); P = pickle.load(open(H + "/practice.pkl", "rb")); E = pickle.load(open(H + "/exam3.pkl", "rb")); held = set(P["held"]); practised = {word(s) for s in P["choices"]}
def marks(x): v = ops.View(x); return np.stack([np.zeros(x.size, bool) if (c := cells(v, s)) is None else c.ravel() for s in REAL])
def like(a, m): return (a & m).sum(1) / np.maximum((a | m).sum(1), 1)
fit = [{word(s) for s in f} for f in G["fit"]]; n = len(fit); L = np.zeros((n, len(REAL))); R = np.zeros((n, len(REAL)), bool)
for i, (_, g) in enumerate(G["tasks"]):
    M = [marks(x) for x, _, _ in g[:4]]; L[i] = np.mean([like(M[j], g[j][2].ravel()) for j in range(3)], 0); R[i] = (M[3] == g[3][2].ravel()).all(1)
N = {}
for w, T in E["tasks"].items():
    N[w] = np.array([(marks(x := E["pictures"][p[0]][p[1][o[-1]]]) == cells(ops.View(x), s).ravel()).all(1) for s, p, o, d in T])      # tasks x choices: does this code mark the asked picture right?
FORMS = collections.defaultdict(list); [FORMS[word(z)].append(z) for z in REAL]; ANY = {}      # right if the code marks what one of the word's forms marks here: what gate3.py counts for the limit
for w, T in E["tasks"].items():
    X = []
    for s, p, o, d in T: x = E["pictures"][p[0]][p[1][o[-1]]]; M = marks(x); f = [REAL.index(z) for z in (FORMS[w] if "=" not in s else [s])]; X.append(np.logical_or.reduce([(M == M[k]).all(1) for k in f if M[k].any()]))
    ANY[w] = np.array(X)
i, j = np.tril_indices(n, -1); free = np.array(["a colour" not in f for f in fit]); common = [fit[a] & fit[b] - {"a colour"} for a, b in zip(i, j)]; both = free[i] & free[j]; none = np.array([not fit[a] & fit[b] for a, b in zip(i, j)]); W = np.array([bool(c & practised) for c in common]); Hd = np.array([bool(c) and c <= held for c in common])
sets = {"practised word": both & W, "held word only": both & Hd, "nothing in common": both & none}
def b(code): same = code[i] == code[j]; return {k: round(100 * float(same[v].mean()), 1) for k, v in sets.items()}
if __name__ == "__main__":
    print("real tasks", n, "| no colour names the choice:", int(free.sum()), "| pairs of these", {k: int(v.sum()) for k, v in sets.items()}, "| the same over all 402", {k: int(v.sum()) for k, v in (("practised word", W), ("held word only", Hd), ("nothing in common", none))})
    tasks_of = lambda q: [k for k in range(n) if free[k] and q(fit[k])]; print("tasks without a colour name: with a practised word", len(tasks_of(lambda f: f & practised)), "| only held words", len(tasks_of(lambda f: f and f <= held)), "| neither", len(tasks_of(lambda f: not f & practised and not f <= held)))
    ws = [w for w in N if w in practised and w != "a colour"]; best = {w: (REAL[N[w].mean(0).argmax()], round(100 * N[w].mean(0).max(), 1)) for w in N}; print("(c) one code a word that marks the best single form of it:", best, "| mean over the practised words without colour", round(np.mean([best[w][1] for w in ws]), 1), "| held words", round(np.mean([best[w][1] for w in held]), 1))
    def table(ks): c = np.array(ks); code = L[:, c].argmax(1); return b(code), round(100 * R[np.arange(n), c[code]].mean(), 1), round(np.mean([100 * N[w][:, c].mean(0).max() for w in ws]), 1), round(np.mean([100 * N[w][:, c[N[w][:, c].mean(0).argmax()]].mean() >= 70 for w in ws]) * len(ws))
    from choices import same_task; K = [{same_task(x) for x, _, _ in g} for _, g in G["tasks"]]; kin = np.array([bool(K[a] & K[b]) for a, b in zip(i, j)]); print("pairs of the 402 that share a picture up to turning and colours:", int(kin.sum()), {k: int((kin & v).sum()) for k, v in sets.items()})
    greedy = []; left = np.ones(n, bool)
    for k in range(1, 40):
        q = max((z for z in range(len(REAL)) if z not in greedy and "=" not in REAL[z]), key=lambda z: (sum(100 * np.max(N[w][:, greedy + [z]].mean(0)) for w in ws)) + 1e-3 * (R[:, z] & left).sum()); greedy.append(q); left &= ~R[:, q]
        if k in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 39): print(f"greedy {k:2d} codes: same code, marks right on the 402, (c) mean, words at 70 or more, (c) in one of the word's forms:", *table(greedy), round(np.mean([100 * ANY[w][:, greedy].mean(0).max() for w in ws]), 1), "| last", REAL[q])
    r = random.Random(0); plain = [z for z, s in enumerate(REAL) if "=" not in s]
    for k in (2, 3, 5, 8, 12, 20): X = [table(r.sample(plain, k)) for _ in range(60)]; print(f"{k:2d} codes by lot, 60 times: practised word", np.percentile([x[0]["practised word"] for x in X], (5, 50, 95)).round(1).tolist(), "nothing", np.percentile([x[0]["nothing in common"] for x in X], (5, 50, 95)).round(1).tolist(), "| (b) >= 15 and >= 3 x met in", sum(x[0]["practised word"] >= 15 and x[0]["practised word"] >= 3 * x[0]["nothing in common"] for x in X), ", and nothing in common <= 5 in", sum(x[0]["practised word"] >= 15 and x[0]["practised word"] >= 3 * x[0]["nothing in common"] and x[0]["nothing in common"] <= 5 for x in X), "of 60 | (c) mean", np.percentile([x[2] for x in X], (5, 50, 95)).round(1).tolist())
    g = np.random.default_rng(0)
    for name, top in (("as at 1,855 updates (the commonest code 12.2%, 85 codes)", .122), ("30% on one code", .30)):
        p = 1 / np.arange(1, 86) ** .7; p = p / p.sum() * (1 - top); p = np.r_[top, p[1:] / p[1:].sum() * (1 - top)]; X = [b(g.choice(len(p), n, p=p)) for _ in range(500)]; a, z = (np.array([x[k] for x in X]) for k in ("practised word", "nothing in common")); h = np.array([x["held word only"] for x in X])
        print("codes by lot,", name, "| practised word", np.percentile(a, (2.5, 50, 97.5)).round(1).tolist(), "held", np.percentile(h, (2.5, 50, 97.5)).round(1).tolist(), "nothing", np.percentile(z, (2.5, 50, 97.5)).round(1).tolist(), "ratio", np.percentile(a / z, (2.5, 50, 97.5)).round(2).tolist(), "highest", round(float((a / z).max()), 2), "| held ratio", np.percentile(h / z, (2.5, 50, 97.5)).round(2).tolist())
