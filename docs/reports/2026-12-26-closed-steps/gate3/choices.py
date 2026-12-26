"""choices.py   (processor, 24 processes, about a minute)  Every simple choice of the project's library on every picture that may be used. Nothing is decided here, only counted.  -> choices.pkl
A choice is a selection of the library ("o4|*|largest"); its word is the same in all forms ("largest" of o4, o8, m8); a choice by colour is ONE word, "a colour".
train   the training tasks of data.pkl of which no grid, input or answer, is a grid of an exam up to turning and colour names (squares.pkl, gate_held.pkl, held of data.pkl)
new     the pictures of the held tasks (gate_held.pkl, held of data.pkl), for the exam only, never for the practice
A choice is kept on a task if it is REAL on 4 pictures or more: it marks something, not everything, and no ground (one colour is the commonest, else the ground would hang on the colours' names). Kept with it, for each of these pictures: its cells, the cells its rays paint (h and v, over ground until something is met), and on which
of them each other choice of the library marks the same (`rivals`). A question is asked only if on its shown pictures no choice of ANOTHER word marks the same (so the word, and colour or none, are told without doubt),
and every other form of the same word that does marks the asked ones the same too (but for 5 of 2,880 drawn tasks, 0.2%: `few` leaves out a form whose pictures are among another form's. The word is told in these as well)."""
import sys, os, pickle, itertools, collections, numpy as np
os.environ["OMP_NUM_THREADS"] = "1"; sys.dont_write_bytecode = True; H = os.path.dirname(os.path.abspath(__file__)); C = H + "/../../final/arc"; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import bank, ops
ALL = [o[1] for o in bank._OPS if o[0] == "erase"]; REAL = [s for s in ALL if s.split("|")[-1] not in ("any", "figure", "=0")]      # as in squares.py
def word(s): return "a colour" if "=" in s else s.split("|", 1)[1] if s[0] in "om" else s      # as WORD in gate2.py
def cells(v, s):
    ts = v.which(s)
    if ts is None: return None
    c = np.zeros(v.g.size, bool)
    for t in ts: c[t.cells] = True
    return c.reshape(v.g.shape)
def same_task(g):
    """a grid without its turn and without its colour names"""
    best = None
    for t in ops.TURNS:
        a = t(g); _, first, back = np.unique(a.ravel(), return_index=True, return_inverse=True); k = bytes(a.shape) + np.argsort(np.argsort(first))[back.ravel()].astype(np.uint8).tobytes(); best = k if best is None or k < best else best
    return best
def splits(n):
    """(shown, asked) as bit sets: 2 or 3 shown, 2 asked"""
    return [(sum(1 << i for i in a), sum(1 << i for i in b)) for k in (2, 3) if k + 2 <= n for a in itertools.combinations(range(n), k) for b in itertools.combinations([i for i in range(n) if i not in a], 2)]
def tells(shown, asked, rivals): return not any(shown & ~r == 0 for r in rivals[0]) and not any(shown & ~r == 0 and asked & ~r for r in rivals[1])      # rivals: other words, other forms of the word
def grids(g): return {same_task(a) for x, y, _ in g for a in (x, y)}
def pictures(g): return {same_task(x) for x, _, _ in g}
def one(g):
    V = [ops.View(x) for x, _, _ in g]; fine = [(n := np.bincount(x.ravel(), minlength=10)).argmax() == v.bg and (n == n.max()).sum() == 1 for (x, _, _), v in zip(g, V)]; M = {s: [cells(v, s) if f else None for v, f in zip(V, fine)] for s in ALL}; out = []
    for s in REAL:
        use = [i for i, (v, c) in enumerate(zip(V, M[s])) if c is not None and c.any() and not (c & ~v.fig).any() and c.sum() < v.fig.sum()]
        if len(use) < 4: continue
        alike = lambda t: sum(1 << k for k, i in enumerate(use) if M[t][i] is not None and (M[t][i] == M[s][i]).all()); full = (1 << len(use)) - 1  # noqa: E731
        few = lambda R, drop: [r for r in R if bin(r).count("1") > 1 and r != drop and not any(r != q != drop and r & ~q == 0 for q in R)]; riv = (few({alike(t) for t in ALL if word(t) != word(s)}, None), few({alike(t) for t in ALL if t != s and word(t) == word(s)}, full))  # noqa: E731
        good = [tells(a, b, riv) for a, b in splits(len(use))]
        if not any(good): continue
        ray = {}
        for d in "hv": ray[d] = [V[i].where(V[i].which(s), f"ray:{d}:until")[0] & ~V[i].fig for i in use]
        out.append((s, use, riv, float(np.mean(good)), [np.packbits(M[s][i]) for i in use], {d: [np.packbits(m) for m in r] if all(m.any() for m in r) else None for d, r in ray.items()}))
    return out
if __name__ == "__main__":
    from multiprocessing import Pool
    os.nice(10); D = pickle.load(open(C + "/data.pkl", "rb")); G = pickle.load(open(C + "/gate_held.pkl", "rb")); Q = pickle.load(open(C + "/squares.pkl", "rb")); T = [g for _, g in D["train"]]; held = {n: g for n, g in [*D["held"], *G["tasks"]]}
    with Pool(24) as w:
        exam = set().union(*w.map(grids, [*held.values(), *Q["tasks"].values()], chunksize=16)); mine = w.map(grids, T, chunksize=16); no = [bool(a & exam) for a in mine]; seen = set().union(*w.map(pictures, T, chunksize=16)); new = {n: g for (n, g), p in zip(held.items(), w.map(pictures, list(held.values()), chunksize=16)) if not p & seen}
        print(len(exam), "different grids in the exams;", sum(no), "of", len(T), "training tasks have one of them and are left out; held tasks", len(held), "of these without a training picture", len(new), flush=True)
        ids = [i for i, n in enumerate(no) if not n]; train = [(i, *r) for i, rs in zip(ids, w.map(one, [T[i] for i in ids], chunksize=8)) for r in rs]; names = sorted(new); fresh = [(n, *r) for n, rs in zip(names, w.map(one, [new[n] for n in names], chunksize=8)) for r in rs]
    pickle.dump(dict(train=train, new=fresh, pictures={n: [x for x, _, _ in new[n]] for n in names}, left_out=[i for i, n in enumerate(no) if n]), open(H + "/choices.pkl", "wb")); a, b, d = (collections.Counter(word(r[1]) for r in v) for v in (train, fresh, [r for r in train if r[-1]["h"] or r[-1]["v"]]))
    print(len(train), "couples of a choice and a training task,", len({r[0] for r in train}), "tasks;", len(fresh), "with a held task"); f = collections.Counter(r[1] for r in train); f2 = collections.Counter(r[1] for r in fresh)
    for q in sorted({word(s) for s in REAL}, key=lambda q: -a[q]): print(f"  {q:26s} training {a[q]:6d}  of these with rays {d[q]:6d}  new pictures {b[q]:5d} |", {s: (f[s], f2[s]) for s in REAL if word(s) == q} if "colour" not in q or "odd" in q or "most" in q else "")
