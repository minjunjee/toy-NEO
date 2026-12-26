"""The small world with 70% of its choose-and-do rules given a choice of their own.   python -B private_choices.py  -> data/world.npz, rules.json, things.npz, squares.npz
The 101 trained rules of the first world (18 choices that 3 to 9 rules share) and the 73 private rules stay, task by task. Added: 236 rules "choice x deed" whose choice occurs in no other rule: a yes/no function of two plain properties of a thing.
So 30% of the choose-and-do tasks have a common choice, as 28.5% of the BARC tasks have one that a library of 70 can name. The deeds are the 22 common ones. The exam (squares, new tasks) is that of the first world."""
import json, itertools, numpy as np
from multiprocessing import Pool
import world as w
PLAIN = {"hole": lambda t, n: t["hole"], "at the border": lambda t, n: t["border"], "solid": lambda t, n: t["rect"], "5 cells or more": lambda t, n: t["size"] >= 5, "3 cells or fewer": lambda t, n: t["size"] <= 3,
         "left half": lambda t, n: t["box"][2] + t["box"][3] < n - 1, "upper half": lambda t, n: t["box"][0] + t["box"][1] < n - 1, "wide": lambda t, n: t["box"][3] - t["box"][2] > t["box"][1] - t["box"][0],
         "tall": lambda t, n: t["box"][3] - t["box"][2] < t["box"][1] - t["box"][0], "odd colour": lambda t, n: t["colour"] % 2 == 1, "colour to 4": lambda t, n: t["colour"] <= 4, "colour 3, 6 or 9": lambda t, n: t["colour"] % 3 == 0,
         "even size": lambda t, n: t["size"] % 2 == 0, "in the middle": lambda t, n: t["box"][0] > 1 and t["box"][2] > 1 and t["box"][1] < n - 2 and t["box"][3] < n - 2}
JOIN = {"and": lambda a, b: a and b, "or": lambda a, b: a or b, "but not": lambda a, b: a and not b, "or not": lambda a, b: a or not b}
def chosen(c, f, n): a, j, b = c; t = [bool(JOIN[j](PLAIN[a](q, n), PLAIN[b](q, n))) for q in f]; return tuple(t) if 0 < sum(t) < len(t) else None
def make(job):
    c, d, tasks, seed = job; rng = np.random.default_rng(seed); X, Y, S = [], [], []; tries = 0
    while len(X) < tasks:
        x, y, s = [], [], []; rivals = np.zeros(len(w.WHICH), int); rivald = np.zeros(len(w.DO), int)
        while len(x) < w.PAIRS:
            tries += 1
            if tries > 400 * tasks: return None
            n, th = w.scene(rng)
            if len(th) < 3: continue
            f = w.features(n, th); sel = chosen(c, f, n)
            if sel is None: continue
            g, o = w.draw(n, th), w.act(n, th, f, sel, d)
            if (g == o).all(): continue
            rw = np.array([k == sel for k in w.choices(f)]); rd = np.array([(w.act(n, th, f, sel, e) == o).all() for e in range(len(w.DO))]); rd[d] = False
            if (rivals + rw).max() > 2 or (rivald + rd).max() > 2: continue                 # no common choice and no other deed fits three pairs
            rivals += rw; rivald += rd; m = np.zeros((w.N, w.N), bool)
            for q, k in zip(th, sel): m |= q[0] & k
            x.append(g); y.append(o); s.append(m)
        X.append(x); Y.append(y); S.append(s)
    return np.array(X, np.uint8), np.array(Y, np.uint8), np.array(S, bool)
if __name__ == "__main__":
    old = dict(np.load("../small/data/world.npz")); R = json.load(open("../small/data/rules.json")); rules = R["rules"]; rng = np.random.default_rng(11); per, new = 200, 12
    C = [(a, j, b) for a, b in itertools.combinations(PLAIN, 2) for j in JOIN] + [(b, "but not", a) for a, b in itertools.combinations(PLAIN, 2)]
    probe = []; r2 = np.random.default_rng(1)
    while len(probe) < 400:
        n, th = w.scene(r2)
        if len(th) >= 3: f = w.features(n, th); probe.append((f, n))
    sig = {}
    for c in C:
        v = tuple(chosen(c, f, n) for f, n in probe); ok = sum(q is not None for q in v)
        if ok >= 120: sig.setdefault(v, c)
    keys = list(sig); keep = []
    for i in rng.permutation(len(keys)):                                                     # two choices that agree on nearly every picture count as one
        v = keys[i]
        if all(sum(a == b for a, b in zip(v, k) if a is not None and b is not None) < .8 * sum(a is not None and b is not None for a, b in zip(v, k)) for k in keep): keep.append(v)
    names = [sig[k] for k in keep]; print(len(C), "functions,", len(keys), "different and useful,", len(names), "clearly different"); names = names[:260]
    jobs = []
    for i, c in enumerate(names): d = int(rng.integers(len(w.DO))); jobs.append((c, d, per + new, 50000 + i))
    with Pool(24) as pool: got = pool.map(make, jobs, chunksize=1)
    out = {k: [v] for k, v in old.items()}; n = len(rules); added = 0
    for (c, d, _, _), g in zip(jobs, got):
        if g is None or added == 236: continue
        x, y, s = g; rules.append(dict(which=-2, do=d, held=False, name=" ".join(c) + ": " + w.DO[d], own_choice=c)); i = n + added; added += 1
        out["train_x"].append(x[:per]); out["train_y"].append(y[:per]); out["train_rule"].append(np.full(per, i)); out["new_x"].append(x[per:]); out["new_y"].append(y[per:]); out["new_sel"].append(s[per:]); out["new_rule"].append(np.full(new, i))
    out = {k: np.concatenate(v) for k, v in out.items()}; np.savez_compressed("data/world.npz", **out); json.dump(R, open("data/rules.json", "w")); print(added, "rules with a choice of their own;", len(out["train_x"]), "training tasks,", len(old["train_x"]), "before")
    x, y = out["new_x"][-12][0], out["new_y"][-12][0]; print(rules[-1]["name"]); print(w.show(x, y))
