"""Counted: of the ARC training tasks (and the demonstrations of the evaluation tasks) that the list would train on, how many have marks that one of the library's 70 choices names on every pair? How many tasks share a choice?"""
import sys, os, json, glob, random, collections, numpy as np
H0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H0 + "/../arc"); from rule import changed; from paste import edited
M = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks/final/marks"; sys.path.insert(0, M); os.chdir(M)
from hand import *
from multiprocessing import Pool
SEL = [o[1] for o in OPS if o[0] == "erase"]; SEL = [s for s in SEL if s.split("|")[-1] not in ("any", "figure", "=0")]
def one(f):
    P = json.load(open(f))["train"]; ps = [(np.array(p["input"], np.int8), np.array(p["output"], np.int8)) for p in P]
    if any(x.shape != y.shape for x, y in ps): return None
    ms = [changed(x, y) for x, y in ps]
    for (x, _), m in zip(ps, ms):
        fig = x != np.bincount(x.ravel(), minlength=10).argmax()
        if not m.any() or m.sum() == fig.sum(): return None
    fit = []
    for s in SEL:
        ok = True
        for (x, _), m in zip(ps, ms):
            try: ts = ops.View(x).which(s)
            except Exception: ts = None
            if ts is None: ok = False; break
            c = np.zeros(x.size, bool)
            for t in ts: c[t.cells] = True
            if not (c == m.ravel()).all(): ok = False; break
        if ok: fit.append(s)
    tw = np.mean([any(edited(x, y, m, x, random.Random(i), 1., 0.)[2].any() for i in range(5)) for (x, y), m in zip(ps, ms)])
    return os.path.basename(f)[:-5], fit, tw, max(x.size for x, _ in ps), len(ps)
if __name__ == "__main__":
    for part in ("training", "evaluation"):
        with Pool(20) as w: r = [q for q in w.map(one, sorted(glob.glob(f"/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/{part}/*.json"))) if q]
        named = [q for q in r if q[1]]; K = collections.Counter(s.split("|", 1)[1] if s[0] in "om" else s for q in named for s in {(s.split("|", 1)[1] if s[0] in "om" else s) for s in q[1]})
        print(part, "in the list:", len(r), "| marks named by one of", len(SEL), "choices on every pair:", len(named), "| a twin fits in at least half of the pairs", sum(q[2] >= .5 for q in r), "| pictures over 196 cells", sum(q[3] > 196 for q in r)); print("   choice: tasks", K.most_common(14))
        if part == "training": print("   ", [(q[0], q[1][:2]) for q in named])
