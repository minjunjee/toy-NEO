"""Counted on the 400 held BARC tasks and the hand-made ones: what stands in the way of step 1? How large are the asked pictures, how many cells are marked, is the rule's choice one a library word names?"""
import sys, os, pickle, numpy as np, collections
H0 = os.path.dirname(os.path.abspath(__file__)); D = pickle.load(open(H0 + "/../arc/data.pkl", "rb"))["held"]
M = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks/final/marks"; sys.path.insert(0, M); os.chdir(M)
from hand import *
SEL = [o[1] for o in OPS if o[0] == "erase"]; SEL = [s for s in SEL if s.split("|")[-1] not in ("any", "figure", "=0")]
def cells(x, s):
    try: ts = ops.View(x).which(s)
    except Exception: return None
    if ts is None: return None
    c = np.zeros(x.size, bool)
    for t in ts: c[t.cells] = True
    return c.reshape(x.shape)
n = named = asked = 0; K = collections.Counter()
for _, g in D:
    fit = [s for s in SEL if all((c := cells(x, s)) is not None and (c == m).all() for x, _, m in g[:3])]; n += 1; named += bool(fit)
    if fit: x, _, m = g[3]; right = [((c := cells(x, s)) is not None and (c == m).all()) for s in fit]; asked += np.mean(right)
    for s in {f.split("|", 1)[-1] for f in fit}: K[s] += 1
print(n, "held tasks; marks of the three shown pairs named by a library choice:", named, "; a choice drawn among those that fit marks the asked picture rightly:", round(100 * asked / n, 1), "% of all tasks"); print(K.most_common(12)); print("cells", np.mean([g[3][0].size for _, g in D]), "marked share", np.mean([g[3][2].mean() for _, g in D]))
