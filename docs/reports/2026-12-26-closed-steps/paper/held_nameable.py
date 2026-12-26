"""Counted: held BARC tasks (never in many.txt) that pass the conditions of prepare.py and whose marks a library choice names on the three shown pairs; the constant guess 'always the largest thing' on them"""
import sys, os, numpy as np, random, collections
os.environ["OMP_NUM_THREADS"] = "1"; H0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H0 + "/../arc")
import prepare
from rule import things
from more_tasks import Pool
P = prepare.P; pools = {n: Pool(P, f"{P}/{n}.txt") for n in ("held_old", "held_seeds")}; prepare.pools.update(pools)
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
def one(job):
    try: r = prepare.one(job)
    except Exception: return None
    if r is None: return 0, 0, 0, 0
    g = r[1]; fit = [s for s in SEL if all((c := cells(x, s)) is not None and (c == m).all() for x, _, m in g[:3])]; x, _, m = g[3]; lab, n = things(x, np.bincount(x.ravel(), minlength=10).argmax()); z = [(lab == i).sum() for i in range(1, n + 1)]
    return 1, bool(fit), bool(fit) and all("=" in s.split("|", 1)[-1] for s in fit), bool(fit) and ((lab == int(np.argmax(z)) + 1) == m).all()
if __name__ == "__main__":
    many = set(open(P + "/many.txt").read().split("\n"))
    with prepare.Procs(24) as w:
        for n, p in pools.items():
            R = [r for r in w.map(one, [(n, t) for t in range(len(p))], chunksize=20) if r]; a = np.array(R).sum(0); print(n, len(p), "tasks, also in many.txt:", len(many & set(p.ids)), "| usable", a[0], "| nameable", a[1], "of these by a colour only", a[2], "| always the largest right in", round(100 * a[3] / max(1, a[1]), 1), "% of the nameable")
