"""CPU. The tasks for the trial at ARC size.  -> data.pkl
train  tasks of the pool of MANY (that run is trained on them); held  tasks no run was trained on (held_old.txt of the pool). Only tasks whose every pair keeps the size and in which the fixed rule marks some things, not all."""
import os, sys, pickle, random, collections, numpy as np
from multiprocessing import Pool as Procs
H = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, H)
from rule import changed, things
P = "/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_many_s42/pool"
os.environ.update(MDLARC_NEO_MORE_FROM=P, MDLARC_NEO_MORE_IDS=P + "/many.txt"); sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_many_s42/src")
from more_tasks import Pool
pools = dict(train=Pool(P, P + "/many.txt"), held=Pool(P, P + "/held_old.txt"))
def one(job):
    which, t = job; pool = pools[which]; kept = []
    for i in range(min(6, int(pool.many[t]))):
        p = pool.pair(t, i); x, y = np.array(p["input"], np.int8), np.array(p["output"], np.int8)
        if x.size > 196: return None
        m = changed(x, y)
        if m is None or not m.any(): return None
        fig = x != np.bincount(x.ravel(), minlength=10).argmax()
        if m.sum() == fig.sum(): return None
        kept.append((x, y, m))
    return (pool.ids[t], kept) if len(kept) >= 4 else None
def by_colour(g):
    """the cheapest rule for the marks: everything of the colours that were marked in the three shown pairs"""
    yes = set(); no = set()
    for x, y, m in g[:3]: b = np.bincount(x.ravel(), minlength=10).argmax(); yes |= set(x[m].tolist()); no |= set(x[(x != b) & ~m].tolist())
    x, y, m = g[3]; return bool((np.isin(x, list(yes - no)) == m).all())
if __name__ == "__main__":
    out = {}
    with Procs(22) as w:
        for which, n in (("held", 10**9), ("train", 60000)):
            jobs = [(which, t) for t in random.Random(0).sample(range(len(pools[which])), min(n, len(pools[which])))]; out[which] = [r for r in w.map(one, jobs, chunksize=40) if r]; print(which, len(jobs), "looked at,", len(out[which]), "kept", flush=True)
    out["held"] = out["held"][:400]; print("held: marks of the asked pair = all things of the colours marked in the shown pairs:", round(100 * np.mean([by_colour(g) for _, g in out["held"]]), 1), "%"); pickle.dump(out, open(H + "/data.pkl", "wb"))
