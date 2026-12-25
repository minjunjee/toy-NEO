"""Counting only: are the lists of byhand.py also right on the 16 new grids of a training task? byhand_new.py <byhand file without .json>"""
import collections, json, sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import numpy as np, ops, bank as BK
OUT = Path(__file__).resolve().parent / "out"; H = json.loads((OUT / f"{sys.argv[1]}.json").read_text()); G = json.loads(next(Path("/home/minjun_dev/toy-NEO/scripts/arc/lists/cache").glob("grids-base-*.json")).read_text())
def run(g, l):
    g = np.asarray(g, np.int8)
    for o in l:
        g = BK.result(ops.View(g), tuple(o))
        if g is None: return None
    return g.tolist()
tab = collections.defaultdict(list)
for t, o in sorted(H.items()):
    n = min((int(n) for n, l in o.items() if n != "late" and l), default=0)
    if not n: continue
    ls = o[str(n)]; votes = [collections.Counter(str(run(p["input"], l)) for l in ls) for p in G["unseen"][t]]; ys = [str(p["output"]) for p in G["unseen"][t]]
    each = [sum(str(run(p["input"], l)) == y for p, y in zip(G["unseen"][t], ys)) for l in ls[:60]]; top = sum(v.most_common(1)[0][0] == y for v, y in zip(votes, ys)); tab[n].append((t, len(ls), max(each), top, len(ys)))
for n, v in sorted(tab.items()):
    print(f"length {n}: {len(v)} tasks; the commonest answer of the lists is right on {sum(x[3] for x in v)}/{sum(x[4] for x in v)} new grids; right on 8 of 16 or more in {sum(x[3] >= 8 for x in v)} tasks, some list is in {sum(x[2] >= 8 for x in v)}")
    for x in v: print("  ", *x)
