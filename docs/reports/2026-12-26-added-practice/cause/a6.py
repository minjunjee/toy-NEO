"""Reason (e): size. The first wrong token: a colour, a mark that was due (the answer goes on too long), a colour that was due (it stops too soon). And the loss by size of the answer."""
from an import *
CELLS = np.array([len(q["y"]) * len(q["y"][0]) for q in Q]); INC = np.array([len(q["x"]) * len(q["x"][0]) for q in Q])
for e in (100, 200, 330):
    for r in ("plain", "six", "replaced", "added", "vector"):
        z = load(r, e)
        if z is None: continue
        print(f"{r:9} e{e}", " | ".join(f"{s}: first error in a colour {100*by_task(z['kind']==1, s).mean():.1f}, too long {100*by_task(z['kind']==2, s).mean():.1f}, too short {100*by_task(z['kind']==3, s).mean():.1f}, size share of the errors {100*np.isin(z['kind'][SET==s],(2,3)).sum()/(z['kind'][SET==s]>0).sum():.1f}" for s in ("loo", "new", "test")))
print("\nchange against plain by the size of the asked INPUT (thirds of the tasks of the set)")
for e in (100, 200, 330):
    for r in ("six", "replaced", "added"):
        z, p = load(r, e), load("plain", e)
        if z is None: continue
        for s in ("loo", "few", "new", "test"):
            size = by_task(INC, s); d = by_task(z["right"], s) - by_task(p["right"], s); a, b = np.quantile(size, (1/3, 2/3))
            print(f"{r:9} e{e} {s:5}", "  ".join(f"{n} {show(d[m])}" for n, m in ((f"to {a:.0f} cells", size <= a), (f"to {b:.0f}", (size > a) & (size <= b)), ("larger", size > b))))
