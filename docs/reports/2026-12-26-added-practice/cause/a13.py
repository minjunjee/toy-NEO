"""Gain of each run between two checkpoints, and practised less not practised: where does the distance open, and does it ever close?"""
from an import *
P = [(0, 50), (50, 150), (150, 250), (250, 330)]
R = lambda r, e, s: by_task(load(r, e)["right"], s) if e else 0 * by_task(load(r, 50)["right"], s)
for s in ("loo", "few", "new", "test"):
    print(s)
    for a, b in P:
        g = {r: R(r, b, s) - R(r, a, s) for r in ("plain", "six", "replaced", "added")}
        print(f"  epoch {a:3} to {b:3}: " + "  ".join(f"{r} {100*v.mean():5.1f}" for r, v in g.items()) + "   less the mean of plain and six: " + "  ".join(f"{r} {show(g[r] - (g['plain'] + g['six']) / 2)}" for r in ("replaced", "added")))
