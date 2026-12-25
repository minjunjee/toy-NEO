"""The finished runs' own single answers (mdl_primitives.py), split by operation: the two flips, the half turn, the four turns that share one spelling (1, 3 quarter turns; 6, 7 diagonal flips), exchanges.
usage: by_turn.py <x-primitives.json> ..      95% intervals: tasks drawn again, 4,000 times. Only reads."""
import json, sys, collections, numpy as np
G = {"turn 1": "four turns", "turn 3": "four turns", "turn 6": "four turns", "turn 7": "four turns", "turn 2": "half turn", "turn 4": "two flips", "turn 5": "two flips"}
def share(v):
    t = collections.defaultdict(list); [t[a].append(b) for a, b in v]; n, k = np.array([len(x) for x in t.values()]), np.array([sum(x) for x in t.values()]); i = np.random.default_rng(0).integers(0, len(n), (4000, len(n)))
    lo, hi = np.percentile(100 * k[i].sum(1) / n[i].sum(1), (2.5, 97.5)); return f"{100 * k.sum() / n.sum():5.1f} [{lo:4.1f}, {hi:4.1f}] of {n.sum()} in {len(n)} tasks"
for f in sys.argv[1:]:
    d = json.load(open(f)); rows = d[next(k for k in d if k.startswith("rows, put in"))]; c = collections.defaultdict(list)
    for task, grid, op, met, same, program, right in rows:
        if op and program in ("its codes beside", "another operation's codes beside", "the changed task's own program"):
            lab = "met" if met == "met" else "never met, strictly" if not same else None
            if lab: [c[lab, g, program].append((task, right)) for g in ({G.get(op, "exchanges")} | ({"all turns"} if op in G else set()))]
    print(f.split("/")[-1])
    for k in sorted(c): print("  ", *(x.ljust(34 if i == 2 else 20) for i, x in enumerate(k)), share(c[k]))
