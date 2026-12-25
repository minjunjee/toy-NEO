"""What does each program of an accepted list do? It is run on 70 grids of the bank, and the operation whose hand-written answer it gives most often is its name. For the reader only; nothing else uses the names.
run.sh <run> <GPU> names.py     for a run that practised the bank, after write_lists.py all 400. Prints: program | operation, right/asked ; the next best | tasks that use it"""
from trained import *
a = arguments(__doc__); e = Run(a.run); D = a.out; R = json.load(open(D / f"lists-{a.run}-all.json"))["tasks"]; lib = library(e.tag, D, "library_bank"); kept = {}
import bank_practice as BP, bank as BK, ops, output_rules as OR
p = BP.practice(); b = p.bank; O = [int(i) for k in BP.KINDS for i in p.members[k]]; simple = [("turn", k) for k in range(1, 8)] + [("exchange", *q) for q in itertools.combinations(range(10), 2)]
use = sorted({k for v in R.values() if v["accepted"] for k in v["accepted"][0]["numbers"] if k != "private"}); r = random.Random(4)
gs = [i for i in r.sample(range(len(b.grids)), len(b.grids)) if 9 <= len(b.grids[i][1]) * len(b.grids[i][1][0]) <= 120][:70]; tup = lambda g: tuple(tuple(map(int, q)) for q in g)
def truth(i):
    g = b.grids[i][1]; v = ops.View(g); out = {}
    for o in O:
        try: y = BK.result(v, b.ops[o])
        except Exception: y = None
        if y is not None and tup(y) != tup(g): out[str(b.ops[o])] = tup(y)
    for s in simple:
        try: y = tup(OR.carried_out(s, g))
        except Exception: continue
        if y != tup(g): out[str(s)] = y
    return out
T = {i: truth(i) for i in gs}; ask = [(b.grids[i][1], tuple(lib[k])) for k in use for i in gs]; z = e.apply(ask); z = {(k, i): z[a * len(gs) + c] for a, k in enumerate(use) for c, i in enumerate(gs)}
for k in use:
    n = collections.Counter(); m = collections.Counter()
    for i in gs:
        for o, y in T[i].items(): m[o] += 1; n[o] += z[k, i] is not None and tup(z[k, i]) == y
    best = sorted(n, key=lambda o: (-n[o] / max(m[o], 5), -m[o]))[:2]; print(k, "|", " ; ".join(f"{o} {n[o]}/{m[o]}" for o in best), "|", [t for t, v in R.items() if v["accepted"] and k in v["accepted"][0]["numbers"]], flush=True)
    kept[k] = {"does": [[o, n[o], m[o]] for o in best], "tasks": [t for t, v in R.items() if v["accepted"] and k in v["accepted"][0]["numbers"]]}
(D / f"names-{e.tag}.json").write_text(json.dumps(kept))
