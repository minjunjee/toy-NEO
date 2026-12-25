import json, sys, random; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
from pathlib import Path; import numpy as np, bank, ops, kinds, bank_practice as BP, own_ops as O
b = BP.practice().bank; r = random.Random(5)
gs = [g for i in r.sample(range(len(b.grids)), 300) if (g := np.array(b.grids[i][1])).size <= 200 and O.ground(g) is not None]
K = {str(k): [o for o in b.ops if kinds.general(o) == k] for k in BP.KINDS}
print({k: (len(v), v[:3]) for k, v in K.items()})
def mine(o):
    a = o[0]
    if a == "crop": return lambda g: O.crop(g)
    if a == "paint" and o[1] == "cells|*|figure" and o[2] == "holes": return lambda g: O.fill_holes(g, o[4])
    if a == "paint" and o[1] == "cells|*|figure" and o[2] == "self": return lambda g: O.paint_all(g, o[4])
    if a == "paint" and o[1] == "cells|*|figure" and o[2] == "out8": return lambda g: O.ring(g, o[4])
    if a == "paint" and o[1] == "cells|*|figure" and o[2] == "between:hv" and o[4] != "own": return lambda g: O.between(g, o[4])
    if a == "paint" and o[1].startswith("cells|*|=") and o[2] in ("out4", "out8"): return lambda g: O.ring_of_colour(g, int(o[1].split("=")[1]), o[4], o[2] == "out8")
    if a == "paint" and o[1].startswith("cells|*|=") and o[2] == "self": return lambda g: O.recolour(g, int(o[1].split("=")[1]), o[4])
    if a == "shrink": return O.drop_repeats
    if o == ("enlarge", 2): return O.enlarge2
    if a == "move" and o[1] == "m8|*|any": return lambda g: O.move(g, o[2])
    if a == "repeat": return lambda g: O.twice(g, {(1, 2): "side", (2, 1): "below", (2, 2): "both"}[tuple(o[1:])])
if __name__ == "__main__":
    for k, v in K.items():
        n = same = diff = 0; ex = None
        for o in v:
            f = mine(o)
            if f is None: continue
            for g in gs[:80]:
                z = bank.result(ops.View(g.astype(np.int8), int(O.ground(g))) if False else ops.View(g.astype(np.int8)), o)
                if z is None: continue
                m = f(g); n += 1; ok = np.array_equal(np.asarray(z), m); same += ok
                if not ok and ex is None: ex = (o, g.tolist(), np.asarray(z).tolist(), m.tolist())
        print(k, "compared", n, "same", same, "" if ex is None else str(ex)[:300])
