"""For the reader: which hand-written operation does each family do on the probe grids? No search uses it. Writes out/names.json {family: [operation with 1 and 2 for the family's colours, share right, grids]}"""
import collections, json, sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.path[:0] = ["/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src"]
import numpy as np, ops, bank as BK, bank_practice as BP
OUT = Path(__file__).resolve().parent / "out"; d = json.loads((OUT / "families.json").read_text()); G = [np.array(g, np.int8) for g in d["grids"]]; p = BP.practice(); O = [p.bank.ops[i] for k in BP.KINDS + BP.HELD_OUT for i in p.members[k]] + [p.bank.ops[i] for i in p.simple]
V = [ops.View(g) for g in G]; T = {}
for o in O:
    zs = [BK.result(v, o) for v in V]; T[str(o)] = [None if z is None or np.array_equal(z, g) else z.tolist() for z, g in zip(zs, G)]
out = {}
for n, f in enumerate(d["families"]):
    s = []
    for o, zs in T.items():
        i = [x for x, z in enumerate(zs) if z is not None]
        if len(i) >= 3: s.append((sum(f["table"][x] == zs[x] for x in i) / len(i), len(i), o))
    s = max(s); out[n] = [s[2], round(s[0], 2), s[1]]; print(n, "own", f["own"], "same", f["same"], f["shape"], f["paints"], "|", *out[n])
(OUT / "names.json").write_text(json.dumps(out)); good = {v[0] for v in out.values() if v[1] >= .8}; print(sum(v[1] >= .8 for v in out.values()), "families do one operation on 80% of the grids;", len(good), "different operations")
