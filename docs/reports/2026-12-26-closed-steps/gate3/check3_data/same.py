"""same.py   PRACTICE=0 against gate 2 on two other loaders, one across update 1,000 and one of a later turn; and the 16 ordinary questions with practice on"""
import pickle, os, torch
A = os.path.dirname(os.path.abspath(__file__)); L = lambda f: pickle.load(open(f"{A}/out/{f}.pkl", "rb"))[0]
def same(p, q): return type(p) == type(q) and (p.keys() == q.keys() and all(same(p[k], q[k]) for k in p) if isinstance(p, dict) else torch.equal(p, q) if torch.is_tensor(p) else p == q)
def one(b, i):
    cu = [0] + b["many"].cumsum(0).tolist(); s = slice(cu[2 * i], cu[2 * i + 2]); o = [b[k][s].tolist() for k in ("marks", "y", "x2", "y2", "put")] + [b["table"][i].tolist()]
    for n, js in (("alone", [i]), ("half", [i]), ("bare", [2 * i, 2 * i + 1])):
        for j in js: q = b[n]; a, z = q["cu_seqlens"][j:j + 2].tolist(); o += [q["input_ids"][a:z].tolist(), q["positions_3d"][a:z].tolist(), int(q["sep_indices"][j])]
    return o
for t in ("1101", "2104"):
    g2, off, on = L("gate2_" + t), L(f"gate3_{t}_p0"), L(f"gate3_{t}_p8"); keep = [*range(8), *range(12, 20)]
    print(t, "PRACTICE=0 the same as gate 2 in every field:", sum(same(a, b) for a, b in zip(g2, off)), "of", len(g2), "| ordinary questions with practice the same:", sum(one(a, k) == one(b, j) for a, b in zip(g2, on) for j, k in enumerate(keep)), "of", 16 * len(g2))
