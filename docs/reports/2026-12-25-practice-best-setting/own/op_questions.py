"""The questions of question 4, the same for every run: for every operation 6 new grids of one half of the tasks to choose a program and 6 of the other half to count; and which training tasks have an operation as their whole rule. No network.
Writes data/ops.pkl"""
import collections, json, multiprocessing as mp, pickle, random, sys, time
from pathlib import Path
sys.dont_write_bytecode = True; sys.path[:0] = ["/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src", "/home/minjun_dev/toy-NEO/scripts/arc"]
import numpy as np, bank, bank_practice as BP, kinds, ops
from mdl_edit_list import tokens
HERE = Path(__file__).resolve().parent; L = json.loads((HERE / "data/grids.json").read_text()); L = {k: {t: v for t, v in L[k].items() if t != "feca6190"} for k in ("own", "unseen")}
half = lambda t: random.Random(f"half {t}").random() < 0.5  # noqa: E731
p = BP.practice(); O = p.bank.ops; tup = lambda g: tuple(tuple(map(int, r)) for r in g)  # noqa: E731
SETS = {"practised": [i for k in BP.KINDS for i in p.members[k]], "held out": [i for k in BP.HELD_OUT for i in p.members[k]], "simple": [int(i) for i in p.simple]}; ALL = [int(i) for v in SETS.values() for i in v]


def made(job):
    t, g, y = job; v = ops.View(np.asarray(g, np.int8)); out = {}
    for i in ALL:
        z = bank.result(v, O[i])
        if z is not None and z.size > 1 and tup(z) not in (tup(g), y and tup(y)) and tokens(g) + tokens(z.tolist()) <= 900: out[i] = tup(z)
    return out


def whole(t):
    """the operations that give all own pairs of a task, or all but one of three or more, with the commonest colour or black as the ground"""
    ps = L["own"][t]; out = []
    for bg in (None, 0):
        vs = [ops.View(np.asarray(q["input"], np.int8), bg) for q in ps]
        out += [i for i in ALL if sum((z := bank.result(v, O[i])) is not None and z.tolist() == q["output"] for v, q in zip(vs, ps)) >= max(2, len(ps) - (len(ps) > 2))]
    return t, sorted(set(out))


if __name__ == "__main__":
    t0 = time.time(); pool = []
    for t, ps in sorted(L["unseen"].items()):
        for k in ("input", "output"):
            gs = [q for q in ps if 6 <= len(q[k]) * len(q[k][0]) <= 200 and (n := np.sort(np.bincount(np.ravel(q[k]), minlength=10)))[-1] > n[-2]][:4]
            pool += [(t, tup(q[k]), q["output"] if k == "input" else None) for q in gs]
    with mp.Pool(32) as m: table = m.map(made, pool, 8); rule = dict(m.map(whole, sorted(L["own"]), 4))
    ask = {}
    for i in ALL:
        r, got = random.Random(f"grids of {O[i]}"), {True: {}, False: {}}
        for j in r.sample(range(len(pool)), len(pool)):
            t, g, _ = pool[j]; side = got[half(t)]
            if i in table[j] and t not in side and len(side) < 6: side[t] = (g, table[j][i])
        ask[i] = {s: [(t, *v) for t, v in d.items()] for s, d in got.items()}
    whole_of = collections.defaultdict(set)
    for t, v in rule.items():
        for i in v: whole_of[kinds.general(O[i])].add(t)
    pickle.dump(dict(ops={i: O[i] for i in ALL}, sets=SETS, kind={i: kinds.general(O[i]) for i in ALL}, ask=ask, rule=rule, whole=dict(whole_of)), open(HERE / "data/ops.pkl", "wb"))
    print("grids", len(pool), "|", {k: (len(v), "asked with 4 or more grids in both halves", sum(min(map(len, ask[i].values())) >= 4 for i in v)) for k, v in SETS.items()}, "| tasks whose whole rule is one of them", sum(bool(v) for v in rule.values()), "|", round(time.time() - t0), "s")
    for k in BP.KINDS + BP.HELD_OUT: print("  ", k, len(p.members[k]), "operations | whole rule of", sorted(whole_of.get(k, ())))
    for k in sorted({kinds.general(O[i]) for i in SETS["simple"]}, key=str): print("  ", k, "| whole rule of", sorted(whole_of.get(k, ())))
