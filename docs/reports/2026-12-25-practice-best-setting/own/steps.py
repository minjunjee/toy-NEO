"""Question 3, without a network: which tasks share an operation as a step. A task's steps: the hand-found lists of hand_lists.json that are right on 8 or more of the 16 new pairs, or ONE operation of the bank that is right on all own pairs but one and on 12 or more of the 16.
Then two tasks one after the other, from two-rules.json. Writes data/steps.pkl: {"tasks": {task: [[(operation, true grids before and after on the new pairs)] a list]}, "rules": the same with rules of other tasks as operations}"""
import collections, json, multiprocessing as mp, pickle, sys
from pathlib import Path
import rules as RU
sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import numpy as np, bank, bank_practice as BP, kinds, ops
HERE = Path(__file__).resolve().parent; O = bank._OPS; tup = lambda g: tuple(tuple(map(int, r)) for r in g)  # noqa: E731


def line(x, l, bg):
    try: g = ops.run(np.asarray(x, np.int8), l, bg)
    except (IndexError, ValueError, KeyError): g = None
    return g and [x, *map(tup, g)]


def one(t):
    out = []
    for bg in ("commonest", "black"):
        vs = [ops.View(np.asarray(x, np.int8), None if bg == "commonest" else 0) for x, _ in RU.OWN[t] + RU.NEW[t]]; ys = [y for _, y in RU.OWN[t] + RU.NEW[t]]; k = len(RU.OWN[t])
        for o in O:
            if sum((z := bank.result(v, o)) is not None and tup(z) == y for v, y in zip(vs[:k], ys)) < max(2, k - (k > 2)): continue
            if sum((z := bank.result(v, o)) is not None and tup(z) == y for v, y in zip(vs[k:], ys[k:])) >= 12: out.append((o, bg))
    return t, out


if __name__ == "__main__":
    with mp.Pool(48) as pool: single = {t: v for t, v in pool.imap_unordered(one, RU.TASKS) if v}
    print("tasks whose whole rule is one operation of the bank:", len(single)); T = {}
    for t, v in single.items(): T[t] = [[(o, [(x, y) for x, y in RU.NEW[t] if (l := line(x, [o], bg)) and l[-1] == y])] for o, bg in v]
    many = 0
    for t, h in json.loads((HERE / "tools/hand_lists.json").read_text()).items():
        if t in single or t not in RU.NEW: continue
        for l in h["lists"]:
            o = [tuple(s) for s in l["ops"]]; ls = [v for x, y in RU.NEW[t] if (v := line(x, o, l["bg"])) and v[-1] == y]
            if len(ls) >= 8: T.setdefault(t, []).append([(s, [(v[k], v[k + 1]) for v in ls]) for k, s in enumerate(o)])
        many += t in T
    print("tasks that are a list of two or three:", many)
    R, solves = {}, pickle.load(open(HERE / "data/rules.pkl", "rb"))["solves"]
    for t, v in json.loads((HERE / "data/two-rules.json").read_text()).items():
        for a, b, _, n in sorted(v, key=lambda l: (-l[3], l)):
            if solves[a][t] <= 4 and solves[b][t] <= 4 and len(R.setdefault(t, [])) < 6: R[t].append([(a, [(x, RU.give(a, x)) for x, y in RU.NEW[t] if RU.give(b, RU.give(a, x) or ()) == y]), (b, [(RU.give(a, x), y) for x, y in RU.NEW[t] if RU.give(b, RU.give(a, x) or ()) == y])])
    R = {t: v for t, v in R.items() if v}; print("tasks that are two rules of other tasks:", len(R))
    pickle.dump({"tasks": T, "rules": R}, open(HERE / "data/steps.pkl", "wb")); use = collections.defaultdict(set)
    for t, ls in T.items():
        for l in ls:
            for o, _ in l: use[kinds.general(o)].add((t, len(l)))
    for k, v in sorted(use.items(), key=lambda x: -len(x[1])):
        if len({t for t, _ in v}) > 1: print("  ", k, sorted(v))
