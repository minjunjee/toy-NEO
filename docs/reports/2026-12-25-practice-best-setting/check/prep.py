"""Fresh questions for the best-setting checks, no network. New RE-ARC pairs for the steps found by hand; more grids for single operations. Writes out/prep.json"""
import collections, json, multiprocessing as mp, pickle, random, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path[:0] = ["/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src", "/home/minjun_dev/toy-NEO/scripts/arc"]
import numpy as np, ops, bank as BK, mdl_edit_list as M
H = Path(__file__).resolve().parent; O = H.parent / "own"; G = json.loads((O / "data/grids.json").read_text())["unseen"]; D = pickle.load(open(O / "data/ops.pkl", "rb")); S = pickle.load(open(O / "data/steps.pkl", "rb"))["tasks"]
T = lambda g: tuple(tuple(int(c) for c in r) for r in g); half = lambda t: random.Random(f"half {t}").random() < .5
def do(g, o): z = BK.result(ops.View(np.asarray(g, np.int8)), tuple(o)); return None if z is None else T(z)
STEPS = {t: [(who, tuple(o)) for _, who, o in v] for t, v in json.loads((O / "out/steps-neo_on_arc_rearc_all6_s42.json").read_text())["reach"]["tasks"].items()}
def fresh(t):
    gen, = M.imported("generators"); random.seed(f"check measure {t}"); old = {json.dumps(p["input"]) for p in G.get(t, [])}; out = [[] for _ in STEPS[t]]
    for _ in range(3000):
        try: p = getattr(gen, f"generate_{t}")(0, 1); x, y = T(p["input"]), T(p["output"])
        except Exception: continue
        if M.tokens(x) + M.tokens(y) > 900 or json.dumps([list(r) for r in x]) in old: continue
        at = [x]
        for _, o in STEPS[t]:
            z = do(at[-1], o)
            if z is None: break
            at.append(z)
        if len(at) <= len(STEPS[t]) or at[-1] != y: continue
        old.add(json.dumps([list(r) for r in x]))
        for k, (a, b) in enumerate(zip(at, at[1:])):
            if a != b and M.tokens(a) + M.tokens(b) <= 900: out[k].append((a, b))
        if min(map(len, out)) >= 16: break
    return t, [q[:16] for q in out]
def questions(i):
    """20 choosing grids of one half of the tasks and 30 counting grids of the other, one a task"""
    r = random.Random(f"check measure {i}"); got = {True: [], False: []}
    for t in r.sample(sorted(G), len(G)):
        s = half(t)
        if t == "feca6190" or len(got[s]) >= (20 if s else 30): continue
        gs = [(q[k], q["output"] if k == "input" else None) for q in G[t] for k in ("input", "output") if 6 <= len(q[k]) * len(q[k][0]) <= 200]; r.shuffle(gs)
        for g, y in gs[:8]:
            n = np.sort(np.bincount(np.ravel(g), minlength=10))
            if n[-1] == n[-2]: continue
            z = do(g, D["ops"][i])
            if z and z != T(g) and (y is None or z != T(y)) and len(z) * len(z[0]) > 1 and M.tokens(g) + M.tokens(z) <= 900: got[s].append((T(g), z)); break
    return i, got[True], got[False]
if __name__ == "__main__":
    r = random.Random(9); by = collections.defaultdict(list); [by[D["kind"][i]].append(i) for i in D["sets"]["practised"] + D["sets"]["held out"]]; some = sorted(i for v in by.values() for i in (v if len(v) <= 4 else r.sample(v, 4)))
    with mp.Pool(48) as pool: steps = dict(pool.imap_unordered(fresh, sorted(STEPS))); qs = pool.map(questions, some, 1)
    json.dump({"steps": {t: [dict(op=o, who=w, pairs=p) for (w, o), p in zip(STEPS[t], v)] for t, v in steps.items()}, "ops": [dict(i=i, op=D["ops"][i], kind=str(D["kind"][i]), held=i in D["sets"]["held out"], choose=a, count=b) for i, a, b in qs]}, open(H / "out/prep.json", "w"))
    print(len(steps), "tasks with steps;", sum(len(q) >= 8 for v in steps.values() for q in v), "steps of", sum(map(len, steps.values())), "with 8 new grids or more |", len(qs), "operations of", len(by), "kinds; grids to count, fewest", min(len(b) for *_, b in qs), "median", int(np.median([len(b) for *_, b in qs])))
