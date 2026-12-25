"""Which tasks of the training file have one of the operations as their whole rule? All 907 tasks beside the 400 training tasks, and these too. No network."""
import collections, json, multiprocessing as mp, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import numpy as np, ops, bank as BK, bank_practice as BP, kinds
A = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data"); ev = {f.stem for f in (A / "evaluation").glob("*.json")}; tr = {f.stem for f in (A / "training").glob("*.json")}
D = json.loads(Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_s42/assets/challenges.json").read_text())
p = BP.practice(); O = p.bank.ops; ALL = [(int(i), "practised") for k in BP.KINDS for i in p.members[k]] + [(int(i), "held out") for k in BP.HELD_OUT for i in p.members[k]] + [(int(i), "simple") for i in p.simple]
def whole(t):
    ps = [q for q in D[t]["train"] if "output" in q]; out = set()
    for bg in (None, 0):
        vs = [ops.View(np.asarray(q["input"], np.int8), bg) for q in ps]
        for i, s in ALL:
            if all((z := BK.result(v, O[i])) is not None and z.tolist() == q["output"] for v, q in zip(vs, ps)): out.add((s, str(kinds.general(O[i]))))
    return t, len(ps), sorted(out)
if __name__ == "__main__":
    with mp.Pool(24) as pool: R = pool.map(whole, sorted(D), 4)
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for t, n, ks in R:
        for s, k in ks: by[s, k]["training" if t in tr else "evaluation" if t in ev else "other"].append(t)
    for (s, k), v in sorted(by.items()): print(s, k, {a: (len(b), b[:14]) for a, b in v.items()})
    print("tasks with a whole rule among them", {n: sum(bool(ks) for t, _, ks in R if (t in tr, t in ev) == f) for n, f in (("training", (1, 0)), ("evaluation", (0, 1)), ("other", (0, 0)))})
