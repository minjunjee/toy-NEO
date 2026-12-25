"""Counting only, on the CPU, no network: which tasks do the hand-written operations write on their demonstrations as a list?
byhand.py <training|evaluation> <practised|bank> <steps> <processes>     practised: the 431 operations the run practised alone; bank: all 7004 of bank.py
Reads the demonstrations and nothing else of a task. Writes out/byhand-<split>-<set>-<steps>.json: task -> {length: up to 400 lists of that length that give every demonstration}; a longer length is searched also where a shorter one fits"""
import collections, json, sys, time; sys.dont_write_bytecode = True
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import numpy as np, ops, bank as BK, bank_practice as BP
ARC, OUT = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data"), Path(__file__).resolve().parent / "out"
split, which, steps, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
p = BP.practice(); OPS = [p.bank.ops[i] for k in BP.KINDS for i in p.members[k]] + [p.bank.ops[i] for i in p.simple] if which == "practised" else list(p.bank.ops)
key = lambda g: (g.shape, g.tobytes()); colours = lambda g: set(np.unique(g).tolist())


def fits(task):
    """Breadth first over what the lists make of all demonstrations; a grid in between with a colour that neither end has is dropped, and up to 6 ways to the same grids are kept"""
    t0 = time.time(); ps = sorted(json.loads((ARC / split / f"{task}.json").read_text())["train"], key=lambda q: len(q["input"]) * len(q["input"][0]))
    x, y = [[np.array(q[k], np.int8) for q in ps] for k in ("input", "output")]; goal = [key(g) for g in y]; may = [colours(a) | colours(b) for a, b in zip(x, y)]; level = {tuple(map(key, x)): (x, [()])}; seen, out = set(level), {}
    for n in range(1, steps + 1):
        found, after = [], {}
        for s, (gs, ways) in level.items():
            vs = [ops.View(g) for g in gs]
            for o in OPS:
                z = BK.result(vs[0], o)
                if z is None or key(z) == s[0] and n < steps: continue
                if n == steps:
                    if key(z) != goal[0]: continue
                elif not colours(z) <= may[0]: continue
                zs = [z]
                for v, c, g in zip(vs[1:], may[1:], goal[1:]):
                    z = BK.result(v, o)
                    if z is None or (key(z) != g if n == steps else not colours(z) <= c): break
                    zs.append(z)
                if len(zs) < len(vs): continue
                if (k := tuple(map(key, zs))) == tuple(goal): found += [(*w, o) for w in ways]
                elif n < steps and k not in seen:
                    if k in after: after[k][1].extend([(*w, o) for w in ways][:6 - len(after[k][1])])
                    else: after[k] = (zs, [(*w, o) for w in ways])
        out[n] = found[:400]; level = after; seen |= set(after)
        if time.time() - t0 > 1500: out["late"] = n; break
    return task, out, len(level), round(time.time() - t0)


if __name__ == "__main__":
    tasks = sorted(f.stem for f in (ARC / split).glob("*.json")); res, t0 = {}, time.time()
    with Pool(procs) as pool:
        for i, (t, o, many, s) in enumerate(pool.imap_unordered(fits, tasks)):
            res[t] = o
            if i % 40 == 39: print(i + 1, round(time.time() - t0), "s", flush=True)
    (OUT / f"byhand-{split}-{which}-{steps}.json").write_text(json.dumps(res)); print(split, which, "tasks with a list by its shortest length:", collections.Counter(min((int(n) for n, l in o.items() if n != "late" and l), default=0) for o in res.values()), "stopped early", sum("late" in o for o in res.values()), round(time.time() - t0), "s")
