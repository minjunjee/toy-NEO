"""Training data for two added checks. The 512 rules and their pairs are those of split "acts", byte for byte; 180 rules are added.
  wide  20 whats that give slide, extend, copy, keep and move 3 the four diagonals too, each with 9 known wheres
  more  180 further rules of the old kind, in the old order: as many rules more, but no act gets a new value
An added pair is thrown away if a held out what would give the same output, so the added rules show no held out part, not even by chance."""
import json, random, sys
from multiprocessing import Pool
import numpy as np
import parts
from parts import world
OLD = parts.HERE.parents[2] / "data"

def accept(rule):
    rnd, hits = random.Random(f"acceptance/{rule}"), 0
    for _ in range(600):
        o = world.draw(rule[0], rnd)
        p = None if o is None else world.chosen(rule[0], o)
        hits += p is not None and world.outcome(rule[1], o, p) is not None
    return hits / 600

def make(job):
    (a, b), held, n, seed = job
    rnd, x, y, tries, thrown = random.Random(f"{seed}/{a}/{b}"), [], [], 0, 0
    while len(x) < n:
        got = world.pair(a, b, rnd)
        assert got is not None
        gx, gy, objects, picked = got
        if any(world.outcome(h, objects, picked) == gy for h in held):
            thrown += 1; assert thrown < 20 * n + 200
            continue
        x.append(np.frombuffer(gx, np.uint8)); y.append(np.frombuffer(gy, np.uint8))
    return np.stack(x), np.stack(y), thrown

if __name__ == "__main__":
    seed = int(sys.argv[1])
    acts = parts.known("acts", seed)
    held = [world.WHAT.index(n) for n in parts.held("acts", seed)["what"]]
    wheres = sorted({a for a, _ in acts})
    rnd = random.Random(f"wide/{seed}")
    new = list(range(world.OLD_COUNT, len(world.WHAT)))
    with Pool(8) as pool:
        every = [(a, b) for b in new for a in wheres]
        good = [r for r, s in zip(every, pool.map(accept, every, chunksize=8)) if s >= 0.01]
        added = {"wide": [r for b in new for r in rnd.sample([r for r in good if r[1] == b], 9)]}
        out, i = parts.held("acts", seed), parts.info()
        what, where = {world.WHAT.index(n) for n in out["what"]}, {world.WHERE.index(n) for n in out["where"]}
        order = [r for r in world.known(i, len(i["pool"]), seed) if r[0] not in where and r[1] not in what and (world.WHERE[r[0]], world.WHAT[r[1]]) not in parts.SAME_THING]
        assert order[:512] == acts
        added["more"] = order[512:692]
        print(seed, "rules that could be added of the old kind", len(order) - 512)
        for kind, rules in added.items():
            assert len(rules) == 180 and len(set(rules) | set(acts)) == 692
            folder = parts.DATA / f"{kind}_s{seed}"; folder.mkdir(exist_ok=True)
            for name, n in (("train", 2048), ("fresh", 11)):
                got = pool.map(make, [(r, held, n, f"{name}/{kind}/{seed}") for r in rules], chunksize=1)
                for k, j in (("x", 0), ("y", 1)):
                    old = np.load(OLD / f"acts_s{seed}" / f"{name}_{k}.npy")
                    np.save(folder / f"{name}_{k}.npy", np.concatenate([old, np.stack([g[j] for g in got])]))
                print(seed, kind, name, "thrown away", sum(g[2] for g in got), "of", 180 * n)
            all_rules = [list(r) for r in acts + rules]
            (parts.DATA / f"{kind}_rules_s{seed}.json").write_text(json.dumps(all_rules))
            (folder / "tests.json").write_text(json.dumps({"rules": all_rules}))
            table = {}
            for _, b in acts + rules:
                a, v = parts.WHAT_PARTS[b]
                if v: table.setdefault(a, set()).add(v)
            print(seed, kind, {a: len(v) for a, v in sorted(table.items())})
