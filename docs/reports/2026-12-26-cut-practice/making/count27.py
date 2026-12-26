"""count27.py <what scripts/arc/lists_ceiling.py wrote> <g27.pkl or gall.pkl>   Counts for lists of hand-made operations: which of the 400 training tasks, right on their tests and on new RE-ARC grids, with how many operations that two tasks or more use."""
import sys; sys.dont_write_bytecode = True
import pickle, json, collections, multiprocessing
from pathlib import Path
import numpy as np
S = "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank_beside/src"; sys.path.insert(0, S)
import ops, kinds
ARC, RE = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training"), Path("/data/minjun_dev/toy-NEO/arc/re-arc/re_arc/tasks")

def greedy(lists, curve_at=(5, 10, 15, 20, 30, 40, 60, 80, 100, 150)):
    """lists: {task: [set of operations, ..]}. settled: only operations that two of the counted tasks use. Then the fewest operations for the most tasks, and the check on the chosen lists alone"""
    keep = {t: [frozenset(l) for l in ls] for t, ls in lists.items() if ls}
    while True:
        used = collections.Counter(g for ls in keep.values() for g in set().union(*ls))
        new = {t: [l for l in ls if all(used[g] >= 2 for g in l)] for t, ls in keep.items()}; new = {t: l for t, l in new.items() if l}
        if new == keep: break
        keep = new
    def cover(keep, seeds=1):
        have, left, curve, chosen = set(), dict(keep), [], {}
        while left:
            count = collections.Counter()
            cand = {l - have for ls in left.values() for l in ls}
            by = collections.defaultdict(set)
            for t, ls in left.items():
                for l in ls: by[l - have].add(t)
            singles = {c: ts for c, ts in by.items()}
            def score(c): return sum(len(ts) for d, ts in singles.items() if d <= c) if len(singles) < 4000 else len(singles[c])
            best = max(cand, key=lambda c: (score(c) / max(1, len(c)), -len(c), sorted(map(str, c))))
            have |= best
            for t in list(left):
                for l in left[t]:
                    if l <= have: chosen[t] = l; del left[t]; break
            curve.append((len(have), len(keep) - len(left)))
        return have, chosen, curve
    have, chosen, curve = cover(keep)
    while True:                                                    # the chosen lists alone: throw out operations that only one of them uses
        used = collections.Counter(g for l in chosen.values() for g in l); bad = {t for t, l in chosen.items() if any(used[g] < 2 for g in l)}
        if not bad: break
        ok = {g for g in used if used[g] >= 2}
        for t in list(bad):
            alt = [l for l in keep[t] if l <= ok]
            if alt: chosen[t] = alt[0]
            else: del chosen[t]
    final = {g for l in chosen.values() for g in l}
    _, _, curve2 = cover({t: [l for l in keep[t] if l <= final] for t in chosen})
    at = {k: max([n for m, n in curve2 if m <= k], default=0) for k in curve_at}
    return {"some list of operations that another task can use too": len(keep), "chosen": len(chosen), "operations": len(final), "tasks by operations": {k: v for k, v in at.items() if k <= max(len(final), 5) * 1.6}, "tasks": sorted(chosen), "used": collections.Counter(g for l in chosen.values() for g in l), "lists": chosen}

def right(l, bg, pairs):
    n = 0
    for p in pairs:
        try: g = ops.run(np.asarray(p["input"], np.int8), l, bg)
        except Exception: g = None
        n += g is not None and g[-1].tolist() == p["output"]
    return n
def judge(job):
    t, ls, bg = job; own = json.loads((ARC / f"{t}.json").read_text())["test"]
    new = [p for p in json.loads((RE / f"{t}.json").read_text())[:80] if len(p["input"]) * len(p["input"][0]) <= 400][-20:]; out = []
    for l in ls:
        if right(l, bg, own) == len(own): out.append((l, right(l, bg, new), len(new)))
    return t, out
def judged(file, name):
    d = pickle.loads(Path(file).read_bytes()); OPS = d["operations"]; jobs = []
    for t, r in d["tasks"].items():
        ls = [tuple(OPS[o] for o in l) for n in sorted(r["lists"]) for l in r["lists"][n].tolist()[:400]]
        if ls: jobs.append((t, ls, "commonest"))
    with multiprocessing.Pool(40) as pool: got = dict(pool.imap_unordered(judge, jobs))
    pickle.dump(got, open(name, "wb")); return got
if __name__ == "__main__":
    for file, name in ((a, b) for a, b in zip(sys.argv[1::2], sys.argv[2::2])):
        got = judged(file, name); print("=====", file, "tasks with a list right on the tests:", sum(bool(v) for v in got.values()))
        for most in (1, 2, 3, 4):
            for hold in (False, True):
                own = {t: [l for l, n, m in v if len(l) <= most and (not hold or n >= .9 * m and m)] for t, v in got.items()}; own = {t: l for t, l in own.items() if l}
                a = greedy({t: [set(l) for l in ls] for t, ls in own.items()}); b = greedy({t: [{kinds.general(o) for o in l} for l in ls] for t, ls in own.items()})
                print(f"at most {most} steps, {'also 18 of 20 new grids' if hold else 'own pairs'}: tasks with a list {len(own)}")
                for w, r in (("   operations with their colours and directions", a), ("   kinds (colour, direction free)", b)): print(w, {k: v for k, v in r.items() if k not in ("tasks", "used", "lists")})
