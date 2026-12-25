"""The hand-written rules of the 400 training tasks as functions on any grid; no network. python rules.py: which tasks have the same rule, what every rule gives on a pool of new grids of all tasks, and which tasks are one rule after another."""
import collections, json, multiprocessing as mp, pickle, random, resource, signal, sys, time
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
import mdl_edit_list as M
HERE = Path(__file__).resolve().parent; L = json.loads((HERE / "data/grids.json").read_text()); OUT = {"feca6190"}
OWN, NEW = ({t: [(tuple(map(tuple, p["input"])), tuple(map(tuple, p["output"]))) for p in v] for t, v in L[k].items() if t not in OUT} for k in ("own", "unseen")); TASKS = sorted(OWN)
V, = M.imported("verifiers"); sys.path.remove(str(M.RE_ARC)); RULE = {t: getattr(V, f"verify_{t}") for t in TASKS}


def late(*_): raise TimeoutError


def give(task, grid, seconds=.3):
    """what the rule of `task` makes of the grid; None if it is no grid, fails or takes too long"""
    signal.signal(signal.SIGALRM, late); signal.setitimer(signal.ITIMER_REAL, seconds); y, t0 = None, time.time()
    try:
        try: y = RULE[task](grid)
        finally: signal.setitimer(signal.ITIMER_REAL, 0)
    except Exception: y = None                                     # also when the alarm rings between the two lines above
    give.late = give.late + 1 if time.time() - t0 > .9 * seconds else 0                # how often in a row it took too long
    return y if y is not None and M.is_grid(y) else None
give.late = 0


def many(a, grids, most):
    """the rule on many grids; a rule that takes too long `most` times in a row is given up for the rest, else one rule holds a processor for half an hour"""
    out = []; give.late = 0
    for g in grids: out.append(give(a, g, .2) if give.late < most else None)
    return out


def on_new(a): return a, {t: sum(z == y for z, (_, y) in zip(many(a, [x for x, _ in NEW[t]], 2), NEW[t])) for t in TASKS}
def on_pool(a): return a, many(a, [g for _, g, _ in POOL], 40)


def two(t):
    """[(A, B, own pairs right, new pairs right)]: t is B after A"""
    ps = sorted(NEW[t], key=lambda p: M.tokens(p[0])); (x, y), *rest = ps; by = collections.defaultdict(list); out = []; fam = SAME[t]
    for a in TASKS:
        if a not in fam and (m := give(a, x, .1)) not in (None, x, y): by[m].append(a)
    for m, As in by.items():
        for b in TASKS:
            if b in fam or give(b, m, .1) != y: continue
            for a in As:
                if not all((z := give(a, u)) and give(b, z) == v for u, v in rest[:2]): continue
                n = [sum(bool(z := give(a, u)) and give(b, z) == v for u, v in s) for s in (OWN[t], ps)]
                if n[0] >= len(OWN[t]) - 1 and n[1] >= 12: out.append((a, b, *n))
    return t, out


if __name__ == "__main__":
    t0 = time.time(); resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30)); say = lambda *a: print(*a, "|", round(time.time() - t0), "s", flush=True); r = random.Random(1)
    with mp.Pool(64) as pool: solves = dict(pool.imap_unordered(on_new, TASKS))
    SAME = {t: {t, *(s for s in M.same_rule(t) if s in OWN), *(s for s in TASKS if solves[s][t] >= 8 or solves[t][s] >= 8)} for t in TASKS}
    say("a rule on its own new pairs, all 16 right:", sum(solves[t][t] == 16 for t in TASKS), "tasks | tasks with the same rule as another", sum(len(v) > 1 for v in SAME.values()), "| pairs", sum(len(v) - 1 for v in SAME.values()) // 2)
    POOL = [(t, g, y) for t in TASKS for g, y in [(x, y) for x, y in NEW[t] if M.tokens(x) <= 400][:2] + [(y, None) for x, y in NEW[t] if M.tokens(y) <= 400 and len(y) * len(y[0]) >= 4 and y != x][-2:]]
    with mp.Pool(64) as pool: table = dict(pool.imap_unordered(on_pool, TASKS))
    say("pool", len(POOL), "grids | a rule gives another grid on", round(sum(z not in (None, g) for v in table.values() for z, (_, g, _) in zip(v, POOL)) / len(TASKS)), "of them on average")
    pickle.dump({"same": SAME, "solves": solves, "pool": POOL, "table": table}, open(HERE / "data/rules.pkl", "wb"))
    with mp.Pool(110) as pool: lists = dict(pool.imap_unordered(two, TASKS))
    alone = lambda a, t: solves[a][t] <= 4
    good = {t: [l for l in v if alone(l[0], t) and alone(l[1], t)] for t, v in lists.items()}; json.dump(lists, open(HERE / "data/two-rules.json", "w"))
    say("tasks that are one other task's rule after another's:", sum(bool(v) for v in lists.values()), "| and neither rule alone gives more than 4 of 16:", sum(bool(v) for v in good.values()))
    for t, v in good.items():
        if v: print("  ", t, len(v), sorted(v, key=lambda l: (-l[3], -l[2]))[:4])
