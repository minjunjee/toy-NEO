"""Which colours does a rule name, by RUNNING its hand-written RE-ARC program on recoloured grids; which ordered pairs a -> b; and what the program gives with other colours named. No network.
A colour is named when it cannot be exchanged with the largest group of colours that all can be exchanged for each other.   python programs.py -> programs.json, renamed.json"""
import itertools, json, multiprocessing, signal, sys, collections, time
from common_counts import *
sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
import mdl_edit_list as E
L = json.loads(LISTS.read_text())
put = lambda g, p: [[p[c] for c in row] for row in g]  # noqa: E731


def one(task):
    verifiers, = E.imported("verifiers"); f = getattr(verifiers, f"verify_{task}")
    def late(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, late); slow = [0]
    def run(g):
        signal.setitimer(signal.ITIMER_REAL, 2)
        try: g = [list(r) for r in f(tuple(map(tuple, g)))]; return g if of(g) <= set(range(10)) else None
        except TimeoutError: slow[0] += 1; return None
        except Exception: return None
        finally: signal.setitimer(signal.ITIMER_REAL, 0)
    new = sorted(L["unseen"][task], key=lambda p: E.tokens(p["input"]))
    pairs = [p for p in L["own"][task] + new[4:12] if run(p["input"]) == p["output"]]
    # all 45 exchanges: does the program go along with them on every grid?
    along = {}
    for a, b in itertools.combinations(range(10), 2):
        p = list(range(10)); p[a], p[b] = b, a; ok = seen = 0
        for q in pairs:
            if not {a, b} & (of(q["input"]) | of(q["output"])): continue
            seen += 1; ok += run(put(q["input"], p)) == put(q["output"], p)
            if seen - ok > 1: break
        along[a, b] = (ok, seen)
    good = {k for k, (ok, seen) in along.items() if ok == seen or (seen >= 8 and seen - ok == 1)}          # one failure of eight or more is forgiven: a tie the program breaks by colour
    moves, same = collections.Counter(), 0                       # cells of a that become b
    for q in pairs:
        if shape(q["input"]) != shape(q["output"]): continue
        same += 1; moves.update({(a, b) for r, s in zip(q["input"], q["output"]) for a, b in zip(r, s) if a != b})
    moving = {c for pair in moves for c in pair}
    group = lambda c: {d for d in range(10) if d == c or (min(c, d), max(c, d)) in good}  # noqa: E731
    best = max(range(10), key=lambda c: (sum((min(p), max(p)) in good for p in itertools.combinations(group(c), 2)), len(group(c)), -len(group(c) & moving), c))
    free = {c for c in group(best) if len(group(c) & group(best)) >= max(1, .75 * len(group(best)))} if len(group(best)) > 1 else set()
    named = sorted(set(range(10)) - free)
    arrows = sorted([a, b] for (a, b), n in moves.items() if a in named and b in named and n >= 2)
    count = collections.Counter(collections.Counter(c for r in q["input"] for c in r).most_common(1)[0][0] for q in pairs)
    back, n = count.most_common(1)[0] if count else (None, 0)
    out = dict(named=named, pairs=len(pairs), slow=slow[0], arrows=arrows, same_size=same, background=back if n >= .8 * len(pairs) else None,
               exchangeable_named=[[a, b] for a, b in itertools.combinations(named, 2) if (a, b) in good], unsure=[[a, b, *v] for (a, b), v in along.items() if 0 < v[0] < v[1]])
    # what the program gives with other colours named, on the 16 new grids
    k = len(named); perms = set()
    if 0 < k < 9:
        rest = [c for c in range(10) if c not in named]
        for new_names in (itertools.permutations(range(10), k) if k <= 2 else
                          list(itertools.permutations(named))[:720] + [tuple(d if i == j else c for i, c in enumerate(named)) for j in range(k) for d in rest]):
            if list(new_names) != named: perms.add(new_names)
    renamed = []
    for q in L["unseen"][task]:
        got = {}
        for names in sorted(perms):
            p = {a: b for a, b in zip(named, names)}; p |= dict(zip(sorted(set(range(10)) - set(p)), sorted(set(range(10)) - set(p.values()))))
            back_p = {b: a for a, b in p.items()}; g = run(put(q["input"], back_p))
            if g and (z := put(g, p)) != q["output"]: got.setdefault(json.dumps(z), names)
            if slow[0] > 40: break
        renamed.append([[json.loads(z), names] for z, names in got.items()])
    return task, out, renamed


if __name__ == "__main__":
    t0 = time.time()
    with multiprocessing.get_context("spawn").Pool(12, maxtasksperchild=4) as pool:
        rows = list(pool.imap_unordered(one, sorted(L["own"]), chunksize=1))
    (HERE / "programs.json").write_text(json.dumps({t: o for t, o, _ in sorted(rows)}))
    with gzip.open(HERE / "renamed.json.gz", "wt") as f: json.dump({t: r for t, _, r in sorted(rows)}, f)
    n = collections.Counter(len(o["named"]) for _, o, _ in rows)
    old = json.loads((HERE.parent.parent / "design/collapse/cases/arguments.json").read_text())
    print("colours named: tasks", sorted(n.items()), "| same set as the earlier count", sum(o["named"] == old[t]["colours"] for t, o, _ in rows), "| other:", [(t, o["named"], old[t]["colours"]) for t, o, _ in sorted(rows) if o["named"] != old[t]["colours"]][:40])
    print("unsure exchanges in", sum(bool(o["unsure"]) for _, o, _ in rows), "tasks; too slow in", [t for t, o, _ in rows if o["slow"]], "| own or new pairs the program fails:", [(t, o["pairs"]) for t, o, _ in rows if o["pairs"] < 8], "| seconds", round(time.time() - t0))
