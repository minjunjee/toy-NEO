"""One test for all models: a painted colour changed by codes that tasks of OTHER RULES write for the new colour; only the number of places that are replaced differs. New grids, questions right as written."""
from mine import *
r = Mine(sys.argv[1], *(sys.argv[2:3] or [])); paint = {}
for t in TASKS:
    every = OWN[t] + NEW[t]; c = set.intersection(*[of(p["output"]) for p in every]) - set().union(*[of(p["input"]) for p in every])
    if len(c) == 1: paint[t] = c.pop()
other = {t: [x for x in paint if x != t and relation(t, x) == "different"] for t in paint}
ask, about = [], []
for t, c in paint.items():
    for p in OWN[t]:
        for c2 in range(10):
            if c2 != c and c2 in of(p["input"]) | of(p["output"]): continue
            ask.append({"input": p["input"], "output": [[c2 if v == c else v for v in row] for row in p["output"]]}); about.append((t, c2))
by = collections.defaultdict(list)
for k, v in zip(about, r.read(ask)): by[k].append(tuple(int(x) for x in v))
top = {k: max(v, key=lambda a: sum(a[i] == b[i] for b in v for i in range(6))) for k, v in by.items()}                       # the program of a task in a colour
change = {t: [float(np.mean([top[t, c][i] != top[t, paint[t]][i] for (u, c) in top if u == t and c != paint[t]])) for i in range(6)] for t in paint if sum(u == t for u, _ in top) > 1}
def shared(t, c, places):
    n = collections.Counter(tuple(top[x, c][i] for i in places) for x in other[t] if (x, c) in top); return n.most_common(1)[0][0] if n else None
items, key = [], []
for t, c in paint.items():
    if (t, c) not in top: continue
    base = top[t, c]; free0 = [x for x in range(10) if (t, x) in top and x != c]
    for n, q in enumerate(NEW[t]):
        free = [x for x in free0 if x not in of(q["input"]) | of(q["output"])]
        if len(free) < 2: continue
        c2, c3 = random.Random(f"{t} {n} final").sample(free, 2); y2 = [[c2 if v == c else v for v in row] for row in q["output"]]; all_ = [i for i in range(6) if top[t, c2][i] != base[i]]
        def put(x, places):
            s = shared(t, x, places); return None if s is None else tuple(s[places.index(i)] if i in places else base[i] for i in range(6))
        for name, p, y in (("as written", base, q["output"]), ("its own program in the new colour", top[t, c2], y2), ("place 6", put(c2, [5]), y2), ("places 5-6", put(c2, [4, 5]), y2), ("places 4-6", put(c2, [3, 4, 5]), y2),
                           ("every place that changes with the colour", put(c2, all_) if all_ else None, y2), ("places 5-6, a third colour's", put(c3, [4, 5]), y2), ("left alone", base, y2),
                           ("place 6 of its own program in the new colour", base[:5] + top[t, c2][5:], y2), ("places 5-6 of its own program in the new colour", base[:4] + top[t, c2][4:], y2)):
            if p: items.append((q["input"], y, p)); key.append((t, n, name))
ok = r.check(items); res = collections.defaultdict(dict)
for (t, n, name), v in zip(key, ok): res[name][t, n] = bool(v)
right = {k for k, v in res["as written"].items() if v}; out = {"run": r.tag, "epoch": r.epoch, "change": change}
print("==", r.tag, "epoch", r.epoch, "| painting tasks", len(paint), "| places that change with the colour, share of colours", [round(float(np.mean([v[i] for v in change.values()])), 2) for i in range(6)], "sum", round(float(np.mean([sum(v) for v in change.values()])), 2))
for name, v in res.items():
    w = {k: x for k, x in v.items() if k in right or name == "as written"}
    if not w: continue
    out[name] = [boot(w.values(), [k[0] for k in w]), sum(w.values()), len(w), len({k[0] for k in w})]; print(f"  {name:52} {out[name][0]:22} {out[name][1]} of {len(w)} questions, {out[name][3]} tasks")
n6 = {c: collections.Counter(top[t, c][5] for t in paint if (t, c) in top).most_common(3) for c in range(10)}; out["place 6"] = n6; print("  place 6:", n6)
json.dump(out | {"answers": [[*k, name, v] for name, w in res.items() for k, v in w.items()]}, open(OUT / f"colour-{r.tag}.json", "w"))
