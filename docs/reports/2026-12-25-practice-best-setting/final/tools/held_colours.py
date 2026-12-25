"""Act and colour, learned as parts?  Four kinds of bank_practice.py were practised in eight colours and never in two (HELD_COLOURS, "paint the holes" in 0 and 9).       run.sh <run> 1 held_colours.py [questions a colour]
Asked on new grids of tasks that never met the kind, forced check, with ONE program an operation, chosen on up to 8 pairs of the OTHER half of the tasks, in three ways:
  read           written by one of these pairs, the one that does the job on most of them
  put together   no pair that shows this act in this colour is read. From the program of the act in another colour, the codes in which two programs of another act differ, that in this colour and that in the other, are exchanged;
                 of all such programs the one that is right on most of the 8 pairs. A colour that has codes of its own can be moved from act to act; a name for the whole cannot
  other colour   the act's program in another colour: the floor. Never asked where a practised operation gives the same answer. Writes held_colours-<run>.json. Without practice (the control) the same table is what ordinary tasks alone teach"""
from trained import *
a = arguments(__doc__, many=(24, "questions a colour that is held out; a third of it for each of the others")); e = Run(a.run, 20000)
sys.path.insert(0, os.environ.get("TREE", str(DATA / "arc/external/mdlARC_neo_bank_beside/src"))); import common; vars(common).setdefault("BANK_WEIGHT", 1.0); import ops, bank as B, bank_practice as BP     # the new form also for a run without practice or with the first one, whose code knows neither held-out colours nor the weight
p = BP.practice(); b = p.bank; practised = [int(i) for k in BP.DRAWN for i in p.members[k]]; do = lambda i, g: B.result(ops.View(np.asarray(g, np.int8)), b.ops[i])  # noqa: E731
new = [(t, g) for t in sorted(e.unseen) for q in e.unseen[t] for g in (q["input"], q["output"]) if 4 <= len(g) * len(g[0]) <= 200 and (n := np.sort(np.bincount(np.ravel(g), minlength=10)))[-1] > n[-2] > 0]
def pairs_of(i, side):
    """Up to 8 grids of one half of the tasks, one a task, that show the operation and few others"""
    rng, out, used = random.Random(f"{i} {side}"), [], set()
    for g in rng.sample(sorted(map(int, b.where[i])), len(b.where[i])):
        if P.half(b.task[g]) == side and b.task[g] not in used and len(b.rivals(g, i)) <= 40: out.append(p.pair(g, i)); used.add(b.task[g])
        if len(out) == 8: break
    return out
paint = lambda i: b.ops[i][-1]                                             # noqa: E731
chosen = {k: [i for i in p.every[k] if b.ops[i][1].find("=") < 0 or b.ops[i][1].endswith(f"={(paint(i) + 1) % 10}")] for k in BP.HELD_COLOURS}       # "around the cells of colour c": one c for each painted colour
ask = {k: [] for k in chosen}
for k, ids in chosen.items():
    for i in ids:
        held = i in p.held[k]; want = a.many if held else a.many // 3; used = set()
        for t, g in random.Random(f"held {i}").sample(new, len(new)):
            if want == 0: break
            if t in used or not BP.never(k, t) or (y := do(i, g)) is None or y.tolist() == g or any((z := do(j, g)) is not None and z.shape == y.shape and (z == y).all() for j in practised if j != i): continue
            ask[k].append((t, g, y.tolist(), i, held)); used.add(t); want -= 1
sides = {(i, not P.half(t)) for v in ask.values() for t, _, _, i, _ in v}; others = [k for k in BP.KINDS if k[0] == "paint" and k[-1] == "#"]
donors = {k: {paint(i): i for i in p.members[k] if b.ops[i][1].find("=") < 0 or b.ops[i][1].endswith(f"={(paint(i) + 1) % 10}")} for k in others}
need = {(i, s) for i, _ in sides for s in (True, False)} | {(i, s) for d in donors.values() for i in d.values() for s in (True, False)}; show = {x: pairs_of(*x) for x in sorted(need)}
flat = [(x, q) for x in show for q in show[x]]; read = collections.defaultdict(list)
for (x, _), d in zip(flat, e.programs_of([q for _, q in flat])): read[x].append(tuple(d.tolist()))
def best(candidates):
    """{x: [programs]} -> {x: the one that is right on most pairs of x}, then the commonest"""
    todo = [(x, d, q) for x, ds in candidates.items() for d in sorted(set(ds)) for q in show[x]]; right = collections.Counter()
    for (x, d, _), ok in zip(todo, e.check([(q["input"], q["output"], d) for _, d, q in todo])[0]): right[x, d] += bool(ok)
    return {x: max(sorted(set(ds)), key=lambda d: (right[x, d], ds.count(d))) for x, ds in candidates.items() if ds}
own = best(read); built = {}
for x in sorted(sides):
    i, s = x; k = next(k for k in chosen if i in chosen[k]); out = []
    for c, j in donors[k].items() if k in donors else ():
        if c == paint(i) or (j, s) not in own: continue
        for q in others:
            if q == k or c not in donors[q] or paint(i) not in donors[q] or (donors[q][c], s) not in own or (donors[q][paint(i)], s) not in own: continue
            old, new_ = own[donors[q][c], s], own[donors[q][paint(i)], s]; out.append(tuple(n if o != n else m for m, o, n in zip(own[j, s], old, new_)))
    built[x] = out
built = best(built); wrong = {(i, s): own.get((next(j for c, j in donors[k].items() if c != paint(i)), s)) for k in chosen for i in chosen[k] for s in (True, False)}; res = collections.defaultdict(dict); items = []
for k, v in ask.items():
    for n, (t, g, y, i, held) in enumerate(v):
        for how, table in (("read", own), ("put together", built), ("other colour", wrong)):
            if (d := table.get((i, not P.half(t)))) is not None: items.append(((t, n), k, held, how, g, y, d))
for (key, k, held, how, *_), ok in zip(items, e.check([(g, y, d) for *_, g, y, d in items])[0]):
    for name in (str(k), "all four"): res[name, held, how][(*key, str(k))] = bool(ok)
out = {"run": e.tag, "epoch": e.trained["epoch"], **{name: {f"{'colours held out' if held else 'colours practised'}, {how}": share(res[name, held, how]) for held in (True, False) for how in ("read", "put together", "other colour") if res[name, held, how]} for name in ["all four", *map(str, chosen)]}}
for name, v in out.items(): print(name, {k: (x["right"], x["ci"], x["n"], x["tasks"]) for k, x in v.items()} if isinstance(v, dict) else v)
(a.out / f"held_colours-{e.tag}.json").write_text(json.dumps(out, indent=1)); print("GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
