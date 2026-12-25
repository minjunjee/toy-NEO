"""Does ONE FIXED program of an operation do that operation on new grids of tasks that never met it?       run.sh <run> <GPU> measure_operations.py [questions a kind] [earlier run] [--out folder]     (CKPT=tiny.epoch100.pt before it: one in the middle)
Asked on RE-ARC grids no run was trained on. A fixed program: one whole program written by one of up to 8 pairs on grids of the OTHER half of the tasks, the one that does the job on most of those 8 when it is run. Beside it: the program of
another operation of the same group whose answer differs, and the program read fresh from one pair. Names of operations are used here for measuring only. 2 to 8 minutes, 2 GiB. Writes operations-<run>.json.
With the name of an earlier run behind the number, <run> writes no fixed programs but is handed those the earlier one had here, with the codes as they were then (its fixed_programs-<earlier run>.json and its last
checkpoint): the same programs on the same new grids before and after more training, so what is lost is lost by the programs that had the meaning. Writes operations-<run>-with-programs-of-<earlier run>.json."""
from trained import *
a = arguments(__doc__, many=(40, "questions a kind"), earlier=("", "a run whose fixed programs are used")); MANY = a.many; e = Run(a.run, 20000)
import kinds, ops, bank as B, bank_practice as BP
p = BP.practice(); b = p.bank; print(e.tag, " | ".join(f"{k} {v}" for k, v in e.trained.items()), flush=True)
parts = lambda x: {("act", x[0])} | ({("thing", x[1].split("|")[0]), ("which", x[1].split("|")[2])} if len(x) > 1 and isinstance(x[1], str) and "|" in x[1] else {("how", *x[1:])}) | ({("place", x[2]), ("colour", x[4])} if x[0] == "paint" else {("how", *x[2:])} if len(x) > 2 and "|" in str(x[1]) else set())
have = set().union(*map(parts, BP.KINDS)); G = collections.defaultdict(list)
for i, op in enumerate(b.ops):
    if len({b.task[g] for g in b.where[i]}) >= 4: G[kinds.general(op)].append(i)
practised = np.array([i for k in BP.KINDS for i in p.members[k]])
def overlap(k):
    A = np.concatenate([practised, p.simple]); w = [(i, g) for i in G[k][:10] for g in b.where[i][:100]]; return np.mean([(b.table[g, A] == b.table[g, i]).any() for i, g in w])
combos = [k for k in G if k not in BP.KINDS and k not in BP.HELD_OUT and k[0] not in ("turn", "exchange") and parts(k) <= have and overlap(k) <= .75]
turn = lambda t: [i for i in G[kinds.general(("turn", t))] if b.ops[i] == ("turn", t)][0]
sets = {"exchange": {("exchange",): [int(i) for i in p.simple if b.ops[i][0] == "exchange"]}, "turns 2, 4, 5": {("turn", t): [turn(t)] for t in (2, 4, 5)}, "turns 1, 3, 6, 7": {("turn", t): [turn(t)] for t in (1, 3, 6, 7)},
        "practised kinds": {k: p.members[k] for k in BP.KINDS}, "new combinations of practised parts": {k: G[k] for k in combos}, "kinds held out": {k: p.members[k] for k in BP.HELD_OUT}}
def shows(op, side, many, rng):
    """pairs that show the operation and tell it from the practised ones, on grids of one half of the tasks"""
    out, tasks = [], set()
    for g in rng.sample(list(b.where[op]), min(60, len(b.where[op]))):
        if P.half(b.task[g]) != side or b.task[g] in tasks: continue
        if len(b.rivals(g, op)) > 40: continue
        out.append(int(g)); tasks.add(b.task[g])
        if len(out) == many: break
    return out
def fixed(todo):
    """{(op, side): one whole program}: of the programs written by up to 8 pairs of that half, the one that is right on the most of these pairs when it is run (then the commonest). Never looks at the half it is asked on."""
    show = {(op, side): shows(op, side, 8, random.Random(f"{op} {side}")) for op, side in todo}; got = collections.defaultdict(list); right = collections.Counter()
    keys = [(k, p.pair(g, k[0])) for k in show for g in show[k]]
    for (k, _), d in zip(keys, e.programs_of([x for _, x in keys], short=False)): got[k].append(tuple(d.tolist()))
    tried = [(k, d, p.pair(g, k[0])) for k in got for d in sorted(set(got[k])) for g in show[k]]
    for (k, d, _), ok in zip(tried, e.check([(x["input"], x["output"], d) for _, d, x in tried])[0]): right[k, d] += bool(ok)
    out = {k: max(sorted(set(v)), key=lambda d: (right[k, d], v.count(d))) for k, v in got.items()}
    return out, float(np.mean([np.mean([d == out[k] for d in v]) for k, v in got.items()]))
do = lambda op, g: B.result(ops.View(np.asarray(g, np.int8)), b.ops[op])
unseen = [(t, g) for t in sorted(e.unseen) for q in e.unseen[t][:6] for g in (q["input"], q["output"]) if 4 <= len(g) * len(g[0]) <= 200]
asked = collections.defaultdict(list)
for name, ks in sets.items():
    for k, members in ks.items():
        rng = random.Random(f"asked {k}"); pool = rng.sample(unseen, len(unseen)); per = MANY * (3 if len(ks) < 5 and name != "kinds held out" else 1); used = collections.Counter()
        for t, g in pool:
            if len(asked[name, k]) >= per: break
            if used[t] >= 2: continue
            n = np.bincount(np.asarray(g).ravel(), minlength=10)
            if (n == n.max()).sum() != 1: continue                                                  # the bank's operations need one commonest colour
            if name == "practised kinds" and not BP.never(k, t): continue
            if name.startswith("turns") and members and b.ops[members[0]][1] not in e.rules.kept_back(t): continue
            if name == "exchange" and not e.spliced.without_exchanges(t): continue
            for op in rng.sample(members, min(12, len(members))):
                y = do(op, g)
                if y is None or y.tolist() == g: continue
                if name in ("new combinations of practised parts", "kinds held out") and any((z := do(int(i), g)) is not None and z.tolist() == y.tolist() for i in np.concatenate([practised, p.simple])): continue
                asked[name, k].append((t, g, op, y.tolist())); used[t] += 1; break
need = sorted({(op, not P.half(t)) for v in asked.values() for t, _, op, _ in v}); handed = a.out / f"fixed_programs-{a.earlier or e.tag}.json"
if a.earlier:
    got = json.loads(handed.read_text()); table, same = {(op, bool(s)): tuple(d) for op, s, d in got["programs"]}, got["same"]; before = e.torch.load(folder(a.earlier)[0] / "pretrain/tiny.pt", map_location="cpu", weights_only=False)["model_state"]
    if lacking := set(need) - set(table): raise SystemExit(f"{handed} lacks {len(lacking)} of the {len(need)} programs asked here; was it made with the same number of questions?")
    vectors = e.torch.nn.functional.normalize(before[next(k for k in before if k.endswith("program.codes"))].float(), dim=-1)
    print(f"programs of {a.earlier}; the largest difference between its codes and those of {e.tag}:", round(float((vectors - e.codes).abs().max()), 6), flush=True)
else:
    table, same = fixed(need); vectors = e.codes; handed.write_text(json.dumps({"same": same, "programs": [[int(op), int(s), [int(c) for c in table[op, s]]] for op, s in need if (op, s) in table]}))
give = lambda op, s: vectors[list(table[op, s])].numpy() if a.earlier else table[op, s]
print("operations asked", len({o for o, _ in need}), "| pairs that write exactly the fixed program of their operation", round(100 * same, 1), "%", flush=True)
qs, fresh = [], []
for (name, k), v in asked.items():
    ops_here = sorted({op for *_, op, _ in v} | set().union(*({o for *_, o, _ in w} for (n2, _), w in asked.items() if n2 == name)))
    for n, (t, g, op, y) in enumerate(v):
        s = not P.half(t)
        if (op, s) not in table: continue
        qs.append(e.question(None, g, y, give(op, s), key=(t, n, name, k, "its own fixed program")))
        rng = random.Random(f"other {k} {n}"); other = [o for o in rng.sample(ops_here, min(20, len(ops_here))) if (o, s) in table and o != op and (z := do(o, g)) is not None and z.tolist() != y]
        if other: qs.append(e.question(None, g, y, give(other[0], s), key=(t, n, name, k, "another operation's program")))
        one = shows(op, s, 1, random.Random(f"fresh {k} {n}"))
        if one: fresh.append(e.question([p.pair(one[0], op)], g, y, key=(t, n, name, k, "read fresh from one pair")))
res = collections.defaultdict(dict)
for q, ok, _ in e.answers(qs) + e.answers(fresh): t, n, name, k, how = q["key"]; res[name, how][t, k, n] = bool(ok); res[name, k, how][t, n] = bool(ok)
out = {"run": e.tag, **({"fixed programs of": a.earlier} if a.earlier else {}), "epoch": e.trained["epoch"], "pairs that write exactly the fixed program %": round(100 * same, 1)}
for name in sets:
    out[name] = {how: share(res[name, how]) for how in ("its own fixed program", "another operation's program", "read fresh from one pair") if res[name, how]}
    d = collections.Counter(table[op, s] for op, s in need if any(op in m for m in sets[name].values()) and s); out[name]["different programs / operations"] = [len(d), sum(d.values())]
    print(f"{name:38}", {h: ((v["right"], v["ci"], v["n"]) if isinstance(v, dict) else v) for h, v in out[name].items()}, flush=True)
    if len(sets[name]) > 4:
        out[name]["by kind"] = {str(k): [share(res[name, k, h]).get("right") for h in ("its own fixed program", "read fresh from one pair")] + [len(res[name, k, "its own fixed program"])] for k in sets[name] if res[name, k, "its own fixed program"]}
        for k, v in out[name]["by kind"].items(): print("     ", v, k)
(a.out / f"operations-{e.tag}{f'-with-programs-of-{a.earlier}' if a.earlier else ''}.json").write_text(json.dumps(out, indent=1)); print("GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
