"""Lists of operations with real greedy decoding: one run of the network for each operation, and a step reads the grid that the step before really wrote.
run.sh <run> <GPU> chain_greedy.py [grids a task] [tasks] [--out folder]     15 minutes, 3 GiB. Writes chain-<run>.json, and every step of every chain into cache/chain-<run>-rows.json, which stays out of the repository.
Starts: "true" = the true output of an unseen RE-ARC pair; "own" = what the run itself writes for that pair's input with the task's own program, right or wrong.
Lists of six operations, drawn on the true chain so that every operation changes the grid it meets:
  exchange; turn 2,4,5 (codes of their own); both (kind drawn evenly, then an operation of the kind); both, no shared turn.
Programs: "fixed" = the commonest code at every place, read on grids of the other half of the tasks; "three pairs" = the programs of three pairs that show it, as they come."""
from trained import *
a = arguments(__doc__, grids=(2, "unseen grids a task"), many=(400, "tasks")); began = time.time(); e = Run(a.run, 20000)
rng0 = random.Random(0); tasks = list(e.tasks); rng0.shuffle(tasks); tasks = sorted(tasks[:a.many])
EX, TU = [o for o in OPERATIONS if o[0] == "exchange"], [o for o in OPERATIONS if o[0] == "turn"]
LISTS = {"exchange": lambda r: EX, "turn 2,4,5": lambda r: [o for o in TU if group(o) == GROUPS[1]], "both": lambda r: EX if r.random() < .5 else TU,
         "both, no shared turn": lambda r: EX if r.random() < .5 else [o for o in TU if group(o) == GROUPS[1]]}
STEPS, WITH_OWN = 6, ("exchange", "both, no shared turn")
starts = {(t, n): p for t in tasks for n, p in enumerate(e.unseen[t][:a.grids])}
own = dict(zip(starts, e.greedy([e.question(e.own[t], p["input"], p["output"]) for (t, n), p in starts.items()])))
own_right = {k: own[k] == starts[k]["output"] for k in starts}
print("the task's own step", share(own_right), "no grid at all %", round(100 * np.mean([own[k] is None for k in starts]), 1), round(time.time() - began), "s", flush=True)
# the forced check of the same questions: how often do "every token most likely" and real decoding agree?
forced = {q["key"]: r for q, r, _ in e.answers([e.question(e.own[t], p["input"], p["output"], key=(t, n)) for (t, n), p in starts.items()])}
print("the same by the forced check", share(forced), "differ on", sum(forced[k] != own_right[k] for k in starts), flush=True)

asked, group_of = [], {}
for (t, n), p in starts.items():
    if not own_right[t, n]: continue
    y, r = own[t, n], random.Random(f"ops {t} {n}")
    never, met = P.asked_after(t, [q["output"] for q in e.own[t]], y, r, e.rules, e.spliced)
    for o in never + met:
        again = P.met_all_the_same(t, [q["input"] for q in e.own[t]] + [p["input"]], y, e.do(o, y), e.rules, e.spliced)
        group_of[t, n, o] = "met" if o in met else "never met, not strictly" if again else "never met, strictly"
        asked.append((t, n, o))
after = {k: z == e.do(k[2], own[k[:2]]) for k, z in zip(asked, e.apply([(own[t, n], e.practised(o, t)) for t, n, o in asked], again=False))}
after = {f"{g} | {k}": share({key: r for key, r in after.items() if group_of[key] == g and group(key[2]) == k}) for g in ("never met, strictly", "met") for k in GROUPS}
print("one operation after the task's own right answer", {k: v["right"] for k, v in after.items()}, flush=True)

class Chain:
    def __init__(c, key, kind, source, begin, ops, truth, grid):
        c.key, c.kind, c.source, c.begin, c.ops, c.truth, c.grid, c.log = key, kind, source, begin, ops, truth, grid, []
def program(o, task, source, r):
    return e.practised(o, task) if source == "fixed" else r.choice(e.alone.of(o, P.half(task)))["values"]
chains = []
for (t, n), p in starts.items():
    y = p["output"]
    for kind, among in LISTS.items():
        r, ops, truth = random.Random(f"chain {t} {n} {kind}"), [], [y]
        for _ in range(STEPS):
            good = [o for o in among(r) if e.do(o, truth[-1]) != truth[-1]] or [o for o in OPERATIONS if e.do(o, truth[-1]) != truth[-1] and (kind == "both" or group(o) != GROUPS[2])] if kind.startswith("both") else [o for o in among(r) if e.do(o, truth[-1]) != truth[-1]]
            if not good: break
            ops.append(r.choice(good)); truth.append(e.do(ops[-1], truth[-1]))
        if len(ops) < STEPS: continue
        for source in ("fixed", "three pairs") if kind == "both" else ("fixed",):
            chains.append(Chain((t, n), kind, source, "true", ops, truth, y))
            if source == "fixed" and kind in WITH_OWN and not own_right[t, n]:
                chains.append(Chain((t, n), kind, source, "own", ops, truth, own[t, n]))
def which_turn(x, z): return [u for u in range(8) if e.do(("turn", u), x) == z]
for s in range(STEPS):
    todo = [c for c in chains if c.grid is not None]
    got = e.apply([(c.grid, program(c.ops[s], c.key[0], c.source, random.Random(f"{c.key} {c.kind} {s}"))) for c in todo], again=False)
    for c, z in zip(todo, got):
        goal = e.do(c.ops[s], c.grid)
        c.log.append(dict(op=c.ops[s], size=[len(c.grid), len(c.grid[0])], step_right=z == goal, true_right=z == c.truth[s + 1], grid=z is not None,
                          wrote_turn=which_turn(c.grid, z) if c.ops[s][0] == "turn" and z is not None else None,
                          cells_wrong=None if z is None or (len(z), len(z[0])) != (len(goal), len(goal[0])) else int((np.array(z) != np.array(goal)).sum())))
        c.grid = z
    print("step", s + 1, len(todo), "written", round(time.time() - began), "s", flush=True)
res = dict(run=e.tag, grids=len(starts), tasks=len(tasks), own_step=share(own_right), own_step_forced=share(forced), forced_and_greedy_differ=sum(forced[k] != own_right[k] for k in starts), one_operation_after_the_tasks_own_right_answer=after, chain={}, step={}, with_own_step={}, one_run={})
ok = lambda c, m: len(c.log) >= m and c.log[m - 1]["true_right"]
sel = lambda **w: [c for c in chains if all(getattr(c, k) == v for k, v in w.items())]
for kind in LISTS:
    for source in ("fixed", "three pairs"):
        A = sel(kind=kind, source=source, begin="true")
        if not A: continue
        res["chain"][f"{kind} | {source}"] = {m: share({c.key: ok(c, m) for c in A}) for m in range(1, STEPS + 1)}
        if source == "fixed" and kind in WITH_OWN:
            by = {c.key: c for c in A}; wrong = {c.key: c for c in sel(kind=kind, source=source, begin="own")}
            res["with_own_step"][kind] = {"1 (the task alone)": share({k: own_right[k] for k in by}),
                                          **{f"{m + 1}": share({k: own_right[k] and ok(by[k], m) for k in by}) for m in range(1, STEPS + 1)},
                                          "of the chains whose own step is right": {f"{m + 1}": share({k: ok(by[k], m) for k in by if own_right[k]}) for m in range(1, STEPS + 1)},
                                          "right at the end though the own step was wrong": sum(ok(c, m) for c in wrong.values() for m in range(1, STEPS + 1)),
                                          "own step wrong: each operation right on the wrong grid it was given": share({(c.key[0], c.key[1], s): l["step_right"] for c in wrong.values() for s, l in enumerate(c.log)})}
for source in ("fixed", "three pairs"):
    for begin in ("true", "own"):
        for g in GROUPS:
            rows = {(c.key[0], c.key[1], c.kind, s): l["step_right"] for c in sel(source=source, begin=begin) for s, l in enumerate(c.log) if group(l["op"]) == g}
            if rows: res["step"][f"{source} | begins with {begin} | {g}"] = share(rows)
# the same operations in ONE run of six iterations, their programs side by side, no grid between (forced check)
one = []
for kind in WITH_OWN:
    for c in sel(kind=kind, source="fixed", begin="true"):
        for m in (1, 2, 3):
            if len({*c.ops[:m]}) == m and c.truth[m] not in c.truth[:m]: one.append(e.question(None, c.truth[0], c.truth[m], np.stack([e.practised(o, c.key[0]) for o in c.ops[:m]]), key=(*c.key, kind, m)))
one = {q["key"]: r for q, r, _ in e.answers(one)}
for kind in WITH_OWN:
    for m in (1, 2, 3): res["one_run"][f"{kind}, {m} side by side"] = share({k: r for k, r in one.items() if k[2:] == (kind, m)})
# what the shared program writes
conf = collections.defaultdict(collections.Counter)
for c in sel(source="fixed"):
    for l in c.log:
        if l["op"][0] == "turn": conf[l["op"][1]][",".join(map(str, l["wrote_turn"])) if l["wrote_turn"] else "another grid" if l["grid"] else "no grid"] += 1
res["asked for turn -> wrote"] = {k: dict(v.most_common()) for k, v in sorted(conf.items())}
res["seconds"] = round(time.time() - began)
(a.out / f"chain-{e.tag}.json").write_text(json.dumps(res, indent=1)); (HERE / f"cache/chain-{e.tag}-rows.json").write_text(json.dumps([dict(key=c.key, kind=c.kind, source=c.source, begin=c.begin, log=c.log) for c in chains]))
print(json.dumps(res, indent=0), "GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
