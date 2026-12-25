"""Question 2: which tasks can be written as a list of programs that OTHER tasks, with other rules, wrote for themselves? The search and the acceptance are those of write_lists.py; no private step; a task may not use a program that a task with its own rule wrote.
run.sh <run> own_lists.py [tasks] [real or shuffled]    after programs.py. Fewer tasks: those that are one hand-written rule after another first, then those with a list of operations found by hand, then random ones. Writes out/lists-<run>.json"""
from trained import *
import pickle, write_lists as W, rules
from split import as_pairs, tup
H = Path(__file__).resolve().parent; a = arguments(__doc__, many=(160, "tasks"), floor=("real", "real or shuffled")); t0 = time.time(); e = Run(a.run); R = pickle.load(open(H / "data/rules.pkl", "rb")); same = R["same"]; per = json.loads((H / f"out/programs-{e.tag}.json").read_text())["per"]
owners = collections.defaultdict(list)
for t, v in per.items():
    if v["choose"] >= 4: owners[tuple(v["program"])].append(t)
lib = sorted(owners); say = lambda *w: print(*w, "|", round(time.time() - t0), "s", flush=True)
mix = np.random.default_rng(3); stand = [tuple(x) for x in np.stack([mix.permutation(c) for c in np.array(lib).T], 1).tolist()] if a.floor == "shuffled" else lib      # the code at every place from another program
hand = [t for t, v in json.loads((H / "data/two-rules.json").read_text()).items() if any(R["solves"][l[0]][t] <= 4 and R["solves"][l[1]][t] <= 4 for l in v)]; rest = [t for t in sorted(e.own) if t not in hand]
more = sorted(t for t, ls in pickle.load(open(H / "data/steps.pkl", "rb"))["tasks"].items() if t in rest and min(map(len, ls)) > 1)      # lists of two or three operations found by hand
L = {t: min(tokens(p["input"]) + tokens(p["output"]) for p in e.own[t]) for t in e.own}                                                # the search writes out hundreds of grids for the smallest pair of a task: 115 tasks where it has over 250 tokens are left out, they would take more than half of the time
ts = (sorted(hand) + more + random.Random(7).sample(r_ := [t for t in rest if t not in more], len(r_)))
ts = [t for t in ts if L[t] <= 250][: a.many]
Q = [{"task": t, "kind": "one rule after another" if t in hand else "operations by hand" if t in more else "other", "pairs": as_pairs(e.own[t]), "judge": as_pairs(e.unseen[t][JUDGE]), "measure": as_pairs(e.unseen[t][MEASURE]), "barred": {k for k, d in enumerate(lib) if set(owners[d]) & same[t]}} for t in ts]
d = W.Desk(e, stand); r = random.Random(2); say(e.tag, e.trained, len(Q), "tasks,", len(lib), "programs of", sum(map(len, owners.values())), "tasks,", a.floor)
W.undoers(d, [r.choice(ps) for t in r.sample(sorted(e.own), 200) if (ps := [tup(q["input"]) for q in e.own[t] if len(q["input"]) * len(q["input"][0]) <= 60])][:30]); say(len(d.undo), "are undone by another one")
for k in range(0, len(Q), W.TOGETHER):
    part = Q[k:k + W.TOGETHER]; W.one_piece(d, part); W.search(d, part)
    for these in ((1, 2), (3,)): W.judge(d, [(q, c) for q in part if not q["accepted"] for c in q["cands"] if len(c["steps"]) in these])
    say(k + len(part), "judged", dict(d.done)); d.wrote, d.asked, d.codes = {}, {}, {}
W.doubts(d, Q)
def truth(q, c):
    """for every step: on the 16 new grids, how often it writes what the rule of one owner of its program gives; [(right, asked, owner)]"""
    at, out = [x for x, _ in q["judge"] + q["measure"]], []
    for k, s in zip(c["numbers"], c["steps"]):
        z = d.write([(g, s) for g in at]); n = {o: sum(rules.give(o, g) == w for g, w in zip(at, z) if g and w and g != w) for o in owners[lib[k]]}; o = max(sorted(n), key=n.get)
        out.append((n[o], sum(bool(g and w and g != w) for g, w in zip(at, z)), o)); at = z
    return out
res = {"run": e.tag, "programs": len(lib), "floor": a.floor, "tasks": {}, "work": dict(d.done)}
for q in Q:
    long = [c for c in q["accepted"] if len(c["steps"]) > 1]; one = [c for c in q["accepted"] if len(c["steps"]) == 1]; v = res["tasks"][q["task"]] = {"lists_long": len(long), "lists_one": len(one), "kind": q["kind"], "plain": [q["plain"]["judge"], q["plain"]["measure"]], "tried": len(q["cands"]), "doubt": q.get("doubt", "")}
    for name, cs in (("one", one[:1]), ("long", long[:12])): v[name] = [dict(numbers=c["numbers"], codes=[lib[k] for k in c["numbers"]], owners=[owners[lib[k]] for k in c["numbers"]], judge=c["judge"], measure=c["measure"], without=c["without"], truth=truth(q, c)) for c in cs]
true = lambda c: all(m and n >= .75 * m for n, m, _ in c["truth"])  # noqa: E731
for name in ("one", "long"):
    has = {t: v[name] for t, v in res["tasks"].items() if v[name]}; ok = {t: [c for c in cs if c["measure"] >= 4] for t, cs in has.items()}; ok = {t: cs for t, cs in ok.items() if cs}; real = {t: [c for c in cs if true(c)] for t, cs in ok.items()}; real = {t: cs for t, cs in real.items() if cs}
    res[name] = dict(accepted=len(has), first_right_on_counting=sum(cs[0]["measure"] >= 4 for cs in has.values()), some_right_on_counting=len(ok), true_steps=sorted(real)); say(name, "| accepted", len(has), "| the first list right on 4 of the 8 counting grids", res[name]["first_right_on_counting"], "| every step does its owner's rule", len(real), sorted(real))
    if name == "long":
        for t, cs in has.items(): c = next(iter(real.get(t, ok.get(t, cs)))); print("  ", t, res["tasks"][t]["kind"], c["numbers"], "choosing", c["judge"], "without", c["without"], "counting", c["measure"], "| one piece", res["tasks"][t]["plain"], "| steps as the owner's rule", [f"{o} {n}/{m}" for n, m, o in c["truth"]], res["tasks"][t]["doubt"])
        use = collections.defaultdict(set); [use[tuple(x)].add(t) for t, cs in ok.items() for x in cs[0]["codes"]]; shared = {d_: ts_ for d_, ts_ in use.items() if len(ts_) > 1 and any(s not in same[t] for t in ts_ for s in ts_)}; say("programs in the lists of two tasks with other rules:", {" ".join(map(str, k)): sorted(v) for k, v in shared.items()})
(H / f"out/lists-{e.tag}{'' if a.floor == 'real' else '-' + a.floor}.json").write_text(json.dumps(res, default=int)); say("GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
