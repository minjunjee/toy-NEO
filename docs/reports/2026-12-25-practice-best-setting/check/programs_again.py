"""The second report's numbers with the other network code and other questions. go.sh <run> programs_again.py [carry] [lists] [steps] [ops]     Right means: greedy decoding writes the whole answer."""
import sys; RUN, WHAT = sys.argv[1], sys.argv[2:]
from own import *
H = Path(__file__).resolve().parent; O = H.parent / "own"; per = json.loads((O / f"out/programs-{RUN}.json").read_text())["per"]; new = json.loads((O / "data/grids.json").read_text())["unseen"]
n = Net(RUN, 60000); t0 = time.time(); prog = {t: tuple(v["program"]) for t, v in per.items()}; same = pickle.load(open(O / "data/rules.pkl", "rb"))["same"] if WHAT != ["ops"] else None
def ci(v): v = np.array(v, float); b = np.random.default_rng(0).choice(v, (10000, len(v))).mean(1); return f"{100*v.mean():.1f} [{100*np.percentile(b,2.5):.1f}, {100*np.percentile(b,97.5):.1f}]"
def ok(items):
    out = []
    for a in range(0, len(items), 30000): out += [bool(o) for o, _ in n.forced(items[a:a + 30000])]
    return out
say = lambda *w: print(*w, "|", round(time.time() - t0), "s", flush=True)
if "carry" in WHAT:
    R = pickle.load(open(O / "data/rules.pkl", "rb")); pool, table = R["pool"], R["table"]; r = random.Random(77); Q = {}
    for t in per:
        if "elsewhere" not in per[t]: continue
        used, fam, got = set(per[t]["fixed"]), set(), []
        for i in r.sample(range(len(pool)), len(pool)):
            b, g, y = pool[i]; z = table[t][i]
            if i in used or b in same[t] or b in fam or z in (None, g, y) or len(z) * len(z[0]) < 2 or M.tokens(g) + M.tokens(z) > 900: continue
            got.append((g, z)); fam |= set(same[b])
            if len(got) == 20: break
        Q[t] = got
    Q = {t: q for t, q in Q.items() if len(q) >= 8}; keys = [(t, i) for t, q in Q.items() for i in range(len(q))]; res = ok([(*Q[t][i], prog[t]) for t, i in keys]); by = collections.defaultdict(list); [by[t].append(o) for (t, _), o in zip(keys, res)]
    far = sorted(t for t in by if np.mean(by[t]) >= .5); his = {t for t in per if "elsewhere" in per[t] and np.mean(per[t]["elsewhere"]) >= .5}
    say("carry:", len(Q), "tasks,", len(keys), "questions not asked by the colleague | right on half or more", len(far), ci([np.mean(v) >= .5 for v in by.values()]), "| right on a grid", ci([np.mean(v) for v in by.values()]), "\n  his", len(his), "both", len(his & set(far)), "only mine", sorted(set(far) - his), "only his", sorted(his - set(far)), "not asked again", sorted(his - set(Q)))
if "lists" in WHAT:
    V, = M.imported("verifiers"); F = json.loads((O / f"out/lists-{RUN}.json").read_text())["tasks"]; jobs, keys = [], []
    for t, v in F.items():
        cs = [c for c in v["long"] if c["measure"] >= 4]; true = [c for c in cs if all(m and k >= .75 * m for k, m, _ in c["truth"])]
        if not cs: continue
        c = (true or cs)[0]
        for i, p in enumerate(new[t]): jobs.append((T(p["input"]), c)); keys.append((t, i, bool(true)))
    at = [x for x, _ in jobs]; steps = collections.defaultdict(lambda: collections.defaultdict(list))
    for s in range(3):
        todo = [i for i, (_, c) in enumerate(jobs) if len(c["codes"]) > s and at[i]]
        for i, z in zip(todo, n.written([(at[i], jobs[i][1]["codes"][s]) for i in todo])):
            who = jobs[i][1]["truth"][s][2]
            try: w = getattr(V, f"verify_{who}")(at[i])
            except Exception: w = None
            if z and w and z != at[i]: steps[keys[i][0]][s, who].append(z == w)
            at[i] = z
    right = collections.defaultdict(list); [right[t, tr].append(z == T(new[t][i]["output"])) for (t, i, tr), z in zip(keys, at)]
    for (t, tr), v in sorted(right.items(), key=lambda x: (-x[0][1], x[0][0])): print("  ", t, "true" if tr else "right but other steps", "| list right on", sum(v), "of", len(v), "| one piece of 8 + 8", F[t]["plain"], "| steps like the owner's rule", {f"{s + 1}:{w}": f"{sum(x)}/{len(x)}" for (s, w), x in steps[t].items()})
    say("lists:", sum(k[1] for k in right), "true,", sum(k[1] and sum(v) >= 8 for k, v in right.items()), "of them right on 8 of 16 or more")
if "steps" in WHAT:
    P = json.loads((H / "out/prep.json").read_text())["steps"]; keys = [(t, k, i) for t, v in P.items() for k, q in enumerate(v) if q["who"] for i in range(len(q["pairs"]))]; res = ok([(*map(T, P[t][k]["pairs"][i]), prog[P[t][k]["who"][0]]) for t, k, i in keys]) ; by = collections.defaultdict(list); [by[t, k].append(o) for (t, k, _), o in zip(keys, res)]
    old = {(t, k): s for t, v in json.loads((O / f"out/steps-{RUN}.json").read_text())["reach"]["tasks"].items() for k, (s, *_ ) in enumerate(v)}; claimed = [k for k in by if old[k] >= .5]
    say("steps:", len(by), "| he had half or more", len(claimed), "| on new grids still half or more", sum(np.mean(by[k]) >= .5 for k in claimed), "| mean share on his grids", round(100 * np.mean([old[k] for k in claimed])), "on new ones", round(100 * np.mean([np.mean(by[k]) for k in claimed])), "| of the others half or more now", sum(np.mean(v) >= .5 for k, v in by.items() if k not in claimed))
    for k in sorted(claimed, key=lambda k: -np.mean(by[k])): print("  ", k[0], P[k[0]][k[1]]["op"], "by", P[k[0]][k[1]]["who"][:1], f"{old[k]:.0%} -> {np.mean(by[k]):.0%} of {len(by[k])}")
if "ops" in WHAT:
    P = json.loads((H / "out/prep.json").read_text())["ops"]; kept = O / f"out/operations-{RUN}.json"; none = {"either": {"program": None, "share": 0.0}}; old = {json.dumps(r["op"]): r for r in json.loads(kept.read_text())["rows"]} if kept.exists() else collections.defaultdict(lambda: none); lib = sorted({p for t, p in prog.items() if per[t]["choose"] >= 4})
    wrote = n.codes_of([(T(x), T(y)) for q in P for x, y in q["choose"]]); it = iter(wrote); cand = [sorted({*lib, *(tuple(next(it)) for _ in q["choose"])}) for q in P]; hit = collections.Counter(); alive = [(j, d) for j, c in enumerate(cand) for d in c]
    for part in (slice(0, 4), slice(4, 10), slice(10, 20)):
        ask = [(j, d, x, y) for j, d in alive for x, y in P[j]["choose"][part]]
        for (j, d, *_), o in zip(ask, ok([(T(x), T(y), d) for _, d, x, y in ask])): hit[j, d] += o
        alive = [(j, d) for j, d in alive if hit[j, d]]; say(len(ask), "checks", len(alive), "alive")
    best = {j: max((d for i, d in alive if i == j), key=lambda d: hit[j, d], default=None) for j in range(len(P))}; first = {j: old[json.dumps(q["op"])]["either"]["program"] for j, q in enumerate(P)}
    ask = [(j, w, x, y, d) for j, q in enumerate(P) for w, d in (("mine", best[j]), ("his", first[j])) if d for x, y in q["count"]]; got = collections.defaultdict(list)
    for (j, w, *_), o in zip(ask, ok([(T(x), T(y), d) for *_, x, y, d in ask])): got[j, w].append(o)
    f = lambda j, w: np.mean(got[j, w]) if got[j, w] else 0.0; by = collections.defaultdict(list); [by[q["kind"], q["held"]].append(j) for j, q in enumerate(P)]
    say("ops:", len(P), "operations; 80% or more:", "chosen on 20 grids", sum(f(j, "mine") >= .8 for j in best), "| his programs", sum(f(j, "his") >= .8 for j in best), "| on his 6 grids", sum(old[json.dumps(q["op"])]["either"]["share"] >= .8 for q in P), "| half or more: mine", sum(f(j, "mine") >= .5 for j in best), "his", sum(f(j, "his") >= .5 for j in best))
    for (k, held), js in sorted(by.items(), key=lambda x: -np.mean([f(j, "mine") for j in x[1]])): print("  ", k, "(not practised)" if held else "", "| program chosen on 20 grids", [f"{f(j, 'mine'):.0%}" for j in js], "| his", [f"{f(j, 'his'):.0%}" for j in js], "| his 6 grids", [f"{old[json.dumps(P[j]['op'])]['either']['share']:.0%}" for j in js])
print("GiB", round(torch.cuda.max_memory_reserved() / 2**30, 1))
