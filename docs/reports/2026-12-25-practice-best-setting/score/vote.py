"""The run's own way to answer: views (ten of each turn, colours renamed, one demonstration left out in turn), every answer written and turned back, votes counted; a copy of the input is no answer. As evaluate.py does it, but the
renamings are drawn at random and not balanced.
go.sh vote.py <training|evaluation> <found file> <whole|private> [grids a task]
  whole    80 views of the task as it is, for every task of the file with a list, on the new grids of training tasks (the evaluation tasks have been voted on when the run was evaluated). "one": what the task's programs write upright
  private  16 views of what is left behind a first step that stood, for every such step of the file (at most STEPS a task, those whose rest looks shortest first)
Writes out/<whole|private>-<found file>.json"""
import trained
from trained import *
from view import *
import mdl_model
from search import Desk, ways, barred, ARC
OUT, STEPS = Path(__file__).resolve().parent / "out", 4; split, file, what, many = sys.argv[2], sys.argv[3], sys.argv[4], int((sys.argv[5:] + ["4"])[0]); found = json.loads((OUT / f"found-{file}.json").read_text())
e = Run(sys.argv[1]); c, torch, t0 = e.common, e.torch, time.time(); longest = e.model.config.max_seq_len; act_ = lambda a: (a[0], tuple(a[1]) if isinstance(a[1], list) else a[1])  # noqa: E731
tasks = {t: {k: [(tup(p["input"]), tup(p["output"]) if k == "train" else None) for p in v] for k, v in json.loads((ARC / split / f"{t}.json").read_text()).items() if k in ("train", "test")} for t in found}
asked = {t: [tup(p["input"]) for p in e.unseen[t][:many]] if split == "training" else [x for x, _ in v["test"]] for t, v in tasks.items()}; cases = []                   # (task, name, pairs, asked grids, views)
if what == "whole": cases = [(t, "whole", tasks[t]["train"], asked[t], 80) for t, v in found.items() if v["lists"]]
else:
    d = Desk(e, [tuple(x) for x in library(e.tag, REPORTS, "library_bank")]); todo = [(t, act_(a)) for t, v in sorted(found.items()) for a, ok, of in v["private"] if ok == of]; way = {(t, a): (ways(a, frozenset(barred(t) if split == "training" else ()))[0],) for t, a in todo}
    zs = iter(d.run([(x, way[k]) for k in todo for x in (*(x for x, _ in tasks[k[0]]["train"]), *asked[k[0]])])); by = collections.defaultdict(list)
    for t, a in todo:
        ps = tasks[t]["train"]; mid, last = [next(zs) for _ in ps], [next(zs) for _ in asked[t]]
        if all(mid): by[t].append((sum(map(tokens, mid)), t, json.dumps(a), [(z, y) for z, (_, y) in zip(mid, ps)], last, 16))
    cases = [k[1:] for v in by.values() for k in sorted(v, key=lambda k: k[0])[:STEPS]]; print(len(todo), "first steps stood in", len(by), "tasks", flush=True)


def ask(pairs, x, turn, m):
    q = mdl_model.sequence(c, [{"input": a, "output": b} for a, b in pairs], {"input": x, "output": [[0]]}, longest, turn, m); q["grid"] = x; return q


jobs, inside = [], lambda *gs: {x for g in gs for r in g for x in r}
for n, (t, name, ps, xs, views) in enumerate(cases):
    need = min(930, 40 + 2 * max(tokens(g) for p in ps for g in p))
    for g, x in enumerate(xs):
        if x is None: continue
        r, know = random.Random(f"{t} {name} {g}"), inside(x, *(a for p in ps for a in p)); jobs.append((need, n, g, 0, None, ask(ps, x, 0, None)))
        for v in range(views):
            some = [p for i, p in enumerate(ps) if i != v % len(ps)] or ps; fixed = know - inside(x, *(a for p in some for a in p)); free = [k for k in range(10) if k not in fixed]; m = torch.arange(c.VOCAB_SIZE); m[free] = torch.tensor(r.sample(free, len(free)))
            jobs.append((need, n, g, v % 8, tuple(m[:10].tolist()), ask(some, x, v % 8, m)))
jobs.sort(key=lambda j: j[0]); res = [{"task": t, "name": name, "one": [None] * len(xs), "votes": [collections.Counter() for _ in xs]} for t, name, _, xs, _ in cases]; print(len(jobs), "answers to write for", len({k[0] for k in cases}), "tasks,", len(cases), "cases", flush=True)
for k in range(0, len(jobs), 3000):
    torch.cuda.empty_cache()
    part = jobs[k:k + 3000]; trained.FULL = part[-1][0]
    for (_, n, g, turn, m, _), z in zip(part, e.greedy([j[-1] for j in part], slots=32000)):
        if m is None: res[n]["one"][g] = z
        elif z is not None and (z := back(tup(z), (turn, m))) != cases[n][3][g]: res[n]["votes"][g][z] += 1
    print(k + len(part), round(time.time() - t0), "s", flush=True)
for r_ in res: r_["votes"] = [w.most_common(10) for w in r_["votes"]]
(OUT / f"{what}-{file}.json").write_text(json.dumps(res))
