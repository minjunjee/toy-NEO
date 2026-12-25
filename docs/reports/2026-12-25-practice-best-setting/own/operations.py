"""Question 4: does one fixed program do an operation on new grids? Programs are chosen on 6 grids of one half of the tasks and counted on 6 of the other half (MARKS.md).  run.sh <run> operations.py     After programs.py. Writes out/operations-<run>.json"""
from trained import *
import pickle
H = Path(__file__).resolve().parent; a = arguments(__doc__, near=(0, "programs of tasks tried for an operation, those most like what its pairs write; 0 is all")); t0 = time.time(); e = Run(a.run); D = pickle.load(open(H / "data/ops.pkl", "rb")); per = json.loads((H / f"out/programs-{e.tag}.json").read_text())["per"]
say = lambda *w: print(*w, "|", round(time.time() - t0), "s", flush=True); ops_, kind = D["ops"], D["kind"]; owners = collections.defaultdict(list)
for t, v in per.items(): owners[tuple(v["program"])].append(t)
own = sorted(owners); choose = {i: sorted(D["ask"][i][True], key=lambda q: tokens(q[1]) + tokens(q[2])) for i in ops_}; count = {i: D["ask"][i][False] for i in ops_}
jobs = [(i, x, y) for i in ops_ for _, x, y in choose[i]]; wrote = collections.defaultdict(collections.Counter)
for (i, *_), c in zip(jobs, e.programs_of([{"input": x, "output": y} for _, x, y in jobs])): wrote[i][tuple(c.tolist())] += 1
hit = collections.defaultdict(dict)
def ask(items):                                                    # (operation, program, which grids): right on how many
    qs = [(i, d, w, x, y) for i, d, w in items for _, x, y in (choose[i][:2] if w == "two" else choose[i] if w == "choose" else count[i])]; n = collections.Counter()
    for (i, d, w, *_), ok in zip(qs, e.check([(x, y, d) for *_, d, _, x, y in qs])[0]): n[i, d, w] += bool(ok)
    for i, d, w in items: hit[i, w][d] = n[i, d, w]
V = np.stack([e.codes[list(d)].numpy().ravel() for d in own])
def like(i): return own if not a.near else [own[k] for k in np.argsort(-(V @ np.mean([e.codes[list(d)].numpy().ravel() * n for d, n in wrote[i].items()], 0)), kind="stable")[: a.near]]
ask([(i, d, "two") for i in ops_ for d in like(i)]); say(a.near or "all", "of", len(own), "programs of tasks tried on the two smallest choosing grids of", len(ops_), "operations")
ask([(i, d, "choose") for i in ops_ for d in {*wrote[i], *(d for d in own if hit[i, "two"].get(d))}]); best = {}
for i in ops_:
    n = hit[i, "choose"]; pick = lambda ds: max(sorted(ds), key=lambda d: (n[d], wrote[i][d]), default=None)  # noqa: B023,E731
    best[i] = {"shown": pick(wrote[i]), "tasks": pick([d for d in own if d in n]), "either": pick(n)}
ask([(i, d, "count") for i in ops_ for d in {d for d in best[i].values() if d}]); say("counted")
r = random.Random(4); other = {i: best[r.choice([j for j in ops_ if j != i and (j in D["sets"]["simple"]) == (i in D["sets"]["simple"])])]["either"] for i in ops_}; ask([(i, other[i], "count") for i in ops_ if other[i] not in hit[i, "count"]])
row = {}
for i in ops_:
    n = len(count[i]); share_of = lambda d: hit[i, "count"][d] / n if d else 0.0  # noqa: B023,E731
    row[i] = dict(op=ops_[i], kind=kind[i], grids=n, whole=sorted(D["whole"].get(kind[i], ())), other=share_of(other[i]), **{w: dict(program=best[i][w], share=share_of(best[i][w]), chosen=(hit[i, "choose"][best[i][w]] / len(choose[i])) if best[i][w] else 0, tasks=owners.get(best[i][w], [])) for w in best[i]})
print(e.tag, e.trained); out = {}
for name, ids in D["sets"].items():
    by = collections.defaultdict(list)
    for i in ids: by[kind[i]].append(row[i])
    for part, ks in ((" ".join(p), [k for k in by if bool(by[k][0]["whole"]) == w]) for p, w in ((("a whole rule of a task",), True), (("only a part",), False))):
        ks_ = [by[k] for k in ks]; rows = [v for k in ks_ for v in k]
        if rows: out[f"{name}, {part}"] = {w: dict(kinds=len(ks), exist_kinds=sum(np.mean([v[w]["share"] >= .8 for v in k]) > .5 for k in ks_), operations=len(rows), exist=sum(v[w]["share"] >= .8 for v in rows), mean_over_kinds=round(100 * np.mean([np.mean([v[w]["share"] for v in k]) for k in ks_]), 1)) for w in ("shown", "tasks", "either")} | {"another": round(100 * np.mean([np.mean([v["other"] for v in k]) for k in ks_]), 1)}
    print(name); [print("   ", k, "| operations", len(v), "| exist", *(f"{w} {sum(x[w]['share'] >= .8 for x in v)}" for w in ("shown", "tasks", "either")), "| right", *(f"{w} {100 * np.mean([x[w]['share'] for x in v]):.0f}%" for w in ("shown", "tasks", "either")), f"| another operation's {100 * np.mean([x['other'] for x in v]):.0f}% | whole rule of", v[0]["whole"][:4], "| supplied by", [t for t, _ in collections.Counter(t for x in v if x["tasks"]["share"] >= .8 for t in x["tasks"]["tasks"]).most_common(4)]) for k, v in by.items()]
for k, v in out.items(): print(k, v)
(H / f"out/operations-{e.tag}.json").write_text(json.dumps(dict(run=e.tag, summary=out, rows=list(row.values())), default=float)); say("GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
