"""Does this folder read, run and write a run's programs as the run itself does? Asked on new RE-ARC grids of tasks drawn at random, with each task's own pairs.       run.sh <run> <GPU> check.py [tasks] [tokens in a batch]
  plain        the network reads the demonstrations itself, forced check; its programs handed back must give the same answers, with the pairs' own end places and without
  written      the same programs, really decoded; every answer that the forced check calls right must come out, and no other
  chain        two exchanges and a half turn one after the other, with the programs of the operations practised alone"""
from trained import *
a = arguments(__doc__, tasks=(60, "tasks drawn"), most=(60000, "tokens in a batch")); t0 = time.time(); e = Run(a.run, a.most); clock = lambda: round(time.time() - t0, 1)
print(e.tag, e.trained, f"| {e.steps} codes out of {e.book}, {'all read in every iteration' if e.at_once else 'one an iteration'} | loaded {clock()} s", flush=True)
tasks = random.Random(1).sample(e.tasks, min(a.tasks, len(e.tasks))); Q = [(t, q) for t in tasks for q in e.unseen[t][MEASURE]]
plain = {q["key"]: ok for q, ok, _ in e.answers([e.question(e.own[t], q["input"], q["output"], key=i) for i, (t, q) in enumerate(Q)])}; plain = np.array([plain[i] for i in range(len(Q))]); print("plain", clock(), "s", flush=True)
codes = iter(e.programs_of([p for t in tasks for p in e.own[t]])); read = {t: np.stack([next(codes) for _ in e.own[t]]) for t in tasks}; print("read", clock(), "s", flush=True)
ends = {t: [end_of(p) for p in e.own[t]] for t in tasks}; res = {"run": e.tag, "questions": len(Q), "plain right %": round(100 * plain.mean(), 1)}
for name, more in (("handed back, own end places", lambda t: (ends[t],)), ("handed back, on cells", lambda t: ())):
    ok = e.check([(q["input"], q["output"], read[t], *more(t)) for t, q in Q])[0]; print(name, "checked", clock(), "s", flush=True)
    wrote = np.array([g == q["output"] for g, (_, q) in zip(e.apply([(q["input"], read[t], *more(t)) for t, q in Q]), Q)]); print(name, "written", clock(), "s", flush=True)
    res[name] = {"right %": round(100 * ok.mean(), 1), "as plain %": round(100 * (ok == plain).mean(), 1), "written right %": round(100 * wrote.mean(), 1), "written as checked %": round(100 * (wrote == ok).mean(), 1)}
if e.book:
    jobs, goal = [], []
    for t in tasks:
        y = e.unseen[t][0]["output"]; c = sorted({v for r in y for v in r}); ops = [("exchange", *sorted((c[0], (c[0] + 3) % 10))), ("turn", 2), ("exchange", *sorted((c[-1], (c[-1] + 4) % 10)))]
        jobs.append((y, [e.practised(o, t) for o in ops])); goal.append([y := e.do(o, y) for o in ops])
    got = e.chain(jobs); res["chain, right after 1, 2, 3 %"] = [round(100 * float(np.mean([len(g) > s and g[s] == w[s] for g, w in zip(got, goal)])), 1) for s in range(3)]
res |= {"seconds": clock(), "GiB": round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1), "GiB really used": round(e.torch.cuda.max_memory_allocated() / 2 ** 30, 1)}; print(json.dumps(res, indent=1)); (a.out / f"check-{e.tag}.json").write_text(json.dumps(res, indent=1))
