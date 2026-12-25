"""Did a run that practised the bank learn the operations or its 1,738 grids? The questions of the practice itself (one to three pairs shown, one grid asked, forced check), by kind, asked on: grids it was practised on; the bank's
grids of tasks that never met the kind; new RE-ARC grids of tasks that met it; new RE-ARC grids of tasks that never met it.       run.sh <run> 1 pool.py [questions a kind]     Writes pool-<run>.json"""
from trained import *
a = arguments(__doc__, many=(60, "questions a kind and place")); e = Run(a.run, 20000)
import ops, bank as B, bank_practice as BP
p = BP.practice(); b = p.bank; Q = []; PLACES = ("practised grids", "bank, tasks that never met it", "new grids, tasks that met it", "new grids, tasks that never met it")
do = lambda op, g: B.result(ops.View(np.asarray(g, np.int8)), b.ops[op])
new = [(t, g) for t in sorted(e.unseen) for q in e.unseen[t] for g in (q["input"], q["output"]) if 4 <= len(g) * len(g[0]) <= B.CELLS and (n := np.bincount(np.ravel(g), minlength=10)).max() < n.sum() and (n == n.max()).sum() == 1]
for k in BP.KINDS:
    for place, where in zip(PLACES[:2], (None, p.new)):
        for s in range(a.many):
            try: q = p.draw(1000 * s + 17, (k,), where)
            except RuntimeError: break
            y = p.pair(q["asked"], q["op"]); Q.append(e.question([p.pair(g, q["op"]) for g in q["shown"]], y["input"], y["output"], key=(p.task[q["asked"]], s, str(k), place)))
    for place, met in zip(PLACES[2:], (True, False)):
        rng = random.Random(f"{k} {place}"); got = 0; used = collections.Counter()
        for t, g in rng.sample(new, len(new)):
            if got == a.many: break
            if BP.never(k, t) == met or used[t] >= 2: continue
            q = p.draw(rng.getrandbits(40), (k,)); y = do(q["op"], g)
            if y is None or y.tolist() == g or t in {p.task[s] for s in q["shown"]}: continue
            if any((z := do(int(r), g)) is not None and z.tolist() != y.tolist() for s in q["shown"] for r in b.rivals(s, q["op"])[:60]): continue
            Q.append(e.question([p.pair(s, q["op"]) for s in q["shown"]], g, y.tolist(), key=(t, got, str(k), place))); got += 1; used[t] += 1
res = collections.defaultdict(dict)
for q, ok, _ in e.answers(Q): t, s, k, place = q["key"]; res[k, place][t, s] = bool(ok); res["all", place][t, s, k] = bool(ok)
out = {k: {pl: share(res[k, pl]) for pl in PLACES if res[k, pl]} for k in ["all", *map(str, BP.KINDS)]}
for k, v in out.items(): print({pl: (x["right"], x["n"], x["tasks"]) for pl, x in v.items()} if k != "all" else v, k)
(a.out / f"pool-{e.tag}.json").write_text(json.dumps(out, indent=1))
