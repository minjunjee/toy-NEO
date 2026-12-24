"""library.py for a run that also practised the bank: unnamed pairs, among them every turn, every exchange and every operation of the 22 kinds equally often, because a program enters the library only when it explains pairs of three
tasks (drawn as in training, 4000 pairs hold only 110 of the 379 operations that often, and no more could be found). A program enters when it RUNS, nobody says which pairs belong together; names are used only to draw the pairs and,
at the end, to measure. run.sh <run> <GPU> library_bank.py [pairs an operation] [programs tried for a pair] [--out folder]     Writes library_bank-<run>.json, a list of programs."""
from trained import *
from library import found, simple
a = arguments(__doc__, pairs=(8, "unnamed pairs of every practised operation"), near=(60, "programs tried for a pair")); t0 = time.time(); e = Run(a.run, 20000); r = random.Random(5)
import bank_practice as BP
p = BP.practice(); b = p.bank; name = lambda o: group(o[1]) if o[0] == "simple" else "bank"; O = [int(i) for k in BP.KINDS for i in p.members[k]]; p.members |= {i: [i] for i in O}
turned = lambda side, n: [(t, g, y, ("simple", o)) for t, g, y, o in simple(e, side, n * len(OPERATIONS), r)]
def banked(side, each):
    out = []
    for i in O:
        got = {}                                                                               # one pair a task, each telling its operation as in training
        for _ in range(6 * each):
            if len(got) == each: break
            try: d = p.draw(r.getrandbits(48), (i,))
            except RuntimeError: break
            for g in (*d["shown"], d["asked"]):
                q = p.pair(g, i)
                if P.half(b.task[g]) == side and b.task[g] not in got and len(q["input"]) * len(q["input"][0]) <= 150 and len(q["output"]) * len(q["output"][0]) <= 250: got[b.task[g]] = (b.task[g], q["input"], q["output"], ("bank", i)); break
        out += got.values()
    return out
pool = turned(True, a.pairs) + banked(True, a.pairs); shown = collections.Counter(x[3] for x in pool); print("practised operations", len(O) + len(OPERATIONS), "| with three pairs or more", sum(v >= 3 for v in shown.values()), round(time.time() - t0), "s", flush=True); lib, left = found(e, pool, a.near)
part = {n: f"{np.mean([j not in left for j, x in enumerate(pool) if name(x[3]) == n]):.0%}" for n in (*GROUPS, "bank")}; print("library", len(lib), "programs; pairs explained", part, flush=True)
# measuring, with names, on grids of the other half: every library program near the operation's own reading is asked
test = turned(False, 8) + banked(False, 4); vector = lambda d: e.codes[list(d)].numpy().ravel(); own = [vector(d) for d in e.programs_of([{"input": x[1], "output": x[2]} for x in test], short=False)]
W = np.stack([vector(d) for d in lib]) if lib else np.zeros((0, 192)); by = collections.defaultdict(list)
for j, x in enumerate(test): by[x[3]].append(j)
ks = [(int(k), i) for o, js in by.items() for k in sorted({int(k) for j in js for k in np.argsort(-(W @ own[j]))[:40]}) for i in js]; hit = collections.defaultdict(lambda: collections.defaultdict(list))
for (k, i), ok in zip(ks, e.check([(*test[i][1:3], lib[k]) for k, i in ks])[0]): hit[test[i][3]][k].append(bool(ok))
for n in (*GROUPS, "bank"):
    mine = [o for o in by if name(o) == n and len(by[o]) >= 2]; have = [sum(np.mean(v) >= .8 for v in hit[o].values()) for o in mine]
    print(n, "| operations asked at least twice", len(mine), "| with a library program that does them on 80% of the other half's grids", sum(h > 0 for h in have), "| with exactly one", sum(h == 1 for h in have))
print(round(time.time() - t0), "s, GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1)); (a.out / f"library_bank-{e.tag}.json").write_text(json.dumps(lib))
