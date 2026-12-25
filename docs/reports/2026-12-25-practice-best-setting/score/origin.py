"""Which training tasks does each program of the library owe its place to? library_bank.py made once more with a log: the pairs that wrote a program and those that let it in. Writes out/origin.json"""
from trained import *
from library import simple
OUT = Path(__file__).resolve().parent / "out"; t0 = time.time(); e = Run(sys.argv[1], 20000); r = random.Random(5)
import bank_practice as BP
p = BP.practice(); b = p.bank; O = [int(i) for k in BP.KINDS for i in p.members[k]]; p.members |= {i: [i] for i in O}
pool = [(t, g, y, ("simple", o)) for t, g, y, o in simple(e, True, 8 * len(OPERATIONS), r)]
for i in O:                                                                                        # as in library_bank.py, line by line, or the draws differ
    got = {}
    for _ in range(48):
        if len(got) == 8: break
        try: d = p.draw(r.getrandbits(48), (i,))
        except RuntimeError: break
        for g in (*d["shown"], d["asked"]):
            q = p.pair(g, i)
            if P.half(b.task[g]) and b.task[g] not in got and len(q["input"]) * len(q["input"][0]) <= 150 and len(q["output"]) * len(q["output"][0]) <= 250: got[b.task[g]] = (b.task[g], q["input"], q["output"], ("bank", i)); break
    pool += got.values()
lib = library(e.tag, REPORTS, "library_bank"); wrote = [tuple(map(int, c)) for c in e.programs_of([{"input": x[1], "output": x[2]} for x in pool], short=False)]; print(len(pool), "pairs", len(set(wrote)), "programs;", sum(d in set(wrote) for d in lib), "of", len(lib), "of the library among them", round(time.time() - t0), "s", flush=True)
V = np.stack([e.codes[list(d)].numpy().ravel() for d in lib]); W = np.stack([e.codes[list(d)].numpy().ravel() for d in wrote]); near = np.argsort(-(W @ V.T), 1)[:, :60]
ask = [(k, j) for j in range(len(pool)) for k in near[j]]; ok = e.check([(pool[j][1], pool[j][2], lib[k]) for k, j in ask])[0]; does = collections.defaultdict(set)
for (k, j), o in zip(ask, ok):
    if o: does[int(k)].add(j)
left, out = set(range(len(pool))), []
for k, d in enumerate(lib):                                                                        # the library stands in the order in which its programs came in
    new = does[k] & left; left -= new; out.append({"wrote it": sorted(pool[j][0] for j in range(len(pool)) if wrote[j] == d), "let it in": sorted(pool[j][0] for j in new), "explains": sorted(pool[j][0] for j in does[k])})
(OUT / "origin.json").write_text(json.dumps(out)); print(len(ask), "checks", round(time.time() - t0), "s; programs that came in with fewer than 3 new pairs here:", sum(len(o["let it in"]) < 3 for o in out), "GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
