"""library.py for a run that also practised the bank: unnamed pairs, among them every turn, every exchange and every operation of the 22 kinds equally often, because a program enters the library only when it explains pairs of three
tasks (drawn as in training, 4000 pairs hold only 110 of the 379 operations that often, and no more could be found). A program enters when it RUNS, nobody says which pairs belong together; names are used only to draw the pairs and,
at the end, to measure. run.sh <run> <GPU> library_bank.py [pairs an operation] [programs tried for a pair] [--out folder]     Writes library_bank-<run>.json, a list of programs, and library_bank-<run>-counts.json,
how many of them do each operation."""
from trained import *
from library import found, simple


class Pairs:
    """The unnamed pairs of one half of the tasks, (task, input, output, operation)"""

    def __init__(s, e):
        import bank_practice as BP
        s.e, s.r = e, random.Random(5); s.p = p = BP.practice(); s.b = p.bank; s.O = [int(i) for k in BP.KINDS for i in p.members[k]]; p.members |= {i: [i] for i in s.O}

    def turned(s, side, n): return [(t, g, y, ("simple", o)) for t, g, y, o in simple(s.e, side, n * len(OPERATIONS), s.r)]

    def banked(s, side, each):
        out, p, b, r = [], s.p, s.b, s.r
        for i in s.O:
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


if __name__ == "__main__":
    a = arguments(__doc__, pairs=(8, "unnamed pairs of every practised operation"), near=(60, "programs tried for a pair")); t0 = time.time(); e = Run(a.run, 20000); s = Pairs(e); name = lambda o: group(o[1]) if o[0] == "simple" else "bank"  # noqa: E731
    pool = s.turned(True, a.pairs) + s.banked(True, a.pairs); shown = collections.Counter(x[3] for x in pool); print("practised operations", len(s.O) + len(OPERATIONS), "| with three pairs or more", sum(v >= 3 for v in shown.values()), round(time.time() - t0), "s", flush=True); lib, left = found(e, pool, a.near) if not os.environ.get("COUNT_ONLY") else (library(e.tag, a.out, "library_bank"), range(len(pool)))        # COUNT_ONLY=1 before run.sh: the library is there, only how many of its programs do each operation
    part = {n: f"{np.mean([j not in left for j, x in enumerate(pool) if name(x[3]) == n]):.0%}" for n in (*GROUPS, "bank")}; print("library", len(lib), "programs; pairs explained", part, flush=True); os.environ.get("COUNT_ONLY") or save_programs(lib, a.out, "library_bank", e.tag)
    # measuring, with names, on grids of the other half: every library program near the operation's own reading is asked
    test = s.turned(False, 8) + s.banked(False, 4); vector = e.look; own = [vector(d) for d in e.programs_of([{"input": x[1], "output": x[2]} for x in test], short=False)]
    W = np.stack([vector(d) for d in lib]) if lib else np.zeros((0, len(own[0]))); by = collections.defaultdict(list)
    for j, x in enumerate(test): by[x[3]].append(j)
    ks = [(int(k), i) for o, js in by.items() for k in sorted({int(k) for j in js for k in np.argsort(-(W @ own[j]))[:40]}) for i in js]; hit = collections.defaultdict(lambda: collections.defaultdict(list))
    for (k, i), ok in zip(ks, e.check([(*test[i][1:3], lib[k]) for k, i in ks])[0]): hit[test[i][3]][k].append(bool(ok))
    counts, summed = [], {}
    for n in (*GROUPS, "bank"):
        mine = [o for o in by if name(o) == n and len(by[o]) >= 2]; have = [int(sum(np.mean(v) >= .8 for v in hit[o].values())) for o in mine]; counts += [[n, str(o[1] if o[0] == "simple" else s.b.ops[o[1]]), len(by[o]), h] for o, h in zip(mine, have)]
        summed[n] = {"operations asked at least twice": len(mine), "with a library program that does them on 80% of the other half's grids": sum(h > 0 for h in have), "with exactly one": sum(h == 1 for h in have)}; print(n, "|", " | ".join(f"{k} {v}" for k, v in summed[n].items()))
    (a.out / f"library_bank-{e.tag}-counts.json").write_text(json.dumps({"pairs": len(pool), "programs tried for a pair": a.near, "compared by": LOOK, "programs": len(lib), "pairs explained": part, **summed, "operations": counts}))
    print(round(time.time() - t0), "s, GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
