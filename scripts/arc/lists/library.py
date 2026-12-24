"""A library of programs without names. Unnamed practice pairs are read; a program enters the library when it RUNS: it is the one that explains the most pairs nothing in the library explains yet.
Nobody says which pairs show the same operation. Names are used only at the end, to measure. run.sh <run> <GPU> library.py [pairs] [--out folder]     2 to 8 minutes, 2 GiB. Writes library-<run>.json, a list of programs:
`library(e.tag)` of trained.py reads it. library_bank.py is the same for a run that also practised the 22 kinds of the bank."""
from trained import *


def simple(e, side, n, r):
    """n pairs (task, input, output, operation) of a turn or an exchange on grids of one half of the tasks, each telling its operation"""
    small = [(t, g) for t in sorted(e.own) if P.half(t) == side for q in e.own[t] for g in (q["input"], q["output"]) if len(g) * len(g[0]) <= 150]; out = []
    while len(out) < n:
        o = r.choice([x for x in OPERATIONS if x[0] == r.choice(("turn", "exchange"))]); t, g = r.choice(small); y = e.do(o, g)
        if y != g and len(e.rules.alike([g], [y])) == 1: out.append((t, g, y, o))
    return out


def found(e, pool, near=60):
    """(the library, the numbers of the pairs it does not explain) from unnamed pairs (task, input, output, ..): every pair is tried with the `near` programs whose codes look most like its own"""
    t0, wrote = time.time(), {}
    for q, _, w in e.answers([e.question([{"input": x[1], "output": x[2]}], x[1], x[2], key=j) for j, x in enumerate(pool)]): wrote[q["key"]] = tuple(w["chosen"][0].tolist())
    count = collections.Counter(wrote.values()); D = list(count); V = np.stack([e.codes[list(d)].numpy().ravel() for d in D]); at = {d: i for i, d in enumerate(D)}; order = np.argsort(-(V @ V.T), 1)[:, :near]
    print(len(pool), "pairs without names,", len(D), "different programs", round(time.time() - t0), "s", flush=True)
    ask = [e.question(None, x[1], x[2], D[c], key=(int(c), j)) for j, x in enumerate(pool) for c in order[at[wrote[j]]]]; does = collections.defaultdict(set)
    for q, ok, _ in e.answers(ask):
        if ok: does[q["key"][0]].add(q["key"][1])
    print(len(ask), "checks", round(time.time() - t0), "s", flush=True); left, out = set(range(len(pool))), []
    while does:
        c = max(does, key=lambda c: (len(does[c] & left), count[D[c]])); new = does.pop(c) & left
        if len(new) < 3: break
        if len({pool[j][0] for j in new}) >= 3: out.append(D[c]); left -= new                    # it has to work on grids of three tasks
    return out, left


if __name__ == "__main__":
    a = arguments(__doc__, pairs=(700, "unnamed pairs that are read")); t0 = time.time(); e = Run(a.run, 20000); r = random.Random(5); pool = simple(e, True, a.pairs, r); lib, left = found(e, pool)
    print("library", len(lib), "programs; pairs explained", f"{1 - len(left) / len(pool):.0%}", "| of the pairs not explained, turns 1, 3, 6, 7:", f"{np.mean([group(pool[j][3]) == GROUPS[2] for j in left]):.0%}")
    test = simple(e, False, 400, r); hit = collections.defaultdict(list)                     # measuring with names, on grids of the other half of the tasks
    ks = [(k, j) for k in range(len(lib)) for j in range(len(test))]
    for (k, j), ok in zip(ks, e.check([(*test[j][1:3], lib[k]) for k, j in ks])[0]): hit[k, test[j][3]].append(bool(ok))
    owners = collections.Counter(o for (k, o), v in hit.items() if len(v) >= 2 and np.mean(v) >= .8); asked = collections.Counter(x[3] for x in test); res = {"run": e.tag, "programs": len(lib), "pairs explained %": round(100 - 100 * len(left) / len(pool), 1)}
    for g in GROUPS:
        mine = [o for o in OPERATIONS if asked[o] >= 2 and group(o) == g]; res[g] = {"operations asked at least twice": len(mine), "with a library program that does them on 80% of new grids": sum(owners[o] > 0 for o in mine), "with exactly one": sum(owners[o] == 1 for o in mine)}
    print(json.dumps(res), round(time.time() - t0), "s, GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1)); (a.out / f"library-{e.tag}.json").write_text(json.dumps(lib))
