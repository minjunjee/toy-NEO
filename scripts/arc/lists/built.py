"""One unseen step: a training task's rule and one practised operation, shown as ONE pair. Does a search over one split find the operation, and does the list then write new grids?
run.sh <run> <GPU> built.py [tasks] [seconds] [--out folder]     about 50 seconds a task, 5.5 GiB. Writes built-<run>.json (`summary`), and every candidate into cache/built-<run>.pkl, which stays out of the repository.
  can          the network carries the built operation out on all shown grids        gives         all demonstrations are right, each from the codes of the others
  rules        likeliest: the split under which the demonstrations are likeliest, minus ln 104 for naming one of 104 places; place by codes: the same operation, its place where the rest looks most like a stored program;
               gives: straight if that gives every demonstration, else the likeliest split that does; known: the likeliest split whose rest a stored program gives. For each: what it takes, and new grids right
  plain right  only the grids where the task's rule alone, read off the same demonstrations without the operation, is right"""
from split import *

PRICE = np.log(104)


def questions(e, many):
    """For `many` tasks: demonstrations on the task's own pairs and on new grids; an operation never met, turn 2, 4 or 5, an exchange; last and first. "plain": the new grids without the operation."""
    do, small, asked = doing(e), lambda p: tokens(p[0]) + tokens(p[1]) <= 900, []
    tasks = [t for t in sorted(e.own) if sum(map(small, as_pairs(e.own[t]))) >= 3 and len(e.unseen[t]) >= 9]; random.Random(0).shuffle(tasks)
    for t in tasks[:many]:
        new, kept, bare = as_pairs(e.unseen[t]), e.rules.kept_back(t), e.spliced.without_exchanges(t)
        for shown, base in (("own", [p for p in as_pairs(e.own[t]) if small(p)][:3]), ("new", new[:3])):
            query, ys, rng, turns = new[3:9], [y for _, y in base], random.Random(f"built {t}"), [("turn", k) for k in range(1, 8)]; rng.shuffle(turns)
            cs = sorted({c for y in ys for r in y for c in r}); swaps = [("exchange", a, b) for i, a in enumerate(cs) for b in cs[i + 1:]]; rng.shuffle(swaps)
            for kind, among in (("turn never met", [o for o in turns if o[1] in kept]), ("turn 2, 4, 5", [o for o in turns if group(o) == GROUPS[1]]), ("exchange", swaps)):
                for place in ("last", "first"):
                    for o in among:                                              # the first that the demonstrations tell and that changes every shown grid
                        if place == "last": good = e.rules.told(o, ys, query[0][1]) and all(do(o, y) != y for y in ys); put = lambda ps: [(x, do(o, y)) for x, y in ps]  # noqa: B023, E731
                        else: good = all(do(o, x) != x for x, _ in base); put = lambda ps: [(do(inverse(o), x), y) for x, y in ps]                  # noqa: B023, E731    shown: (x', rule(o(x'))) with o(x') = x
                        if good: asked.append({"task": t, "shown": shown, "kind": kind, "built": (place, o), "never": o[1] in kept if o[0] == "turn" else bare, "demos": put(base), "new": put(query), "plain": query, "base": base, "skip": ()}); break
    return asked


# --- what the search found -------------------------------------------------------------------------------------------------------------------------------

S = lambda r: r["place"] == "none"  # noqa: E731
alike = lambda a, b: a == b or a[0] == "turn" and {a[1], b[1]} == {1, 3}  # noqa: E731    one of the two undoes the other
gives = lambda r: r["can"] and all(r["loo"])  # noqa: E731
built = lambda q: next(r for r in q["rows"] if (r["place"], r["op"]) == q["built"])  # noqa: E731
right = lambda q, r: [bool(a and b) for a, b in zip(r["new"], r["new op"])]  # noqa: E731
def likeliest(q): return max((r for r in q["rows"] if S(r) or r["can"] and "new" in r), key=lambda r: total(r) - (0 if S(r) else PRICE))
def by_codes(q):
    r = likeliest(q); both = [c for c in q["rows"] if not S(c) and c["can"] and "new" in c and alike(c["op"], r["op"]) and total(c) > total(r) - 10] if not S(r) else [r]
    return max(both, key=lambda c: (c["known"][0]["alike"] if c.get("known") else 0, total(c)))
def every(q): return q["rows"][0] if all(q["rows"][0]["loo"]) else max(filter(gives, q["rows"]), key=total, default=q["rows"][0])
def known(q): return max((r for r in q["rows"] if not S(r) and r["can"] and r.get("known") and r["known"][0]["ok"] and all(r["known"][0]["ok"])), key=total, default=q["rows"][0])
RULES = {"likeliest": likeliest, "place by codes": by_codes, "gives": every, "known": known}


def summary(qs):
    out, sort = {"questions": len(qs), "tasks": len({q["task"] for q in qs})}, lambda q, r: "straight" if S(r) else "built" if (r["place"], r["op"]) == q["built"] else "other place" if alike(r["op"], q["built"][1]) else "another operation"
    kind = lambda q: group(q["built"][1]); works = lambda q: kind(q) != GROUPS[2]  # noqa: E731
    sets = {**{g: (lambda q, g=g: kind(q) == g) for g in GROUPS}, "exchange or turn 2,4,5": works, "the same, never met": lambda q: works(q) and q["never"], "the same, rule then operation": lambda q: works(q) and q["built"][0] == "last",
            "the same, operation then rule": lambda q: works(q) and q["built"][0] == "first"}
    for shown in ("own", "new"):
        for name, f in sets.items():
            g = [(i, q) for i, q in enumerate(qs) if q["shown"] == shown and f(q)]
            if not g: continue
            brief = lambda d: [(s := share(d))["right"], s["ci"]]; one = lambda f: brief({(q["task"], i): bool(f(q)) for i, q in g})  # noqa: B023, E731
            each = lambda f, only=False: brief({(q["task"], i, j): v for i, q in g for j, v in enumerate(f(q)) if not only or q["plain right"][j]})  # noqa: B023, E731
            row = {"questions": len(g), "tasks": len({q["task"] for _, q in g}), "can": one(lambda q: built(q)["can"]), "gives, built": one(lambda q: all(built(q)["loo"])), "gives, straight": one(lambda q: all(q["rows"][0]["loo"]))}
            for rn, rule in RULES.items(): row[rn] = {"takes": {w: one(lambda q: sort(q, rule(q)) == w)[0] for w in ("built", "other place", "another operation", "straight")}, "new grids right": each(lambda q: right(q, rule(q))), "where plain right": each(lambda q: right(q, rule(q)), True)}  # noqa: B023
            row |= {"straight": {"new grids right": each(lambda q: right(q, q["rows"][0])), "where plain right": each(lambda q: right(q, q["rows"][0]), True)}, "split told": {"new grids right": each(lambda q: right(q, built(q))), "where plain right": each(lambda q: right(q, built(q)), True)},
                    "the plain rule, nothing added": each(lambda q: q["plain right"]), "grids where plain right": sum(sum(q["plain right"]) for _, q in g)}
            out[f"demonstrations on {'the own trained' if shown == 'own' else 'new'} grids | {name}"] = row
    return out


if __name__ == "__main__":
    a = arguments(__doc__, tasks=(70, "tasks"), seconds=(1e9, "stop after so long")); e = Run(a.run); lib = library_of(e, sorted(e.own)); asked, done, t0 = questions(e, a.tasks), [], time.time(); print(len(asked), "questions", flush=True)
    for k in range(0, len(asked), 60):
        part = asked[k:k + 60]; search(e, part, lib); answers(e, part, picked, lib); codes = iter(read(e, [p for q in part for p in q["base"]]))
        ok = iter(e.check([(x, y, c, ends_of(q["base"])) for q in part for c in [np.stack([next(codes) for _ in q["base"]])] for x, y in q["plain"]])[0])       # the plain rule on the same new grids: the ceiling
        for q in part: q["plain right"] = [bool(next(ok)) for _ in q["plain"]]; done.append(slim(q))
        print(k + len(part), round(time.time() - t0), "s", flush=True); (HERE / f"cache/built-{e.tag}.pkl").write_bytes(pickle.dumps(done))
        if time.time() - t0 > a.seconds: break
    res = {"run": e.tag, **summary(done)}; print(json.dumps(res, indent=1), "GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1)); (a.out / f"built-{e.tag}.json").write_text(json.dumps(res, indent=1))
