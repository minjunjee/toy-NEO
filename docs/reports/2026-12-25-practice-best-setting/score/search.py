"""Which tasks can be written as a list of library programs that gives every demonstration? Demonstrations only; the asked grids are written, never compared here with an answer.
go.sh search.py <training|evaluation> [first task] [last task] [name]     Writes out/found-<name>.json
A step is an act, (a family of acts.json, the colours it is given), run in one of its ways (program, turn, ten new colours); ("alone", program) is a program that is not clean, run as it is and only as a whole list. For a training task the programs that owe their
place in the library to it or to a twin are left out (`barred`).
  1. every act with colours of the smallest demonstration is run on it; acts with the same grid z are one first step
  2. every act that could make the answer of z is asked for it by the forced check; a list that gives the smallest demonstration is asked for the others, every step written
     no more than MOST tokens a question (counted in the log)
  3. with DEPTH=3 in the environment and only where nothing shorter gives all demonstrations: from the FIRST grids closest to the answer every act once more, from the SECOND closest of those the last step
  private: behind each of the PRIVATE closest first steps the rest is read off the demonstrations; it stands if every demonstration is right with the codes of the others
Every list that stands is then run on the asked grids and on the demonstrations in WAYS ways: as it was found, then with other programs of the same families, other colours for what the act does not name, and turns that change nothing."""
from trained import *
from view import *
from mdl_edit_list import same_rule
SHOW, FIRST, SECOND, PRIVATE, WAYS, KEEP, TOGETHER, MOST = 4, 4, 40, 24, 8, 8, 25, 400000
LOUD, DEPTH, OUT, ARC = "LOUD" in os.environ, int(os.environ.get("DEPTH", 2)), Path(__file__).resolve().parent / "out", DATA / "arc/ARC-AGI/data"
colours = lambda g: frozenset(c for r in g for c in r)  # noqa: E731
_f = json.loads((OUT / "acts.json").read_text()); FAM, UNCLEAN = _f["families"], _f["unclean"]; FREE = {int(k): {t for t, c in v if c is None} for k, v in json.loads((OUT / "free.json").read_text()).items()}; ORIGIN = json.loads((OUT / "origin.json").read_text())


@functools.lru_cache(None)
def family(task):
    got = new = {task}
    while new: new = {s for t in new for s in same_rule(t)} - got; got = got | new
    return got


def barred(task):
    """The programs that would not be in the library without the grids of this task and its twins: fewer than three pairs of three other tasks let them in, or only these grids wrote them"""
    fam = family(task); out = set()
    for k, o in enumerate(ORIGIN):
        if len({t for t in o["let it in"] if t not in fam}) < min(3, len(set(o["let it in"]))) or o["wrote it"] and set(o["wrote it"]) <= fam: out.add(k)
    return out


def far(a, b):
    """How far a grid is from the answer: the share of cells that differ, more than 1 if the size differs"""
    return sum(x != y for r, s in zip(a, b) for x, y in zip(r, s)) / (len(a) * len(a[0])) if size(a) == size(b) else 1 + abs(np.log(len(a) * len(a[0]) / len(b) / len(b[0])))


def acts(may, out):
    """Every act with colours a demonstration has, but for the programs that are barred"""
    todo = [(i, c) for i, f in enumerate(FAM) if any(w[0] not in out for w in f["ways"]) for c in (itertools.combinations if f["either"] else itertools.permutations)(sorted(may), f["own"])]; return todo, [("alone", k) for k in UNCLEAN if k not in out]


def goes(act, has):
    """Has the act something to do on a grid with these colours? What it paints may be new, its other colour has to be there; an act that does not paint needs one of its colours there"""
    if not act[1]: return True
    p = FAM[act[0]]["paints"]; return any(c in has for c in act[1]) if p is None else all(c in has for n, c in enumerate(act[1]) if n != p)


class Change:
    """What is seen of a pair of grids before any program is run"""
    def __init__(s, a, b):
        s.has, s.all = colours(a), colours(a) | colours(b); s.ratio = [len(b) / len(a), len(b[0]) / len(a[0])]; s.step = [(len(a) < len(b)) - (len(a) > len(b)), (len(a[0]) < len(b[0])) - (len(a[0]) > len(b[0]))]
        count = collections.Counter(x for r in a for x in r); s.counts = sorted(count.values()) == sorted(collections.Counter(x for r in b for x in r).values()); s.ground = count.most_common(1)[0][0]
        pairs = {(x, y) for r, q in zip(a, b) for x, y in zip(r, q)} if size(a) == size(b) else (); s.new, s.over, s.left = {y for x, y in pairs if x != y}, {x for x, y in pairs if x != y}, {x for x, y in pairs if x == y}

    def by(s, act):
        """May the act have done it, going by the marks that acts.py saw on the probe grids?"""
        if act[0] == "alone": return True
        f = FAM[act[0]]
        if not goes(act, s.has) or not (s.ratio == f["ratio"] if f["ratio"] else s.step in f["sizes"]): return False
        if f["paints"] is None: return set(act[1]) <= s.all and (s.counts or not f["keeps counts"])
        new = act[1][f["paints"]]; sort = lambda c: "AB"[act[1].index(c)] if c in act[1] else "G" if c == s.ground else "O"; return s.new == {new} and all(sort(c) in f["over"] for c in s.over) and all(sort(c) in f["leaves"] for c in s.left if c != new)  # noqa: E731


@functools.lru_cache(None)
def ways(act, out):
    """[(program, turn, new colours)] of an act, without the barred programs"""
    return [(act[1], 0, None)] if act[0] == "alone" else [(k, t, renaming(act[1], o) if o else None) for k, t, o in FAM[act[0]]["ways"] if k not in out]


def more_ways(act, out, first, r):
    """`first`, then the act in WAYS - 1 other ways"""
    if act[0] == "alone": return [first] * WAYS
    fam = [w for w in FAM[act[0]]["ways"] if w[0] not in out]; res = [first]
    for n in range(1, WAYS): k, t, o = fam[n % len(fam)]; res.append((k, r.choice([0, *range(1, 8)]) if len(FREE[k]) == 7 else t, renaming(act[1], o, r)))
    return res


class Desk:
    def __init__(d, e, lib): d.e, d.lib, d.wrote, d.asked, d.done = e, lib, {}, {}, collections.Counter()
    def write(d, items):
        """[(grid, way)] -> grids; None where none came out or none went in"""
        todo = [i for i in dict.fromkeys(items) if i[0] is not None and i not in d.wrote]; d.done["written"] += len(todo)
        for (g, w), z in zip(todo, d.e.apply([(there(g, w[1:]), d.lib[w[0]]) for g, w in todo], slots=60000, rows=512) if todo else []): d.wrote[g, w] = z and back(tup(z), w[1:])
        return [None if g is None else d.wrote[g, w] for g, w in items]
    def check(d, items):
        """[(grid, answer, way)] -> right?"""
        todo = [i for i in dict.fromkeys(items) if i[0] is not None and i not in d.asked]; d.done["checked"] += len(todo)
        if todo: d.asked.update(zip(todo, map(bool, d.e.check([(there(a, w[1:]), there(b, w[1:]), d.lib[w[0]]) for a, b, w in todo])[0])))
        return [a is not None and d.asked[a, b, w] for a, b, w in items]
    def most(d, items, grids):
        """No more than MOST tokens a question are asked for last steps; what is over is counted, the nearest grids came first"""
        used, out = collections.Counter(), []
        for i in items:
            used[id(i[0])] += sum(map(tokens, grids(i)))
            if used[id(i[0])] <= MOST: out.append(i)
        d.done["not asked, too long"] += len(items) - len(out); return out
    def run(d, jobs):
        """[(grid, ways)] -> what the list makes of it, every grid in between written"""
        at = [g for g, _ in jobs]
        for s in range(max((len(w) for _, w in jobs), default=0)):
            todo = [i for i, (_, w) in enumerate(jobs) if len(w) > s]
            for i, z in zip(todo, d.write([(at[i], jobs[i][1][s]) for i in todo])): at[i] = z
        return at
    def read(d, pairs):
        d.done["read"] += len(pairs); return [tuple(map(int, c)) for c in d.e.programs_of([{"input": a, "output": b} for a, b in pairs])] if pairs else []


def give(d, todo):
    """[(question, acts, ways)], lists that give the smallest demonstration: each is asked for the others; the count of all and those that give every one go to the question"""
    todo = list({(id(q), fs, ws): (q, fs, ws) for q, fs, ws in todo}.values()); ask = [(ws, x, y) for q, _, ws in todo for x, y in q["pairs"][1:]]
    ok = iter(d.check([(z, y, ws[-1]) for z, (ws, _, y) in zip(d.run([(x, ws[:-1]) for ws, x, _ in ask]), ask)]))
    for q, fs, ws in todo:
        row = [next(ok) for _ in q["pairs"][1:]]; q["tried"].append([len(fs), sum(row), len(row)])
        if all(row): q["lists"].append((fs, ws))


def search(d, Q):
    say = lambda what, t=time.time(): times.update({what: round(time.time() - t - sum(times.values()) + before)}); before = sum(times.values()); then = lambda what: (say(what), LOUD and print("   ", what, dict(d.done), dict(times), flush=True))  # noqa: E731
    for q in Q: q["lists"], q["tried"], q["private"], q["z"] = [], [], [], collections.defaultdict(list); (q["acts"], q["alone"]) = acts(q["may"][0], q["barred"]); q["way"] = lambda a, q=q: ways(a, q["barred"])
    # 1. first steps, and lists of one
    jobs = [(q, a) for q in Q for a in q["acts"] if goes(a, colours(q["pairs"][0][0]))]
    for (q, a), z in zip(jobs, d.write([(q["pairs"][0][0], q["way"](a)[0]) for q, a in jobs])):
        if z and z != q["pairs"][0][0] and colours(z) <= q["may"][0]: q["z"][z].append(a)
    then("first steps"); ones = [(q, (a,), (w,)) for q in Q for c in (Change(*q["pairs"][0]),) for a in q["acts"] + q["alone"] if c.by(a) for w in q["way"](a)[:4]]; ok = d.check([(*q["pairs"][0], w) for q, _, (w,) in ones]); give(d, [o for o, k in zip(ones, ok) if k]); then("lists of one")
    # 2. lists of two
    twos = [(q, z, a, w) for q in Q for z in sorted(q["z"], key=lambda z: far(z, q["pairs"][0][1])) if z != q["pairs"][0][1] for c in (Change(z, q["pairs"][0][1]),) for a in q["acts"] if c.by(a) for w in q["way"](a)[:1]]; twos = d.most(twos, lambda t: (t[1], t[0]["pairs"][0][1])); then(f"last steps chosen")
    ok = d.check([(z, q["pairs"][0][1], w) for q, z, _, w in twos]); then("asked")
    give(d, [(q, (f, a), (q["way"](f)[0], w)) for (q, z, a, w), k in zip(twos, ok) if k for f in q["z"][z][:SHOW]]); then("lists of two")
    # private rests
    near = {id(q): sorted((z for z in q["z"] if z != q["pairs"][0][1]), key=lambda z: far(z, q["pairs"][0][1])) for q in Q}; jobs = [(q, q["z"][z][0], [(x, (q["way"](q["z"][z][0])[0],)) for x, _ in q["pairs"]]) for q in Q if len(q["pairs"]) > 1 for z in near[id(q)][:PRIVATE]]
    mids = iter(d.run([j for *_, js in jobs for j in js])); rest = [(q, f, [next(mids) for _ in js]) for q, f, js in jobs]; rest = [(q, f, zs) for q, f, zs in rest if all(z and z != y for z, (_, y) in zip(zs, q["pairs"]))]
    codes = iter(d.read([(z, y) for q, _, zs in rest for z, (_, y) in zip(zs, q["pairs"])])); rest = [(q, f, zs, [next(codes) for _ in zs]) for q, f, zs in rest]; ends = lambda y: (len(y[0]), len(y) - 1)  # noqa: E731
    ask = [(z, y, [c for m, c in enumerate(cs) if m != n], [ends(p[1]) for m, p in enumerate(q["pairs"]) if m != n]) for q, _, zs, cs in rest for n, (z, (_, y)) in enumerate(zip(zs, q["pairs"]))]; d.done["checked"] += len(ask); ok = iter(d.e.check(ask)[0] if ask else [])
    for q, f, zs, _ in rest: row = [bool(next(ok)) for _ in zs]; q["private"].append([f, sum(row), len(row)])
    then("private rests")
    if DEPTH < 3: return
    # 3. lists of three
    Q = [q for q in Q if not q["lists"]]; jobs = [(q, z, a) for q in Q for z in near[id(q)][:FIRST] for a in q["acts"] if goes(a, colours(z))]; w3 = {id(q): {} for q in Q}
    for (q, z, a), w in zip(jobs, d.write([(z, q["way"](a)[0]) for q, z, a in jobs])):
        if w and w not in (z, q["pairs"][0][0]) and w not in q["z"] and colours(w) <= q["may"][0]: w3[id(q)].setdefault(w, (q["z"][z][0], a))
    last = d.most([(q, w, a) for q in Q for w in sorted(w3[id(q)], key=lambda w: far(w, q["pairs"][0][1]))[:SECOND] for c in (Change(w, q["pairs"][0][1]),) for a in q["acts"] if c.by(a)], lambda t: (t[1], t[0]["pairs"][0][1])); ok = d.check([(w, q["pairs"][0][1], q["way"](a)[0]) for q, w, a in last])
    give(d, [(q, (*w3[id(q)][w], a), tuple(q["way"](j)[0] for j in (*w3[id(q)][w], a))) for (q, w, a), k in zip(last, ok) if k]); then("lists of three")


def answers(d, Q):
    """The asked grids and the demonstrations, in all ways"""
    jobs, r = [], random.Random(0)
    for q in Q:
        q["lists"].sort(key=lambda l: (len(l[0]), sum(a[0] == "alone" for a in l[0]), -min(len(q["way"](a)) for a in l[0]), str(l))); one = {}
        for fs, ws in q["lists"]: one.setdefault(fs, ws)
        q["out"] = [{"acts": fs, "ways": list(zip(*[more_ways(a, q["barred"], w, r) for a, w in zip(fs, ws)]))} for fs, ws in list(one.items())[:KEEP]]; q["fit"] = len(one); jobs += [(q, l, n) for l in q["out"] for n in range(WAYS)]
    zs = iter(d.run([(x, l["ways"][n]) for q, l, n in jobs for x in (*q["asked"], *(x for x, _ in q["pairs"]))]))
    for q, l, n in jobs: l.setdefault("answers", []).append([next(zs) for _ in q["asked"]]); l.setdefault("shown", []).append([next(zs) == y for _, y in q["pairs"]])


if __name__ == "__main__":
    split, (a, b), times = sys.argv[2], map(int, sys.argv[3:5] if len(sys.argv) > 4 else (0, 400)), collections.Counter(); name = sys.argv[5] if len(sys.argv) > 5 else split; e = Run(sys.argv[1]); d = Desk(e, [tuple(x) for x in library(e.tag, REPORTS, "library_bank")])
    tasks = {f.stem: {k: [{"input": p["input"]} | ({"output": p["output"]} if k == "train" else {}) for p in v] for k, v in json.loads(f.read_text()).items() if k in ("train", "test")} for f in sorted((ARC / split).glob("*.json"))}; Q = []          # test answers are dropped at the door
    only = OUT / f"only-{name}.json"                                                                           # a file with the wanted tasks, if there is one
    for t in json.loads(only.read_text()) if only.exists() else sorted(tasks)[a:b]:
        ps = sorted(((tup(p["input"]), tup(p["output"])) for p in tasks[t]["train"]), key=lambda p: tokens(p[0]) + tokens(p[1])); asked = e.unseen[t][:8] if split == "training" else tasks[t]["test"]
        Q.append({"task": t, "pairs": ps, "asked": [tup(p["input"]) for p in asked], "may": [colours(x) | colours(y) for x, y in ps], "barred": frozenset(barred(t) if split == "training" else ())})
    random.Random(1).shuffle(Q); t0, res = time.time(), {}; print(len(Q), "tasks;", len(FAM), "families; programs barred, tasks with any:", sum(len(q["barred"]) for q in Q), sum(bool(q["barred"]) for q in Q), flush=True)
    for k in range(0, len(Q), TOGETHER):
        now = Q[k:k + TOGETHER]; e.torch.cuda.empty_cache(); search(d, now); answers(d, now); d.wrote, d.asked = {}, {}
        for q in now: res[q["task"]] = {"demonstrations": len(q["pairs"]), "acts": len(q["acts"]), "first steps": len(q["z"]), "tried": q["tried"], "fit": q["fit"], "lists": q["out"], "private": [p for p in q["private"] if p[1] >= p[2] - 1], "privates tried": len(q["private"])}
        print(k + len(now), dict(d.done), "tasks with a list", sum(v["fit"] > 0 for v in res.values()), "with a private rest", sum(any(p[1] == p[2] for p in v["private"]) for v in res.values()), round(time.time() - t0), "s", dict(times), flush=True)
        (OUT / f"found-{name}.json").write_text(json.dumps(res))
    print("GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
