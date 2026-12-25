"""Does ONE unseen step leave the rest of a task usable? Two steps are shown as one pair: three demonstrations, first and last grid only, none of them trained on, and up to six new grids to answer.
run.sh <run> <GPU> one_new_step.py [questions searched of a sort] [seconds] [--out folder]     beside three trainings 7 minutes and 8 s a question searched with 72 programs, 14 minutes and 31 s a question with 370; some 200 questions are searched; 5.7 GiB. Needs library-<run>.json in that folder (library.py; library_bank-<run>.json for a run that practised the bank)
  rule and operation     a training task's own rule, and behind it (last) or before it (first) a practised operation that neither the task nor a task with the same rule ever met
  operation, then new    a practised operation, then an operation nobody practised ALONE in this run: the 22 kinds of bank_practice.py; after a run with the bank its HELD_OUT kinds and new combinations of practised parts.
                         Most of them are the whole rule of some training task all the same, so the network has met them; the row "its kind is no task's rule" counts the others
  nothing added          the task's rule alone, searched all the same: does the search leave alone what is one program?
The ways to answer, on the same questions:
  straight               the whole pair is read into one program, as today
  library                without names: every library program is run on the shown inputs, or undone on the shown outputs, and what is left is read (`search`). Then the two programs run one after the other, a written grid in between
  library, choice told   the same, but the likeliest list whose library program does the built operation is taken; how much is lost by choosing
  told                   the place, the true middle grids and three pairs that show the operation alone on grids of other tasks
  rest alone             the other step alone, the task's rule or the new operation, read off its own true grids: the ceiling. Everything is also counted only where it is right
All questions are asked straight, told and for the rest alone. Searched are up to so many of a sort with the rest right on one new grid or more, and a quarter as many with none. Names of operations and hand-written rules make the
questions and count the answers; the search sees neither. The last step is the forced check (as written in 99 to 100 of 100, check.py). Writes one_new_step-<run>.json, and every candidate into cache/, which stays out of the repository."""
from trained import *
from split import as_pairs, ends_of, read, tup
import signal

SHOWN, ASKED, CELLS, SORTS = 3, 6, 200, ("rule and operation", "operation, then new", "nothing added")
WAYS, TAKEN = ("straight", "library", "library, choice told", "told", "rest alone"), ("its place", "other place", "another operation", "straight")
same, colours = lambda ps: all(a == b for a, b in ps), functools.lru_cache(None)(lambda g: frozenset(c for r in g for c in r))


# --- the questions ---------------------------------------------------------------------------------------------------------------------------------------

class Questions:
    """An operation is its number in bank.py, a step three grids (x, middle, y). `banked`: did the run practise the bank?"""

    def __init__(self, e, banked):
        import bank, bank_practice as BP, kinds, ops
        p, self.e, self.never = BP.practice(), e, BP.never; b = self.b = p.bank; self.fast = lambda g: np.asarray(g, np.int8)
        self.run = functools.lru_cache(None)(lambda i, g: None if (r := bank.result(ops.View(self.fast(g)), b.ops[i])) is None else tup(r))
        self.rule = functools.lru_cache(None)(self._rule); self.rules = mdl_edit_list.imported("verifiers")[0]; sys.path.remove(str(mdl_edit_list.RE_ARC))
        self.marks = functools.lru_cache(None)(lambda g: bank.row(self.fast(g), [b.ops[i] for i in self.all])); self.mark = lambda g: bank.mark(self.fast(g))
        self.simple = [int(i) for i in p.simple]; self.at = {b.ops[i]: i for i in self.simple}
        self.known = {}; self.practised = np.array(self.simple + [i for k in BP.KINDS for i in p.members[k]] if banked else self.simple)
        if banked: self.known = {k: [i for i in p.members[k] if all(len(self.alone(i, h)) == SHOWN for h in (True, False))] for k in BP.KINDS}                   # those that told can be shown for
        self.new = {**{k: p.members[k] for k in BP.HELD_OUT}, **self.combinations(p, BP, kinds)} if banked else {k: p.members[k] for k in BP.KINDS}
        self.whole = {k for k, v in self.new.items() if any(self._is_rule(i, ps) for ps in map(as_pairs, e.own.values()) for i in v)}
        self.all = [*self.practised, *(i for v in self.new.values() for i in v)]; self.place = {int(i): n for n, i in enumerate(self.all)}

    def combinations(self, p, BP, kinds):
        """New combinations of practised parts, as measure_operations.py has them: act, thing, property, place and colour are each practised, their joining is not and no practised operation does the same."""
        def parts(x):
            thing = {("thing", x[1].split("|")[0]), ("which", x[1].split("|")[2])} if len(x) > 1 and isinstance(x[1], str) and "|" in x[1] else {("how", *x[1:])}
            return {("act", x[0])} | thing | ({("place", x[2]), ("colour", x[4])} if x[0] == "paint" else {("how", *x[2:])} if len(x) > 2 and "|" in str(x[1]) else set())
        b, have, G = p.bank, set().union(*map(parts, BP.KINDS)), collections.defaultdict(list); A = np.array(self.simple + [i for k in BP.KINDS for i in p.members[k]])
        for i, op in enumerate(b.ops):
            if len({b.task[g] for g in b.where[i]}) >= 4: G[kinds.general(op)].append(i)
        overlap = lambda k: np.mean([(b.table[g, A] == b.table[g, i]).any() for i in G[k][:10] for g in b.where[i][:100]])  # noqa: E731
        return {k: v for k, v in G.items() if k not in BP.KINDS + BP.HELD_OUT and k[0] not in ("turn", "exchange") and parts(k) <= have and overlap(k) <= .75}

    def _is_rule(self, i, pairs): return all((z := self.run(i, x)) and z == y for x, y in pairs)

    def kind(self, i): return group(self.b.ops[i]) if i in self.simple else "bank"

    def fits(self, i, g):
        """The bank's own operations are asked where they are practised: small grids with one commonest colour."""
        if i in self.simple: return True
        n = np.bincount(self.fast(g).ravel(), minlength=10); return 4 <= n.sum() <= CELLS and (n == n.max()).sum() == 1

    def do(self, i, g): return self.run(i, g) if g and self.fits(i, g) else None

    def _rule(self, task, g):
        """The hand-written rule of the task on any grid, or None; some never end on a grid that is not the task's."""
        def late(*_): raise TimeoutError
        before = signal.signal(signal.SIGALRM, late); signal.setitimer(signal.ITIMER_REAL, 1)
        try: y = getattr(self.rules, f"verify_{task}")(g)
        except Exception: y = None
        finally: signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, before)
        return y if mdl_edit_list.is_grid(y) else None

    def tells(self, i, shown, g):
        """Does whatever does the same as i on all shown grids do the same on this one, as far as it is defined?"""
        k = self.place[i]; same = np.all([self.marks(s) == self.marks(s)[k] for s in shown], 0); there = self.marks(g); return bool(((there[same] == there[k]) | (there[same] == 0)).all())

    def question(self, triples, told, unmet=lambda q, t: True, **about):
        """The first three triples shown, up to six of the others asked. told: [(operation, which of the three grids it starts from)]"""
        q = dict(about, demos=triples[:SHOWN]); q["asked"] = [t for t in triples[SHOWN:] if all(self.tells(i, [d[s] for d in q["demos"]], t[s]) for i, s in told) and unmet(q, t)][:ASKED]
        return q if len(q["asked"]) >= 3 else None

    def rule_and_operation(self, task):
        e, b, out, rng = self.e, self.b, [], random.Random(f"one new step {task}"); family = [task, *mdl_edit_list.same_rule(task)]; pairs = [p for p in as_pairs(e.unseen[task])]
        kept = lambda among: rng.sample(among, len(among))  # noqa: E731
        among = [kept([i for i in self.simple if b.ops[i][0] == "turn" and all(b.ops[i][1] in e.rules.kept_back(t) for t in family)])]
        if all(e.spliced.without_exchanges(t) for t in family): cs = kept([i for i in self.simple if b.ops[i][0] == "exchange"]); among += [cs[:22], cs[22:]]
        among += [kept(self.known[k])[:12] for k in kept([k for k in self.known if all(self.never(k, t) for t in family)])[:3]]
        def triples(place, i):
            """An operation that changes nothing, and one before the rule that the rule does not care for, is no step."""
            for x, y in pairs:
                if place == "last": z = self.do(i, y); t = (x, y, z) if z and z not in (x, y) else None
                elif i in self.simple: back = self.at[("turn", {1: 3, 3: 1}.get(b.ops[i][1], b.ops[i][1]))] if b.ops[i][0] == "turn" else i; w = self.do(back, x); t = (w, x, y) if w and w not in (x, y) and self.rule(task, w) != y else None
                else: z = self.do(i, x); w = self.rule(task, z) if z and z != x else None; t = (x, z, w) if w and w not in (x, y, z) else None
                if t: yield t
        unmet = lambda q, t: q["place"] == "first" or not P.a_view([d[0] for d in q["demos"]] + [t[0]], t[1], t[2], e.do)  # noqa: E731    training shows every task in all views
        for these, place in itertools.product(among, ("last", "first")):
            for i in these:
                ts = list(itertools.islice(triples(place, i), SHOWN + 2 * ASKED))
                if len(ts) >= SHOWN + 3 and (q := self.question(ts, [(i, 1)] if place == "last" else [(i, 0)], unmet, task=task, sort=SORTS[0], place=place, op=i, kind=self.kind(i), rest="the task's rule")): out.append(q); break
        return out

    def nothing_added(self, task):
        ts = [(x, y, y) for x, y in as_pairs(self.e.unseen[task])][:SHOWN + ASKED]; return [dict(task=task, sort=SORTS[2], kind="nothing", place="last", op=None, rest="the task's rule", demos=ts[:SHOWN], asked=ts[SHOWN:])] if len(ts) >= SHOWN + 3 else []

    def operation_then_new(self, task):
        out, rng = [], random.Random(f"then new {task}"); xs = [g for g in dict.fromkeys(tup(p["input"]) for p in self.e.unseen[task]) if len(g) * len(g[0]) <= CELLS]
        if len(xs) < SHOWN + 3: return out
        def triple(x, i, n):
            z = self.do(i, x); y = self.do(n, z) if z and z != x else None
            if not y or y in (x, z) or self.do(n, x) == y: return None
            return (x, z, y) if self.mark(y) not in {*self.marks(z)[:len(self.practised)], *self.marks(x)[:len(self.practised)]} else None          # no practised operation does the new step, or both at once
        for kind in ("exchange", "turn 2,4,5", *(["bank"] if self.known else [])):
            among = [i for i in self.simple if self.kind(i) == kind]
            for _ in range(60):
                i, k = rng.choice(among or self.known[rng.choice(list(self.known))]), rng.choice(list(self.new)); n = rng.choice(self.new[k])
                if not all(triple(x, i, n) for x in xs[:SHOWN]): continue
                ts = [t for x in xs if (t := triple(x, i, n))]
                if len(ts) >= SHOWN + 3 and (q := self.question(ts, [(i, 0), (n, 1)], task=task, sort=SORTS[1], place="first", op=i, kind=kind, rest=str(k), new=self.b.ops[n], met=k in self.whole)): out.append(q); break
        return out

    def alone(self, i, other_than, many=SHOWN):
        """Pairs that show the operation alone, on grids of tasks of the other half: of 60 grids those that the fewest practised operations explain as well."""
        b, rng = self.b, random.Random(f"alone {i} {other_than}"); at = {}
        for g in rng.sample(list(b.where[i]), min(60, len(b.where[i]))):
            if P.half(b.task[g]) != other_than: at.setdefault(b.task[g], int(g))
        return [tuple(map(tup, b.pair(g, i))) for g in sorted(at.values(), key=lambda g: (b.table[g, self.practised] == b.table[g, i]).sum())[:many]]


def rest_of(q, t): return (t[0], t[1]) if q["place"] == "last" else (t[1], t[2])
def step_of(q, t): return (t[1], t[2]) if q["place"] == "last" else (t[0], t[1])


def without_library(e, made, qs):
    """Straight, told and the rest alone, right or not on every asked grid. told: both steps right on the true grids, which is what the list writes."""
    shows, ways = {k: made.alone(*k) for q in qs for k in [(q["op"], P.half(q["task"]))] if q["op"] is not None}, []
    for q in qs:
        whole, rest, step = (lambda t: (t[0], t[2])), functools.partial(rest_of, q), functools.partial(step_of, q)
        ways += [(q, "straight", [*map(whole, q["demos"])], [*map(whole, q["asked"])]), (q, "rest alone", [*map(rest, q["demos"])], [*map(rest, q["asked"])])]
        if q["op"] is not None: ways.append((q, "step", shows[q["op"], P.half(q["task"])], [*map(step, q["asked"])]))
    codes = iter(read(e, [p for _, _, shown, _ in ways for p in shown])); items = []
    for q, name, shown, asked in ways: c = np.stack([next(codes) for _ in shown]); q["ways"] = q.get("ways", {}); q["ways"][name] = []; items += [(q["ways"][name], (x, y, c, ends_of(shown))) for x, y in asked]
    for (to, _), ok in zip(items, e.check([i for _, i in items])[0]): to.append(bool(ok))
    for q in qs: q["ways"]["told"] = [a and b for a, b in zip(q["ways"]["rest alone"], q["ways"].pop("step", [True] * len(q["asked"])))]


# --- the search, without names ---------------------------------------------------------------------------------------------------------------------------

def undone_by(e, L, many=24, each=6, near=100):
    """{program: the program that undoes it}, found by running: a program writes grids, the reader reads (written, before), and of the `near` library programs that look most like it one gives nearly all the grids back. The first two
    grids sort out most. Few are not enough where the six codes are read at once: of 72 programs 27 were found undone with 20 tried, 70 with all."""
    seen = dict.fromkeys(tup(p[k]) for t in sorted(e.own) if P.half(t) for p in e.own[t] for k in ("input", "output") if len(p[k]) * len(p[k][0]) <= 150); grids = random.Random(3).sample(list(seen), 600)
    grids = sorted(grids, key=lambda g: -len({c for r in g for c in r}))[:many]; ks = [(k, g) for k in range(len(L)) for g in grids]          # many colours: most programs change such a grid
    made, V = collections.defaultdict(list), np.stack([e.look(d) for d in L])
    for (k, g), ok in zip(ks, e.check([(g, g, L[k]) for k, g in ks])[0]): made[k] += [g][:0 if ok else each - len(made[k])]
    left = [(k, g) for k, gs in made.items() for g in gs]; made = collections.defaultdict(list)
    for (k, g), z in zip(left, e.apply([(g, L[k]) for k, g in left])): made[k] += [(tup(z), g)] if z else []
    made = {k: v for k, v in made.items() if len(v) >= 4}; codes, hits, alive = iter(read(e, [p for v in made.values() for p in v])), collections.Counter(), {}
    for k, v in made.items(): alive[k] = set(np.argsort(-np.max([V @ e.look(next(codes)) for _ in v], 0), kind="stable")[:near].tolist())
    for part in (slice(0, 2), slice(2, each)):
        asked = [(k, u, z, g) for k, us in alive.items() for u in sorted(us) for z, g in made[k][part]]; hits.update((k, u) for (k, u, *_), ok in zip(asked, e.check([(z, g, L[u]) for _, u, z, g in asked])[0]) if ok)
        alive = {k: {u for u in us if hits[k, u]} for k, us in alive.items()}
    return {k: max(us, key=lambda u: (hits[k, u], -u)) for k, us in alive.items() if us and max(hits[k, u] for u in us) >= .8 * len(made[k])}


def search(e, part, L, back, after={}):  # noqa: B006    after: what the programs wrote, kept from part to part
    """Adds "rows", the lists that are possible for each question. First: program k runs on the shown inputs, what is left is (written grid, output). Last: the program that undoes k runs on the shown outputs, k has to give every
    output back, what is left is (input, grid before k). What is left is read, and every demonstration is asked with the codes of the other two. total: the log likelihood of all that is written, the middle grids too, minus ln(2 x library)
    for naming a program and its place. Nobody says which program is right. A middle grid with a colour that neither input nor output has is dropped: a quarter of the
    candidates stay, and on 125 questions it cost nothing (the same list in 114; right on 117 and without the rule on 118 of 135 grids where the rest alone is)."""
    price, start = np.log(2 * len(L)), lambda q, place, j: q["demos"][j][0 if place == "first" else 2]  # noqa: E731
    alive = [(q, place, k, u) for q in part for place, ks in (("first", {k: k for k in range(len(L))}), ("last", back)) for k, u in ks.items()]                      # u: the program that is run to get the middle grid
    for j in range(SHOWN):
        todo = [x for x in dict.fromkeys((u, start(q, place, j)) for q, place, _, u in alive) if x not in after]; after |= {x: x[1] if ok else None for x, ok in zip(todo, e.check([(g, g, L[u]) for u, g in todo])[0])}
        late = [x for x in todo if after[x] is None]                                              # many programs leave many grids as they are, and that is quicker to check than to write
        for x, z in zip(late, e.apply([(g, L[u]) for u, g in late])): after[x] = tup(z) if z else None
        alive = [(q, place, k, u) for q, place, k, u in alive if (z := after[u, start(q, place, j)]) and colours(z) <= colours(q["demos"][j][0]) | colours(q["demos"][j][2])]
    for q in part: q["rows"] = [{"place": "none", "left": [(d[0], d[2]) for d in q["demos"]], "step": []}]
    for q, place, k, u in alive:
        G = [start(q, place, j) for j in range(SHOWN)]; Z = [after[u, g] for g in G]; O = [d[2 if place == "first" else 0] for d in q["demos"]]
        if Z != G: q["rows"].append({"place": place, "k": k, "step": list(zip(G, Z)), "left": list(zip(Z, O))} if place == "first" else {"place": place, "k": k, "step": list(zip(Z, G)), "left": list(zip(O, Z))})
    steps = [(r, a, b) for q in part for r in q["rows"][1:] for a, b in r["step"]]
    for (r, *_), ok, lp, _ in zip(steps, *e.check([(a, b, L[r["k"]]) for r, a, b in steps])): r["runs"] = r.get("runs", True) and (bool(ok) or r["place"] == "first"); r["total"] = r.get("total", -price) + lp
    for q in part:                                                                               # programs that write the same grids are one candidate, the surest stands for them
        best = {}
        for r in q["rows"][1:]:
            if r["runs"] and (o := best.setdefault((r["place"], tuple(r["step"])), r))["total"] < r["total"]: best[r["place"], tuple(r["step"])] = r
        q["rows"] = [q["rows"][0], *best.values()]; q["rows"][0]["total"] = 0.0
    rows = [r for q in part for r in q["rows"]]; whole = [r for r in rows if not same(r["left"])]; codes, items = iter(read(e, [p for r in whole for p in r["left"]])), []
    for r in whole:                                                                              # nothing left to do: the library program is the whole list
        r["codes"], ends = np.stack([next(codes) for _ in r["left"]]), ends_of(r["left"])
        for j, (a, b) in enumerate(r["left"]): keep = [i for i in range(len(ends)) if i != j]; items.append((r, (a, b, r["codes"][keep], [ends[i] for i in keep])))
    for (r, _), lp in zip(items, e.check([i for _, i in items])[1]): r["total"] += lp


def answers(e, part, L, picks):
    """picks(q) -> rows: their "new", right or not on every asked grid. The first program really writes its grid, the second is checked on it."""
    todo = [(r, t) for q in part for r in picks(q) if "new" not in r and r.setdefault("new", []) == [] for t in q["asked"]]; rest = lambda r: (r["codes"], ends_of(r["left"]))  # noqa: E731
    runs = [(r, t) for r, t in todo if r["place"] == "first" or r["place"] == "last" and "codes" in r]; wrote = iter(e.apply([(t[0], *((L[r["k"]],) if r["place"] == "first" else rest(r))) for r, t in runs])); items, at = [], []
    for r, t in todo:
        z = next(wrote) if r["place"] == "first" or r["place"] == "last" and "codes" in r else t[0]; r["new"].append(False)
        if z is None: continue
        if r["place"] == "first" and "codes" not in r: r["new"][-1] = tup(z) == t[2]; continue
        items.append((z, t[2], *(rest(r) if r["place"] != "last" else (L[r["k"]],)))); at.append((r, len(r["new"]) - 1))
    for (r, j), ok in zip(at, e.check(items)[0]): r["new"][j] = bool(ok)


# --- counting, with names --------------------------------------------------------------------------------------------------------------------------------

def found(made, q, r):
    """What a candidate is: the built operation in its place, the same operation at the other end (often the same rule told in another way), another operation, or nothing taken off"""
    if r["place"] == "none" or q["op"] is None: return "straight" if r["place"] == "none" else "another operation"
    return ("its place" if r["place"] == q["place"] else "other place") if all(made.run(q["op"], a) == b for a, b in r["step"]) else "another operation"


def owned(e, made, L, ops, near=40):
    """The operations that some library program does on 80% of the grids of both halves that show them alone; tried are the `near` programs that look most like the operation's own readings."""
    shows = {i: made.alone(i, True) + made.alone(i, False) for i in ops}; V, codes = np.stack([e.look(d) for d in L]), iter(read(e, [p for v in shows.values() for p in v])); items = []
    for i, ps in shows.items(): items += [(i, k, x, y) for k in sorted({int(k) for c in [next(codes) for _ in ps] for k in np.argsort(-(V @ e.look(c)), kind="stable")[:near]}) for x, y in ps]
    hits = collections.Counter((i, k) for (i, k, *_), ok in zip(items, e.check([(x, y, L[k]) for _, k, x, y in items])[0]) if ok); return {i for (i, k), h in hits.items() if h >= .8 * len(shows[i])}


def summary(qs):
    brief = lambda d: [(s := share(d))["right"], s["ci"], s["n"], s["tasks"]]; out = {}  # noqa: E731
    sets = {f"{s} | {n}": [q for q in qs if q["sort"] == s and f(q)] for s in SORTS for n, f in (*((k, lambda q, k=k: q["kind"] == k) for k in (*GROUPS, "bank", "nothing")), *((f"all but turn 1,3,6,7{', ' + p if p else ''}", lambda q, p=p: q["op"] is not None and q["kind"] != GROUPS[2] and p in ("", q["place"])) for p in ("", "last", "first")), ("its kind is no task's rule", lambda q: q.get("met") is False and q["kind"] != GROUPS[2]))}
    for name, g in sets.items():
        g = list(enumerate(g)); looked = [(n, q) for n, q in g if "found" in q]; good, none = [[(n, q) for n, q in looked if any(q["ways"]["rest alone"]) == v] for v in (True, False)]
        if not looked: continue
        each = lambda g, way, only=False: brief({(q["task"], n, j): ok for n, q in g for j, ok in enumerate(q["ways"][way]) if not only or q["ways"]["rest alone"][j]})  # noqa: E731
        one = lambda g, f: brief({(q["task"], n): bool(f(q)) for n, q in g})  # noqa: E731
        out[name] = {"all questions": len(g), "all questions, new grids right": {w: each(g, w) for w in ("straight", "told", "rest alone")}, "WHERE THE REST ALONE IS RIGHT": {w: each(good, w, True) for w in WAYS[:-1]},
                     "the same, library, by what it took": {f: each(those, "library", True) for f in TAKEN if (those := [(n, q) for n, q in good if q["found"] == f])},
                     "searched, the rest right somewhere: new grids right": {w: each(good, w) for w in WAYS}, "searched, the rest right nowhere: new grids right": {w: each(none, w) for w in WAYS},
                     **{f"searched, the rest right {word}: questions where": {"the library has the operation": one(s, lambda q: q["owned"]), "it is among the candidates": one(s, lambda q: q["among"]), "taken: the operation in either place": one(s, lambda q: q["found"] in ("its place", "other place")),
                        **{f"taken: {w}": one(s, lambda q, w=w: q["found"] == w)[0] for w in TAKEN}, "candidates": round(float(np.mean([q["candidates"] for _, q in s])), 1)} for word, s in (("somewhere", good), ("nowhere", none)) if s}}
    return out


def report(about, qs, out):
    """Writes the result and prints the lines that answer the question."""
    new = collections.defaultdict(list)
    for q in qs:
        if q["sort"] == SORTS[1]: new[q["rest"]] += q["ways"]["rest alone"]
    table = summary(qs); res = {**about, "each number": "right %, 95% over tasks, questions or grids, tasks", **table, "new kinds, read off three pairs: right %, grids": {k: [round(100 * float(np.mean(v)), 1), len(v)] for k, v in sorted(new.items())}}
    (out / f"one_new_step-{about['run']}.json").write_text(json.dumps(res, indent=1)); print("\nnew grids right where the rest alone is right, %, over tasks | the built operation taken, % of the questions, in its place + at the other end")
    for name, v in table.items():
        w, s = v["WHERE THE REST ALONE IS RIGHT"], v.get("searched, the rest right somewhere: questions where", {}); n, t = w["library"][2:]
        print(f"{name:46} {n:4} grids {t:3} tasks |", " | ".join(f"{k} {x[0]} {x[1]}" for k, x in w.items()), "|", s and f"{s['taken: its place']} + {s['taken: other place']}, straight {s['taken: straight']}")


if __name__ == "__main__":
    a = arguments(__doc__, many=(30, "questions searched of a sort"), seconds=(1e9, "begin no further part of 40 questions after so long a search")); t0 = time.time(); clock = lambda: f"{time.time() - t0:.0f} s"
    e = Run(a.run); banked = bool(e.trained["bank"]); L = library(e.tag, a.out, "library_bank" if banked else "library"); made = Questions(e, banked)
    qs = [q for t in sorted(e.unseen) for f in (made.rule_and_operation, made.operation_then_new, made.nothing_added) for q in f(t)]; print(e.tag, e.trained, f"| library {len(L)} |", len(qs), "questions", clock(), flush=True)
    without_library(e, made, qs); print("straight, told, rest alone", clock(), flush=True); back = undone_by(e, L); print(len(back), "library programs are undone by one", clock(), flush=True); sorts = collections.defaultdict(list)
    for q in random.Random(0).sample(qs, len(qs)): sorts[q["sort"], q["kind"], any(q["ways"]["rest alone"])].append(q)
    todo = [q for (_, _, good), v in sorts.items() for q in v[:a.many if good else a.many // 4]]; todo = random.Random(1).sample(todo, len(todo)); todo = [q for q in todo if not os.environ.get("ONLY") or q["sort"] == SORTS[0] and q["kind"] != GROUPS[2] and any(q["ways"]["rest alone"])]; has = owned(e, made, L, sorted({q["op"] for q in todo if q["op"] is not None})); print(len(todo), "to search", clock(), flush=True)
    t1 = time.time()
    for n in range(0, len(todo), 40):
        if time.time() - t1 > a.seconds: break
        part = todo[n:n + 40]; search(e, part, L, back)
        for q in part:
            q["taken"] = max(q["rows"], key=lambda r: r["total"]); does = [r for r in q["rows"] if found(made, q, r) in ("its place", "other place")]; q["best"] = max(does, key=lambda r: r["total"], default=q["rows"][0])
            q |= {"found": found(made, q, q["taken"]), "among": bool(does), "owned": q["op"] in has, "candidates": len(q["rows"]) - 1}
        answers(e, part, L, lambda q: [q["taken"], q["best"]])
        for q in part: q["ways"] |= {"library": q["taken"]["new"], "library, choice told": q["best"]["new"]}
        print(n + len(part), clock(), flush=True); (HERE / f"cache/one_new_step-{e.tag}.pkl").write_bytes(pickle.dumps(qs))
    (a.out / f"one_new_step-{e.tag}-questions.json").write_text(json.dumps([{k: q.get(k) for k in ("task", "sort", "place", "op", "kind", "rest", "met", "ways", "found", "among", "owned", "candidates")} | {"asked": len(q["asked"])} for q in qs]))
    report({"run": e.tag, "epoch": e.trained["epoch"], "bank": e.trained["bank"], "library": len(L), "of it undone by a program of it": len(back)}, qs, a.out); print(clock(), "GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
