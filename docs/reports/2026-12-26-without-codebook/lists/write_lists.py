"""Can a task be written as a list of the library's unnamed programs, with at most one step of its own? Every list is found by running programs, never by the name of an operation.
run.sh <run> <GPU> write_lists.py [what] [many] [library] [floor] [--out folder]          needs <library>-<run>.json in that folder. Writes lists-<run>-<what>.json. Beside three or four trainings 10 s a question with 50 programs, 20 to 30 s with 370
  what     hand     the 27 tasks of the hand count and `many` random others            all      `many` training tasks, all 400 if it is 400 or more
           built    `many` questions "one practised operation, then another" on new grids, three first and last grids shown; built3 the same with three operations;
           builtbank for a run that practised the bank: one of the 22 kinds, and before or behind it a turn, an exchange or another kind. Names make the questions, they do not help the search
           ceiling  the lists found by hand (hand_lists.json), every step done by the program that does it best on the TRUE grids in between: what a perfect programmer could reach. Measuring only
  library  library_bank after a run that practised the bank, else library, if it is not said
  floor    real; or a library as large that nobody found by running: shuffled (the code at every place from another program), random (codes drawn at random), foreign (programs that other training tasks write for themselves; some of
           them are real operations, so not all that it writes is accident)

The search, on the three smallest of the task's own pairs. A program is run on every input; what is left, (written grid, output), is read by the ordinary reader. The same from the end, where a program of the library is
undone by another one (`undoers`, found by running). What is left is closed by the library programs whose codes look most like what was read, if they give it when they are run; or it stays as the private step. Up to three
operations: beside every pair (one from the front, one from the end), BEAM first steps go on to a second. A first step that brings a colour which neither the input nor the output has is dropped, and a
program that always writes such a colour (`brings`) is not run at all. Private steps are ranked by how likely every shown pair is with the programs of the others.
What is believed (PLAN.md, section 3): 16 unseen RE-ARC grids a task, 8 judge, 8 measure. Accepted: 4 of the 8 judging grids exactly right, really written step by step; leaving any operation out loses 2 of the 8; with a private step it
beats the task's one-piece program by 2 of 8. Then fewer private steps, shorter, likelier. The measuring grids are looked at only after that.
The rows of the result count accepted lists as the plan does. The row "strict" leaves out those that show no parts (`doubts`), takes two programs that do the same for one program, and two tasks for one rule also when only a third
task joins them. "work" says what the limits below cut off: lists not tried (over TRIED a question) and lists that fit the shown pairs but were not judged (over JUDGED)."""
from trained import *
from split import as_pairs, ends_of, tup

SHOWN, NEAR, BEAM, WIDE, COMBOS, LATER, PRIVATE, READ_FROM, TOGETHER, TRIED, JUDGED = 3, int(os.environ.get("NEAR", 4)), 3, 60, 100, 4, 8, 6, 130, 300, 40
colours = functools.lru_cache(None)(lambda g: frozenset(c for r in g for c in r))
size = lambda p: tokens(p[0]) + tokens(p[1])  # noqa: E731
private = lambda steps: sum(ends is not None for _, ends in steps)  # noqa: E731


class Desk:
    """The run and one library. What was written, asked or read once is remembered. A program is (its codes, a row for each pair; where those pairs end, None for one of the library, which stands on a cell). Library programs go by number."""

    def __init__(d, e, lib):
        d.e, d.L, d.wrote, d.asked, d.codes, d.done = e, [((tuple(map(int, p)),), None) for p in lib], {}, {}, {}, collections.Counter(); d.V = np.stack([d.vector(p[0][0]) for p in d.L]); d.undo, d.brings = {}, {}

    def vector(d, codes): return d.e.look(codes)

    def once(d, kept, items, what, ask):
        todo = [i for i in dict.fromkeys(items) if i not in kept]; d.done[what] += len(todo)
        if todo: d.e.torch.cuda.empty_cache(); kept.update(zip(todo, ask(todo)))
        return [kept[i] for i in items]

    def write(d, items):
        """[(grid, program)] -> the grids, really written; None where no grid came out or None went in"""
        d.wrote.update({i: None for i in items if i[0] is None})
        return d.once(d.wrote, items, "written", lambda todo: [g and tup(g) for g in d.e.apply([(g, p[0], *([p[1]] if p[1] else [])) for g, p in todo], slots=60000, rows=512)])

    def check(d, items):
        """[(grid, answer, program)] -> [(right, log likelihood of the answer)] by the forced check"""
        d.asked.update({i: (False, -1e3) for i in items if i[0] is None})
        return d.once(d.asked, items, "checked", lambda todo: [(bool(ok), float(lp)) for ok, lp, _ in zip(*d.e.check([(x, y, p[0], *([p[1]] if p[1] else [])) for x, y, p in todo]))])

    def read(d, pairs): return d.once(d.codes, pairs, "read", lambda todo: [tuple(map(int, c)) for c in d.e.programs_of([{"input": x, "output": y} for x, y in todo])])

    def near(d, codes, many): return np.argsort(-(d.V @ np.mean([d.vector(c) for c in codes], 0)), kind="stable")[:many].tolist()

    def idle(d, items):
        """[(grid, numbers)]: which of these programs leave the grid as it is? The check is four times as fast as writing it."""
        ask = [(g, g, d.L[k]) for g, ks in items for k in ks]; d.wrote.update({(g, p): g for (g, _, p), (ok, _) in zip(ask, d.check(ask)) if ok})

    def carry(d, jobs):
        """[(grids, number, the colours each result may have)] -> what the program makes of the grids; None if one is no grid or has another colour. The first grid decides whether the others are written."""
        out = [[] for _ in jobs]
        for part in (slice(0, 1), slice(1, None)):
            if part.start: d.idle([(g, [k]) for o, (gs, k, _) in zip(out, jobs) if o and o[0] == gs[0] for g in gs[1:]])          # idle on the first grid, so most likely on the others
            todo = [(i, g, c) for i, (gs, _, may) in enumerate(jobs) if out[i] is not None for g, c in zip(gs[part], may[part])]
            for (i, _, c), z in zip(todo, d.write([(g, d.L[jobs[i][1]]) for i, g, _ in todo])):
                if out[i] is not None: out[i] = None if z is None or not colours(z) <= c else [*out[i], z]
        return out

    # a list of programs, every grid in between really written: jobs (grid, steps)
    def run(d, jobs):
        at = [x for x, _ in jobs]
        for s in range(max((len(p) for _, p in jobs), default=0)):
            todo = [i for i, (_, p) in enumerate(jobs) if len(p) > s]
            for i, g in zip(todo, d.write([(at[i], jobs[i][1][s]) for i in todo])): at[i] = g
        return at

    def ask(d, jobs):
        """[(grid, answer, steps)] -> [(right, log likelihood)]: written up to the last step, and that one checked"""
        return d.check([(g, y, p[-1]) for g, (_, y, p) in zip(d.run([(x, p[:-1]) for x, _, p in jobs]), jobs)])


def undoers(d, grids, many=6):
    """d.undo, {program: the library program that undoes it}: both are run on small grids the first one changes, and at least four fifths of three or more grids have to come back.
    d.brings: the colours that a program has always written when it changed something, though some of the grids did not have them"""
    n = range(len(d.L)); d.idle([(g, n) for g in grids]); jobs = [(k, g) for k in n for g in [g for g in grids if d.wrote.get((g, d.L[k])) != g][:many]]; after = collections.defaultdict(list)
    for (k, g), z in zip(jobs, d.write([(g, d.L[k]) for k, g in jobs])): after[k].append((z, g))
    after = {k: [(z, g) for z, g in v if z and z != g] for k, v in after.items() if sum(bool(z and z != g) for z, g in v) >= 3}; both = lambda gs: frozenset.intersection(*map(colours, gs)); d.brings = {k: both([z for z, _ in v]) - both([g for _, g in v]) for k, v in after.items()}  # noqa: E731
    d.read([p for v in after.values() for p in v])
    ask = [(k, u, z, g) for k, v in after.items() for u in dict.fromkeys([*d.near([d.codes[p] for p in v], NEAR), k]) for z, g in v]; back = collections.defaultdict(list)
    for (k, u, _, _), (ok, _) in zip(ask, d.check([(z, g, d.L[u]) for _, u, z, g in ask])): back[k, u].append(ok)
    for (k, u), v in sorted(back.items(), key=lambda x: np.mean(x[1])):
        if np.mean(v) >= .8: d.undo[k] = u


# --- the search ---------------------------------------------------------------------------------------------------------------------------------------------
# A node is (steps found from the front, steps found from the end), numbers in the order of the list; q["nodes"][node] = (the grids after the front, the grids before the end) on the shown pairs, what is left lies between.

def close(d, todo, many):
    """todo: (question, node, one grid on each side). The library programs that look most like what is read there, if they give it when they are run"""
    todo = [t for t in todo if t[2] != t[3]]; read = d.read([(a, b) for *_, a, b in todo]); ask = [(q, n, a, b, m) for (q, n, a, b), c in zip(todo, read) for m in d.near([c], many)]
    for (q, (pre, post), *_, m), (ok, _) in zip(ask, d.check([(a, b, d.L[m]) for *_, a, b, m in ask])):
        if ok: q["lists"].add((*pre, m, *post))


def likely(d, todo):
    """todo: (question, node). q["lp"][node]: how likely the far grids are when every pair is asked with the programs of the others"""
    ask = []
    for q, n in todo:
        q["lp"][n] = 0; left = list(zip(*q["nodes"][n]))
        for i, (a, b) in enumerate(left): ask.append((q, n, a, b, [p for j, p in enumerate(left) if j != i or len(left) == 1]))
    d.read([p for *_, others in ask for p in others])
    for (q, n, *_), (_, lp) in zip(ask, d.check([(a, b, (tuple(d.codes[p] for p in others), tuple(ends_of(others)))) for *_, a, b, others in ask])): q["lp"][n] += lp


def search(d, Q):
    """Adds q["cands"]: lists of library programs alone that give the shown pairs"""
    start = time.time(); say = lambda what: print("   ", what, dict(d.done), round(time.time() - start), "s", flush=True)  # noqa: E731
    for q in Q:
        q["pairs"] = sorted(q["pairs"], key=size); q["x"], q["y"] = zip(*q["pairs"][:SHOWN]); q["may"] = [colours(x) | colours(y) for x, y in zip(q["x"], q["y"])]
        q |= {"lists": set(), "nodes": {((), ()): (q["x"], q["y"])}, "lp": {}, "twins": collections.defaultdict(list)}
    fit = lambda q, k: d.brings.get(k, frozenset()) <= q["may"][0]                              # a program that always writes blue is not tried where nothing is blue  # noqa: E731
    d.idle([(q["x"][0], [k for k in range(len(d.L)) if fit(q, k)]) for q in Q] + [(q["y"][0], sorted({u for u in d.undo.values() if fit(q, u)})) for q in Q]); say("idle")
    # one step from either end
    jobs = [(q, ((k,), ()), q["x"], k) for q in Q for k in range(len(d.L)) if fit(q, k)] + [(q, ((), (k,)), q["y"], u) for q in Q for k, u in sorted(d.undo.items()) if fit(q, u)]; seen, ends = {}, []
    for (q, n, was, _), z in zip(jobs, d.carry([(was, k, q["may"]) for q, _, was, k in jobs])):
        if z is None or tuple(z) == was: continue
        q["twins"][first := seen.setdefault((id(q), bool(n[0]), tuple(z)), n)].append(sum(n, ())[0])                              # programs that write the same grids here: one of them is searched with, all are judged
        if first != n: continue
        q["nodes"][n] = (tuple(z), q["y"]) if n[0] else (q["x"], tuple(z))
        if n[1]: ends.append((q, n))
    ok = iter(d.check([(h, y, d.L[n[1][0]]) for q, n in ends for h, y in zip(q["nodes"][n][1], q["y"])]))                # undone and done again has to be the output
    for q, n in ends:
        if sum([next(ok)[0] for _ in q["y"]]) < max(1, len(q["y"]) - 1): del q["nodes"][n]
    say("one step"); likely(d, [(q, n) for q in Q for n in q["nodes"]]); say("likely")
    for q in Q:
        best = lambda side: sorted((n for n in q["nodes"] if n[side] and not n[1 - side]), key=lambda n: -q["lp"][n]); q["F"], q["B"] = best(0), best(1); a, b = ({n: q["nodes"][n][s][0] for n in q[f]} for s, f in enumerate("FB"))  # noqa: B023
        q["lists"] |= {n[0] for n in q["F"] if a[n] == q["y"][0]} | {n[1] for n in q["B"] if b[n] == q["x"][0]} | {n[0] + m[1] for n in a for m in b if a[n] == b[m]}
        q["sum"] = lambda n, m, q=q: q["lp"][n] + q["lp"][m] - q["lp"][(), ()]                                             # a guess for two steps before their grids are written
        q["both"] = sorted(((n[0], m[1]) for n in a for m in b), key=lambda c: -q["sum"]((c[0], ()), ((), c[1])))[:COMBOS]
    close(d, [(q, n, q["nodes"][n][0][0], q["nodes"][n][1][0]) for q in Q for n in q["F"] + q["B"]], NEAR)
    close(d, [(q, (f, b), q["nodes"][f, ()][0][0], q["nodes"][(), b][1][0]) for q in Q for f, b in q["both"]], NEAR // 2); say("one from either end")
    jobs = [(q, (n[0] + m[0], ()), q["nodes"][n][0][:1], m[0][0]) for q in Q for n in q["F"][:BEAM] for m in q["F"][:WIDE // BEAM]]; todo = []
    for (q, n, was, _), z in zip(jobs, d.carry([(was, k, q["may"][:1]) for q, _, was, k in jobs])):
        if z is None or z[0] in (q["x"][0], was[0]): continue
        q["lists"] |= {n[0] for _ in (1,) if z[0] == q["y"][0]} | {n[0] + m[1] for m in q["B"] if z[0] == q["nodes"][m][1][0]}; todo.append((q, n, z[0], q["y"][0]))
    close(d, todo, NEAR // 2); say("two from the front")
    # lists of the library alone: do they give the other shown pairs too?
    def twins(q, l): a, b = (q["twins"].get(n, [k]) for n, k in ((((l[0],), ()), l[0]), (((), (l[-1],)), l[-1]))); return {(k,) for k in a + b} if len(l) == 1 else {(i, *l[1:-1], j) for i in a for j in b}
    good = {}
    for wide in (False, True):                                                                 # first one list for all that write the same, then with every program that could stand at its ends
        jobs = [(q, l) for q in Q for l in (sorted({v for *_, l in good[id(q)] for v in twins(q, l)}) if wide else sorted(q["lists"], key=lambda l: (len(l), l))[:TRIED])]; ok = iter(d.ask([(x, y, tuple(d.L[k] for k in l)) for q, l in jobs for x, y in zip(q["x"], q["y"])])); good = {id(q): [] for q in Q}
        for q, l in jobs:
            got = [next(ok) for _ in q["x"]]; r = sum(o for o, _ in got)
            if r >= max(1, len(got) - 1): good[id(q)].append((-r, len(l), -sum(lp for _, lp in got), l))
    for q in Q: q["cands"] = [{"steps": tuple(d.L[k] for k in l), "numbers": l} for *_, l in sorted(good[id(q)])[:JUDGED]]
    d.done["lists not tried"] += sum(max(0, len(q["lists"]) - TRIED) for q in Q); d.done["lists that fit, not judged"] += sum(max(0, len(good[id(q)]) - JUDGED) for q in Q); say("given")


def with_private(d, Q):
    """After search, for questions that no list of the library alone writes: q["cands"] becomes the likeliest lists with one private step"""
    price, jobs = np.log(len(d.L)), []                                                          # two library steps beside the private one: the pairs of steps that look best one by one
    for q in Q:
        ways = [(q["sum"]((f, ()), ((), b)), (f, b), None, None) for f, b in q["both"]] + [(q["sum"](n, m), (n[0] + m[0], ()), n, m[0][0]) for n in q["F"][:12] for m in q["F"][:12] if n != m] + [(q["sum"](n, m), ((), m[1] + n[1]), n, d.undo[m[1][0]]) for n in q["B"][:12] for m in q["B"][:12] if n != m]
        jobs += [(q, *w[1:]) for w in sorted(ways, key=lambda w: -w[0])[:LATER]]
    for q, n, *_ in (j for j in jobs if j[2] is None): q["nodes"][n] = (q["nodes"][n[0], ()][0], q["nodes"][(), n[1]][1])
    more = [j for j in jobs if j[2] is not None]
    for (q, n, was, _), z in zip(more, d.carry([(q["nodes"][w][0 if n[0] else 1], k, q["may"]) for q, n, w, k in more])):
        if z is not None and tuple(z) != (q["x"] if n[0] else q["y"]): q["nodes"][n] = (tuple(z), q["y"]) if n[0] else (q["x"], tuple(z))
    likely(d, [(q, n) for q, n, *_ in jobs if n in q["nodes"] and n not in q["lp"]])
    # the likeliest nodes get their private step from all pairs of the task, up to READ_FROM
    front, back = [], []
    for q in Q:
        q["cands"] = []
        for n in sorted((n for n in q["lp"] if n != ((), ()) and any(a != b for a, b in zip(*q["nodes"][n]))), key=lambda n: price * len(n[0] + n[1]) - q["lp"][n])[:PRIVATE]:
            for x, y in q["pairs"][:READ_FROM]: front.append((q, n, x)); back.append(y)
    got = collections.defaultdict(list)
    for (q, n, _), a, b in zip(front, d.run([(x, tuple(d.L[k] for k in n[0])) for _, n, x in front]), d.run([(y, tuple(d.L[d.undo[k]] for k in reversed(n[1]))) for (_, n, _), y in zip(front, back)])):
        if a and b and a != b: got[id(q), n].append((a, b))
    d.read([p for v in got.values() for p in v]); by = {id(q): q for q in Q}
    for (i, (pre, post)), left in got.items(): by[i]["cands"].append({"steps": (*(d.L[k] for k in pre), own(d, left), *(d.L[k] for k in post)), "numbers": (*pre, "private", *post)})


def own(d, pairs): return tuple(d.read(pairs)), tuple(ends_of(pairs))                 # the program of a task or of what is left of it: one row a pair, as the run itself reads demonstrations


# --- which list is believed ---------------------------------------------------------------------------------------------------------------------------------

def right(d, jobs):
    """[(pairs, steps)] -> how many of the pairs the list writes, every step really decoded"""
    got = iter(d.run([(x, steps) for ps, steps in jobs for x, _ in ps])); return [sum([next(got) == y for _, y in ps]) for ps, _ in jobs]


def one_piece(d, Q):
    """Adds q["plain"], the program read off the whole task, as the run itself does it"""
    for q in Q: q["plain"] = {"steps": (own(d, q["pairs"]),)}; q["accepted"] = []
    for k in ("judge", "measure"):
        for q, n in zip(Q, right(d, [(q[k], q["plain"]["steps"]) for q in Q])): q["plain"][k] = n


def judge(d, C):
    """C: (question, list). Adds the accepted lists to q["accepted"], best first. "judge", "without" (each step in turn) and "measure" are grids right of 8"""
    asked = {id(q): q for q, _ in C}
    for part, least in ((slice(0, 5), 1), (slice(5, 8), 3)):                          # not worth writing out: nothing right in the five smallest grids, or under 3 of 8 by the check of the last step
        todo = [(c, x, y) for q, c in C for x, y in sorted(q["judge"], key=size)[part]]
        for (c, *_), (ok, lp) in zip(todo, d.ask([(x, y, c["steps"]) for c, x, y in todo])): c["checked"] = c.get("checked", 0) + ok; c["lp"] = c.get("lp", 0) + lp
        C = [(q, c) for q, c in C if c.get("checked", 0) >= least]
    for (_, c), n in zip(C, right(d, [(q["judge"], c["steps"]) for q, c in C])): c["judge"] = n
    C = [(q, c) for q, c in C if c["judge"] >= 4 and (not private(c["steps"]) or c["judge"] >= q["plain"]["judge"] + 2)]; less = [(c, q["judge"], c["steps"][:k] + c["steps"][k + 1:]) for q, c in C for k in range(len(c["steps"]))]
    for (c, *_), n in zip(less, right(d, [(ps, s) for _, ps, s in less])): c.setdefault("without", []).append(n)
    C = [(q, c) for q, c in C if max(c["without"]) <= c["judge"] - 2]
    for (q, c), n in zip(C, right(d, [(q["measure"], c["steps"]) for q, c in C])): c["measure"] = n; q["accepted"].append(c)
    for q in asked.values(): q["accepted"].sort(key=lambda c: (private(c["steps"]), len(c["steps"]), -c["lp"]))


def doubts(d, Q):
    """q["doubt"]: why the accepted list shows no parts though it is right. guessed: half of the task's new answers are one cell, or one answer comes on 4 of the 16. hidden: every rule is "a step that can be undone, then the rest", so a private
    step beside nothing but such steps may hold the whole rule. turned: the last step undoes the first, which is one operation in another orientation or in other colours"""
    for q in (q for q in Q if q["accepted"]):
        c = q["accepted"][0]; own_step, lib = private(c["steps"]), [k for k in c["numbers"] if k != "private"]; ys = [y for _, y in q["judge"] + q["measure"]]; q["doubt"] = ""
        if sum(len(y) * len(y[0]) == 1 for y in ys) >= len(ys) / 2 or max(collections.Counter(ys).values()) >= len(ys) / 4: q["doubt"] = "guessed"
        elif own_step and all(k in d.undo for k in lib): q["doubt"] = "hidden"
        elif len(c["steps"]) > 2 and "private" not in (c["numbers"][0], c["numbers"][-1]):
            xs = [x for x, _ in q["judge"]]
            if sum(z == x for z, x in zip(d.run([(x, (c["steps"][0], c["steps"][-1])) for x in xs]), xs)) >= .75 * len(xs): q["doubt"] = "turned"


def one_program(d, Q):
    """{library program of an accepted list: the program it counts as}. A library may hold one operation in several spellings: two are one if each does what the other does on three quarters of the judging grids that the other's list hands it"""
    uses, name = collections.defaultdict(set), {}
    for q in (q for q in Q if q["accepted"]):
        at = [x for x, _ in q["judge"]]
        for s in q["accepted"][0]["steps"]:
            z = d.write([(g, s) for g in at])
            if s[1] is None: uses[s[0][0]] |= {(a, b) for a, b in zip(at, z) if b and a != b}
            at = z
    ask = [(p, r, a, b) for p in uses for r in uses if p != r for a, b in sorted(uses[p])]; hit = collections.Counter()
    for (p, r, *_), (ok, _) in zip(ask, d.check([(a, b, ((r,), None)) for _, r, a, b in ask])): hit[p, r] += ok
    for p in sorted(uses): name[p] = next((name[r] for r in sorted(name) if all(hit[a, b] >= .75 * len(uses[a]) > 0 for a, b in ((p, r), (r, p)))), p)
    return name


@functools.lru_cache(None)
def family(task):
    """The tasks with the same rule, also those that only a third task joins to this one"""
    got = new = {task}
    while new: new = {s for t in new for s in mdl_edit_list.same_rule(t)} - got; got = got | new
    return got


def summary(Q, name, same_rule=mdl_edit_list.same_rule, family=family, kind=None):
    """Counts of tasks, of one kind or of all; what is shared is asked over all. Shared: a program of the list stands in the accepted list of another task with a different rule; for the one-piece programs, a pair's program that also a pair of such a task writes"""
    share_a_line = lambda has, same_rule=same_rule: {t for t, v in has.items() if any(v & w for s, w in has.items() if s != t and s not in same_rule(t))}  # noqa: E731
    best = {q["task"]: q["accepted"][0] for q in Q if q["accepted"]}; plain = {q["task"]: q["plain"] for q in Q if q["plain"]["judge"] >= 4}
    shared = share_a_line({t: {s[0][0] for s in c["steps"] if s[1] is None} for t, c in best.items()}); alike = share_a_line({t: set(c["steps"][0][0]) for t, c in plain.items()})
    these = {q["task"] for q in Q if kind in (None, q["kind"])}; count = lambda ts, src, sh: {"accepted": len(ts := [t for t in ts if t in these]), "right on 4 of 8 measuring grids": sum(src[t]["measure"] >= 4 for t in ts), "with a shared program": len(sh & set(ts)), "both": sum(src[t]["measure"] >= 4 for t in sh & set(ts))}  # noqa: E731
    row = lambda f: count([t for t, c in best.items() if f(len(c["steps"]), private(c["steps"]))], best, shared)  # noqa: E731
    out = {"tasks": len(these), "one-piece program": count(list(plain), plain, alike), "lists": row(lambda n, p: True), "lists of two or more": row(lambda n, p: n > 1)}
    for n in (1, 2, 3): out[f"length {n}, library only"] = row(lambda m, p, n=n: m == n and not p)
    for n in (2, 3): out[f"length {n}, one private"] = row(lambda m, p, n=n: m == n and p == 1)
    if any(private(c["steps"]) > 1 for c in best.values()): out["two private or more"] = row(lambda n, p: p > 1)
    doubt = {q["task"]: q["doubt"] for q in Q if q["accepted"]}; long = [t for t, c in best.items() if len(c["steps"]) > 1]
    out["lists of two or more, strict"] = count([t for t in long if not doubt[t]], best, share_a_line({t: {name[s[0][0]] for s in c["steps"] if s[1] is None} for t, c in best.items() if not doubt[t]}, family)) | {"left out": dict(collections.Counter(doubt[t] for t in long if doubt[t] and t in these))}
    return out


# --- the questions ------------------------------------------------------------------------------------------------------------------------------------------

def tasks_asked(e, what, many):
    held = {t: h for t, h in json.loads((HERE / "hand_lists.json").read_text()).items() if h["held"]}; hand = [t for t, h in held.items() if h["kind"] != "other"]; rest = [t for t in sorted(e.own) if t not in hand]
    ts = {"hand": hand + random.Random(7).sample(rest, min(many, len(rest))), "all": random.Random(7).sample(sorted(e.own), min(many, len(e.own))), "ceiling": sorted(held)}[what]
    return [{"task": t, "kind": held[t]["kind"] if t in held else "drawn at random", "pairs": as_pairs(e.own[t]), "judge": as_pairs(e.unseen[t][JUDGE]), "measure": as_pairs(e.unseen[t][MEASURE])} for t in ts]


def built(e, many, steps):
    """`steps` operations drawn from the exchanges and turns 2, 4, 5, on unseen grids of 19 different tasks; every one of them changes its grid, and no single turn or exchange explains the three shown pairs"""
    pool = [(t, tup(q[k])) for t in sorted(e.unseen) for q in e.unseen[t] for k in ("input", "output") if 4 <= len(q[k]) * len(q[k][0]) <= 200]; rng, out = random.Random(11), []; do = lambda o, g: tup(e.do(o, g))  # noqa: E731
    EX, TU = [o for o in OPERATIONS if o[0] == "exchange"], [("turn", t) for t in (2, 4, 5)]
    while len(out) < many:
        where = len(out) % (steps + 1); ops = [rng.choice(TU if i == where else EX) for i in range(steps)]; ps, used = [], set()                      # a turn at each place in turn, and none in one of steps + 1
        for t, g in rng.sample(pool, len(pool)):
            if t in used: continue
            line = [g]
            for o in ops: line.append(do(o, line[-1]))
            if any(a == b for a, b in zip(line, line[1:])) or line[-1] == g: continue
            used.add(t); ps.append((g, line[-1]))
            if len(ps) == 19: break
        if len(ps) < 19 or any(all(do(o, x) == y for x, y in ps[:3]) for o in OPERATIONS): continue
        out.append({"task": f"built {len(out)}", "kind": " then ".join(o[0] for o in ops), "ops": ops, "pairs": ps[:3], "judge": ps[3:11], "measure": ps[11:]})
    return out


def built_bank(e, many):
    """Two operations, one of the 22 kinds of bank_practice.py and a turn 2, 4, 5, an exchange or another kind, in either order, on unseen grids of 19 different tasks; both change the grid, and nothing practised alone explains the three shown pairs"""
    import bank, bank_practice as BP, ops
    p = BP.practice(); O = p.bank.ops; simple = [int(i) for i in p.simple]; easy = [i for i in simple if O[i][0] == "exchange"], [i for i in simple if O[i][0] == "turn" and O[i][1] in (2, 4, 5)]; all_ = simple + [i for k in BP.KINDS for i in p.members[k]]; rng, out = random.Random(12), []
    @functools.lru_cache(200000)
    def do(i, g):
        a = np.asarray(g, np.int8); n = np.bincount(a.ravel(), minlength=10); z = bank.result(ops.View(a), O[i]) if 4 <= a.size <= 200 and (n == n.max()).sum() == 1 else None; return None if z is None or z.size > 200 else tup(z)
    pool = [(t, tup(q[k])) for t in sorted(e.unseen) for q in e.unseen[t] for k in ("input", "output") if 4 <= len(q[k]) * len(q[k][0]) <= 200]
    while len(out) < many:
        kind = rng.choice(BP.KINDS); two = [rng.choice(p.members[kind]), rng.choice(easy[rng.random() < .5]) if len(out) % 2 else rng.choice(p.members[rng.choice([k for k in BP.KINDS if k != kind])])]; rng.shuffle(two); ps, used = [], set()
        for n, (t, g) in enumerate(rng.sample(pool, 3000)):
            if n == 600 and len(ps) < 4: break                                                                # too few grids for it, so another draw
            if t in used or not (z := do(two[0], g)) or z == g or not (y := do(two[1], z)) or y in (z, g): continue
            used.add(t); ps.append((g, y))
            if len(ps) == 19: break
        if len(ps) < 19 or any(all(do(i, x) == y for x, y in ps[:3]) for i in all_): continue
        out.append({"task": f"built {len(out)}", "kind": " then ".join("simple" if i in simple else "bank" for i in two), "ops": [O[i] for i in two], "pairs": ps[:3], "judge": ps[3:11], "measure": ps[11:]})
    return out


def ceiling(d, Q):
    """q["cands"] from the lists found by hand: at every step the library program that is right on most of the 8 judging grids when it gets the true grid; and the same with a program read from the task's own true grids where that one is better.
    q["reach"]: for every step of every list, how many of the true judging grids the best library program and that private program get right, and of how many; q["best"] is the list whose weakest step is best"""
    sys.path.append(str(TREE)); import ops
    def line(x, l):
        try: g = ops.run(np.asarray(x, np.int8), [tuple(o) for o in l["ops"]], l["bg"])
        except (IndexError, ValueError, KeyError): g = None
        return g and [tup(x), *map(tup, g)]
    todo, hand = [], json.loads((HERE / "hand_lists.json").read_text())
    for q in Q:
        for l in hand[q["task"]]["lists"]:
            true = {k: [v for x, y in q[k] if (v := line(x, l)) and v[-1] == y] for k in ("pairs", "judge")}
            if len(true["judge"]) >= 4 and true["pairs"]: todo += [(q, l, s, [(v[s], v[s + 1]) for v in true["pairs"]], [(v[s], v[s + 1]) for v in true["judge"]]) for s in range(len(l["ops"]))]
        q["cands"], q["hand"] = [], hand[q["task"]]["lists"][0]["unseen"]; q["reach"] = {}
    d.read([p for t in todo for p in (*t[3], *t[4])]); alive = {(i, k) for i, t in enumerate(todo) for k in d.near([d.codes[p] for p in t[4]], 50)}; print("   ", len({id(q) for q, *_ in todo}), "tasks,", len(todo), "steps", flush=True); hits = collections.Counter()
    for part in (slice(0, 4), slice(4, 8)):                                         # a program with nothing right on four grids is dropped; on two it would be one in four of those that are right half of the time
        ask = [(i, k, x, y) for i, k in sorted(alive) for x, y in todo[i][4][part]]
        for (i, k, *_), (ok, _) in zip(ask, d.check([(x, y, d.L[k]) for _, k, x, y in ask])): hits[i, k] += ok
        alive = {a for a in alive if hits[a]}
    mine = [own(d, ps) for *_, ps, _ in todo]; ask = [(i, x, y) for i, t in enumerate(todo) for x, y in t[4]]; hit = collections.Counter()
    for (i, *_), (ok, _) in zip(ask, d.check([(x, y, mine[i]) for i, x, y in ask])): hit[i] += ok
    for i, (q, l, s, _, js) in enumerate(todo):
        k = max(range(len(d.L)), key=lambda k: hits[i, k]); q["reach"].setdefault(f"{l['bg']} {l['ops']}", []).append((hits[i, k], hit[i], len(js)))
        if s == 0: pure = []
        pure.append(k)
        if s == len(l["ops"]) - 1:
            with_own = tuple(d.L[k] if hits[j, k] >= hit[j] else mine[j] for j, k in zip(range(i - s, i + 1), pure))
            for steps in dict.fromkeys((tuple(d.L[k] for k in pure), with_own)): q["cands"].append({"steps": steps, "numbers": [next((k for k, p in enumerate(d.L) if p == x), "private") for x in steps], "by hand": l["ops"]})
    for q in Q: q["best"] = max(q["reach"].values(), key=lambda v: (min(max(a, b) / n for a, b, n in v), sum(max(a, b) / n for a, b, n in v)), default=[])


def stand_in(e, lib, floor, asked):
    """A library of the same size that nobody found by running. foreign: the first pair of tasks that are not asked, in a drawn order, then their second pairs, ..."""
    r = np.random.default_rng(3)
    if floor == "shuffled": return np.stack([r.permutation(c) for c in np.array(lib).T], 1).tolist()
    if floor == "random": return r.integers(0, e.book, (len(lib), e.steps)).tolist()
    ts = r.permutation([t for t in sorted(e.own) if t not in asked]); ps = [e.own[t][i] for i in range(10) for t in ts if len(e.own[t]) > i][:len(lib)]
    if len(ps) < len(lib): raise SystemExit(f"foreign: the tasks that are not asked have {len(ps)} pairs, the library has {len(lib)} programs; ask fewer tasks")
    return e.programs_of(ps).tolist()


if __name__ == "__main__":
    a = arguments(__doc__, what=("hand", "hand, all, built, built3, builtbank or ceiling"), many=(100, "tasks or questions"), library=("", "which library"), floor=("real", "real, shuffled, random or foreign")); t0 = time.time(); e = Run(a.run)
    Q = built_bank(e, a.many) if a.what == "builtbank" else built(e, a.many, 3 if a.what == "built3" else 2) if a.what[:5] == "built" else tasks_asked(e, a.what, a.many); a.library = a.library or ("library_bank" if e.trained["bank"] else "library"); lib = library(e.tag, a.out, a.library)
    if a.floor != "real": lib = stand_in(e, lib, a.floor, {q["task"] for q in Q})
    d = Desk(e, lib); r = random.Random(2); d.write([(((1, 2), (3, 4)), d.L[0])]); t1 = time.time(); print(len(Q), "questions |", len(d.L), "programs,", a.floor, "| loaded and compiled in", round(t1 - t0), "s", flush=True)
    if a.what != "ceiling":
        undoers(d, [r.choice(ps) for t in r.sample(sorted(e.own), 200) if (ps := [tup(q["input"]) for q in e.own[t] if len(q["input"]) * len(q["input"][0]) <= 60])][:30]); print(len(d.undo), "programs are undone by one of the library,", sum(k == u for k, u in d.undo.items()), "of them by themselves", round(time.time() - t1), "s", flush=True)
    t2 = time.time()
    for k in range(0, len(Q), TOGETHER):
        part = Q[k:k + TOGETHER]; one_piece(d, part); (ceiling if a.what == "ceiling" else search)(d, part); left = lambda: [q for q in part if not q["accepted"]]  # noqa: E731
        for these in ((1, 2, 3),) if a.what == "ceiling" else ((1, 2), (3,)): judge(d, [(q, c) for q in left() for c in q["cands"] if len(c["steps"]) in these])     # a longer list only where no shorter one is accepted
        if a.what != "ceiling": with_private(d, left()); judge(d, [(q, c) for q in left() for c in q["cands"]])
        print(k + len(part), "judged", dict(d.done), round(time.time() - t2), "s", flush=True); d.wrote, d.asked, d.codes = {}, {}, {}
    doubts(d, Q); name = one_program(d, Q); no = (lambda t: [],) * 2 if a.what[:5] == "built" else ()
    res = {"run": e.tag, "library": a.library, "programs": len(d.L), "floor": a.floor, "what": a.what, "limits": dict(shown=SHOWN, near=NEAR, beam=BEAM, wide=WIDE, combos=COMBOS, later=LATER, private=PRIVATE, read_from=READ_FROM, tried=TRIED, judged=JUDGED), "undone": len(d.undo), "seconds a question": round((time.time() - t2) / len(Q), 1), "work": dict(d.done), "GiB": round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1), "all": summary(Q, name, *no)}
    for kind in sorted({q["kind"] for q in Q}): res[kind] = summary(Q, name, *no, kind=kind)
    for k, v in res.items(): print(k, v if not isinstance(v, dict) or k == "work" else "".join(f"\n    {n:28} {x}" for n, x in v.items()))
    keep = lambda c: {k: v for k, v in c.items() if k != "steps"} | {"steps": [[list(map(list, rows)), ends] for rows, ends in c["steps"]]}  # noqa: E731
    for q in Q:
        for c in q["accepted"][:1]: print("  ", q["task"], "|", q["kind"], "| list", c["numbers"], "judge", c["judge"], "without", c["without"], "measure", c["measure"], "| one piece", q["plain"]["judge"], q["plain"]["measure"], "| accepted", len(q["accepted"]), q.get("ops", ""), q["doubt"] and f"| {q['doubt']}")
    if a.what == "ceiling":
        print("every step done on half of the true grids: by library programs", sum(any(all(x >= n / 2 for x, _, n in v) for v in q["reach"].values()) for q in Q), "tasks, by library or private programs", sum(any(all(max(x, y) >= n / 2 for x, y, n in v) for v in q["reach"].values()) for q in Q), "| tasks with a list by hand that is right on 4 of the 8 judging grids", sum(bool(q["reach"]) for q in Q))
        for q in Q: print("  ", q["task"], "|", q["kind"], "| of 16 by hand", q["hand"], "| one piece", q["plain"]["judge"], q["plain"]["measure"], "| best list, each step (library, private, of)", q["best"], "| as a list, right of 8 by the check", max((c["checked"] for c in q["cands"]), default=None))
    res["tasks"] = {q["task"]: {"kind": q["kind"], "plain": [q["plain"]["judge"], q["plain"]["measure"]], "tried": len(q["cands"]), "accepted": [keep(c) for c in q["accepted"]], **{k: q[k] for k in ("ops", "reach", "best", "hand", "doubt") if k in q}} for q in Q}
    (a.out / f"lists-{e.tag}-{a.what}{'' if a.floor == 'real' else '-' + a.floor}.json").write_text(json.dumps(res))
    if not e.book: n = np.array(sorted({i for v in res["tasks"].values() for c in v["accepted"] for rows, _ in c["steps"] for r in rows for i in r}), int); np.savez(a.out / f"lists-{e.tag}-{a.what}.vectors.npz", numbers=n, vectors=e.codes[n].numpy())      # what the numbers in "steps" stand for
