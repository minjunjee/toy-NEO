"""Does a practised program mean the same on tasks never met, alone and two or three in a row? Nothing is trained and no code is changed.
exam.sh <run> <GPU 0-3> [parts] [--out folder]        the one command: it makes the run's library of unnamed programs first (library_bank.py) when it is not there, then asks. Under 6 GiB
  parts     any of alone,row,found,real,without (all). `without` needs `found`. Results of the parts asked before are kept in exam-<run>.json, so a second call adds to them

The paper is exam_paper.json.gz beside this file, written once by exam_paper.py before any run was asked; its head says where the grids come from. Which places a run never met is read from the run's own training files and said.
  alone     one fixed program for an operation, chosen as measure_operations.py does (of up to 8 written on training tasks' grids of the other half the one that is right on most), asked on one new grid.
            Beside it the fixed program of another operation of the same group whose answer is another one
  row       the fixed programs of two or three operations one after the other, every grid in between really written; and with one of them exchanged for another operation's program
  found     nobody says which operations: the search of write_lists.py over the unnamed library, on three shown pairs; of the lists that give every shown pair the shortest, of these the likeliest, answers the asked grids
            (known_lists.py does the same with the eleven named tasks). Right: every asked grid. Beside it: told, the fixed programs of the built operations on all shown and asked grids; and read, the network
            reads the three pairs itself and answers at once
  real      the same with BARC tasks: rules a language model wrote, four pairs shown, eight asked
  without   how often is the search right by chance? 60 questions of two operations again, with every library program taken out that does an operation of the kinds of one half, at least one of which the question needs

MARKS, fixed on 25 December before any run was asked, with the numbers of operations-<run>.json known (82.5 and 84.3 on new grids of known tasks). The place is the one the run never met: evaluation after a training without
the evaluation tasks, barc for a run that had them. Between the two marks: undecided."""
from trained import *
import write_lists as W
from split import tup

HERE_ = Path(__file__).resolve().parent
MARKS = {  # question: (pass from, fail below)
    "alone, 22 kinds, grids up to 200 cells": (75, 50), "alone, less new grids of known tasks, points": (-5, -15), "alone, another operation's program (pass up to, fail above)": (5, 10),
    "two in a row, told": (60, 40), "three in a row, told": (45, 25), "one, found": (50, 25), "two, found": (30, 12), "three, found": (15, 5),
    "of questions with a list that gives every shown pair, right": (80, 60), "real rules of one": (50, 25), "real rules of two": (30, 12), "real rules of three": (15, 5)}
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("run"); ap.add_argument("parts", nargs="?", default="alone,row,found,real,without")
ap.add_argument("--out", type=Path, default=REPORTS); ap.add_argument("--paper", type=Path, default=HERE_ / "exam_paper.json.gz"); ap.add_argument("--every", type=int, default=1, help="ask only every n-th question of found and real, for a try")
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); PARTS = a.parts.split(","); t0 = time.time(); e = Run(a.run, 20000)
import bank_practice as BP, kinds
import gzip; paper = json.loads(gzip.decompress(a.paper.read_bytes()) if a.paper.suffix == ".gz" else a.paper.read_text()); p = BP.practice(); b = p.bank; at = {o: i for i, o in enumerate(b.ops)}; N = [at[tuple(o)] for o in paper["operations"]]; KIND = lambda i: kinds.general(b.ops[i])  # noqa: E731
G = lambda g: tuple(map(tuple, g)); clock = lambda: f"{time.time() - t0:6.0f} s"  # noqa: E731
file = a.out / f"exam-{e.tag}.json"; kept = json.loads(file.read_text()) if file.exists() else {}; rows = kept.get("rows", {}); res = kept.get("results", {})
trained_on = set(json.loads((WORK / a.run / "assets/challenges.json").read_text())) | set(e.own); ev = {q["task"] for q in paper["alone"] if q["place"] == "evaluation"}
NEVER = "evaluation" if not ev & trained_on else "barc"; print(e.tag, e.trained, f"| evaluation tasks in training: {len(ev & trained_on)} of {len(ev)}, so never met: {NEVER}" + (" and barc" if NEVER == "evaluation" else ""), clock(), flush=True)


# --- the fixed program of an operation, as in measure_operations.py -------------------------------------------------------------------------------------------------

def shows(op, side, many, rng):
    out, tasks = [], set()
    for g in rng.sample(list(b.where[op]), min(60, len(b.where[op]))):
        if P.half(b.task[g]) != side or b.task[g] in tasks or len(b.rivals(g, op)) > 40: continue
        out.append(int(g)); tasks.add(b.task[g])
        if len(out) == many: break
    return out


def fixed(todo):
    show = {(op, side): shows(op, side, 8, random.Random(f"{op} {side}")) for op, side in todo}; got = collections.defaultdict(list); right = collections.Counter()
    keys = [(k, p.pair(g, k[0])) for k in show for g in show[k]]
    for (k, _), d in zip(keys, e.programs_of([x for _, x in keys], short=False)): got[k].append(tuple(d.tolist()))
    tried = [(k, d, p.pair(g, k[0])) for k in got for d in sorted(set(got[k])) for g in show[k]]
    for (k, d, _), ok in zip(tried, e.check([(x["input"], x["output"], d) for _, d, x in tried])[0]): right[k, d] += bool(ok)
    return {k: max(sorted(set(v)), key=lambda d: (right[k, d], v.count(d))) for k, v in got.items()}


side = lambda t: not P.half(t)  # noqa: E731
need = {(N[i], side(q["task"])) for q in paper["alone"] if "alone" in PARTS for i in (q["op"], q["other"]) if i is not None} | {(N[i], side(q["task"])) for q in paper["row"] if "row" in PARTS for i in (*q["ops"], q["swap"][1])}
need |= {(N[i], side(q["task"])) for part in ("found", "real") if part in PARTS for q in paper[part][:: a.every] for i in q["ops"]}
F = fixed(sorted(need)); print("fixed programs", len(F), "of", len(need), "asked", clock(), flush=True)
prog = lambda i, t: F.get((N[i], side(t)))  # noqa: E731
lib_program = lambda c: ((tuple(map(int, c)),), None)                   # noqa: E731    a program as Desk takes it


def save():
    file.write_text(json.dumps({"run": e.tag, "epoch": e.trained["epoch"], "never met": NEVER, "marks": {k: list(v) for k, v in MARKS.items()}, "results": res, "rows": rows}, indent=None)); (a.out / f"exam-{e.tag}-short.json").write_text(json.dumps({"run": e.tag, "never met": NEVER, "results": res}, indent=1))


def say(part, name, answers):
    if answers: s = share(answers); res.setdefault(part, {})[name] = s; print(f"  {name:78} {s['right']:5.1f} {str(s['ci']):16} {s['n']} questions, {s['tasks']} tasks", flush=True)


# --- the parts ------------------------------------------------------------------------------------------------------------------------------------------------------

def alone():
    ask = [(n, how, q["x"], q["y"], c) for n, q in enumerate(paper["alone"]) for how, i in (("own", q["op"]), ("other", q["other"])) if i is not None and (c := prog(i, q["task"])) is not None]
    out = [{} for _ in paper["alone"]]
    for (n, how, *_), ok in zip(ask, e.check([(x, y, c) for *_, x, y, c in ask])[0]): out[n][how] = bool(ok)
    rows["alone"] = [[r.get("own"), r.get("other")] for r in out]; g22 = set(map(str, BP.KINDS)); res["alone"] = {}
    G4 = {"22 kinds": lambda k: k in g22, "exchange": lambda k: "exchange" in k, "half turn and flips": lambda k: k in ("('turn', 'half turn')", "('turn', 'flip')"), "quarter turn and diagonal flips": lambda k: k in ("('turn', 'quarter')", "('turn', 'diagonal flip')")}
    Q = [(n, {**q, "k": str(tuple(q["kind"])), "small": q["size"] != "201 to 400"}, r) for n, (q, r) in enumerate(zip(paper["alone"], out))]
    for place in ("evaluation", "barc", "known new", "known own"):
        for g, f in G4.items():
            for how in ("own", "other"): say("alone", f"{place} | {g} | {how} program | up to 200 cells", {(q["task"], n): r[how] for n, q, r in Q if q["place"] == place and f(q["k"]) and q["small"] and how in r})
        for size in dict.fromkeys(q["size"] for _, q, _ in Q): say("alone", f"{place} | 22 kinds | own program | {size} cells", {(q["task"], n): r["own"] for n, q, r in Q if q["place"] == place and G4["22 kinds"](q["k"]) and q["size"] == size and "own" in r})
    res["alone"]["by kind, own program, right % and questions: " + ", ".join(("evaluation", "barc", "known new", "known own"))] = by = {}
    for k in dict.fromkeys(q["k"] for _, q, _ in Q):
        by[k] = [[round(100 * float(np.mean(v)), 1), len(v)] for place in ("evaluation", "barc", "known new", "known own") for v in [[r["own"] for _, q, r in Q if q["place"] == place and q["k"] == k and q["small"] and "own" in r] or [np.nan]]]; print("     ", by[k], k)
    rng = np.random.default_rng(0)                                                   # the difference to new grids of known tasks, kinds counted equally, tasks drawn again
    for place in ("evaluation", "barc", "known own"):
        cell = {(pl, k): collections.defaultdict(list) for pl in (place, "known new") for k in g22}
        for _, q, r in Q:
            if (q["place"], q["k"]) in cell and q["small"] and "own" in r: cell[q["place"], q["k"]][q["task"]].append(r["own"])
        ks = [k for k in g22 if cell[place, k] and cell["known new", k]]; mean = lambda c, pick: np.mean([v for t in pick(sorted(c)) for v in c[t]])  # noqa: E731
        diff = lambda pick: 100 * float(np.mean([mean(cell[place, k], pick) - mean(cell["known new", k], pick) for k in ks])); again = [diff(lambda ts: [ts[i] for i in rng.integers(0, len(ts), len(ts))]) for _ in range(500)]  # noqa: E731
        res["alone"][f"{place} less known new, 22 kinds, up to 200 cells"] = {"points": round(diff(lambda ts: ts), 1), "ci": [round(float(v), 1) for v in np.percentile(again, (2.5, 97.5))]}; print("  ", place, "less known new", res["alone"][f"{place} less known new, 22 kinds, up to 200 cells"], flush=True)


def row():
    Q = paper["row"]; jobs, steps, own, keys = [], [], [], []
    for n, q in enumerate(Q):
        d = [prog(i, q["task"]) for i in q["ops"]]; s, o = q["swap"]; other = prog(o, q["task"])
        if any(c is None for c in d): continue
        jobs.append((q["line"][0], d)); keys.append((n, "own")); own.append(n)
        if other is not None: jobs.append((q["line"][0], d[:s] + [other] + d[s + 1:])); keys.append((n, "swap"))
    got = {k: [None if g is None else G(g) for g in z] for k, z in zip(keys, e.chain(jobs))}; true = [(n, s, Q[n]["line"][s], Q[n]["line"][s + 1], prog(i, Q[n]["task"])) for n in own for s, i in enumerate(Q[n]["ops"])]; each = collections.defaultdict(dict)
    for (n, s, *_), ok in zip(true, e.check([(x, y, c) for *_, x, y, c in true])[0]): each[n][s] = bool(ok)
    last = lambda n, how: (z := got.get((n, how))) is not None and len(z) == len(Q[n]["ops"]) and z[-1] == G(Q[n]["line"][-1])  # noqa: E731
    rows["row"] = [[last(n, "own"), last(n, "swap") if (n, "swap") in got else None, [each[n][s] for s in sorted(each[n])]] if n in each else None for n in range(len(Q))]; res["row"] = {}
    for place in ("evaluation", "barc", "known new"):
        for steps in (2, 3):
            ns = [n for n in own if Q[n]["place"] == place and len(Q[n]["ops"]) == steps]; w = {2: "two", 3: "three"}[steps]
            say("row", f"{place} | {w} in a row", {(Q[n]["task"], n): last(n, "own") for n in ns}); say("row", f"{place} | {w} in a row, one exchanged for another operation's", {(Q[n]["task"], n): last(n, "swap") for n in ns if (n, "swap") in got})
            for s in range(steps): say("row", f"{place} | {w} in a row, step {s + 1} alone on the true grid", {(Q[n]["task"], n): each[n][s] for n in ns})
            say("row", f"{place} | {w} in a row, every step right on the true grid", {(Q[n]["task"], n): all(each[n].values()) for n in ns})


def choose(d, q):
    """of the lists that give every shown pair the shortest, of these the likeliest: is it right on every asked grid?"""
    lists = [c["numbers"] for c in q["cands"]]; ls = [tuple(d.L[k] for k in l) for l in lists]; gives = lambda pairs, some: (got := iter(d.ask([(x, y, s) for s in some for x, y in pairs]))) and [[next(got) for _ in pairs] for _ in some]  # noqa: E731
    fit = [k for *_, k in sorted((len(ls[k]), -sum(lp for _, lp in got), k) for k, got in enumerate(gives(q["shown"], ls)) if all(ok for ok, _ in got))]
    right = [[ok for ok, _ in got] for got in gives(q["asked"], [ls[k] for k in fit])]
    return {"fit": len(fit), "of them right": sum(map(all, right)), "right": bool(right and all(right[0])), "asked right": sum(right[0]) if right else 0, "chosen": list(map(int, lists[fit[0]])) if fit else []}


def desk(lib):
    d, r = W.Desk(e, lib), random.Random(2); W.undoers(d, [r.choice(ps) for t in r.sample(sorted(e.own), 200) if (ps := [x for x, _ in W.as_pairs(e.own[t]) if len(x) * len(x[0]) <= 60])][:30]); return d


def searched(d, Q, part):
    out = {}
    for k in range(0, len(Q), W.TOGETHER):
        some = Q[k: k + W.TOGETHER]
        for q in some: q["pairs"] = list(q["shown"])
        W.search(d, some); out.update({q["n"]: choose(d, q) for q in some}); d.wrote, d.asked, d.codes = {}, {}, {}
        print(f"  {part}: {k + len(some)} of {len(Q)} searched, {sum(v['right'] for v in out.values())} right", clock(), flush=True)
    return out


def questions(part): return [{"task": f"{q['place']} {q['task']} {q['steps']}", "from": q["task"], "place": q["place"], "steps": q["steps"], "ops": q["ops"], "n": n, "shown": [(G(x), G(y)) for x, y in q["shown"]], "asked": [(G(x), G(y)) for x, y in q["asked"]]}
                             for n, q in enumerate(paper[part]) if n % a.every == 0]


def beside(d, Q):
    """told: do the fixed programs of the built operations give all shown and asked pairs? read: the network reads the shown pairs itself"""
    jobs = [(q["n"], j, x, y, tuple(lib_program(prog(i, q["from"])) for i in q["ops"])) for q in Q if q["ops"] and all(prog(i, q["from"]) is not None for i in q["ops"]) for j, (x, y) in enumerate(q["shown"] + q["asked"])]; told = collections.defaultdict(list)
    for (n, *_), (ok, _) in zip(jobs, d.ask([(x, y, s) for *_, x, y, s in jobs])): told[n].append(ok)
    read = collections.defaultdict(list)
    for q, ok, _ in e.answers([e.question([{"input": x, "output": y} for x, y in q["shown"]], x, y, key=q["n"]) for q in Q for x, y in q["asked"]]): read[q["key"]].append(ok)
    return {n: all(v) for n, v in told.items()}, {n: all(v) for n, v in read.items()}


def report(part, Q, out, told, read):
    rows[part] = {str(q["n"]): {**out[q["n"]], "told": told.get(q["n"]), "read": read.get(q["n"])} for q in Q}; res[part] = {}
    for place in dict.fromkeys(q["place"] for q in Q):
        for steps in (1, 2, 3):
            these = [q for q in Q if q["place"] == place and q["steps"] == steps]; w = f"{place} | {('one', 'two', 'three')[steps - 1]}"; key = lambda q: (q["from"], q["n"])  # noqa: E731
            say(part, f"{w} | found", {key(q): out[q["n"]]["right"] for q in these}); say(part, f"{w} | told", {key(q): told[q["n"]] for q in these if q["n"] in told}); say(part, f"{w} | found where told is right", {key(q): out[q["n"]]["right"] for q in these if told.get(q["n"])})
            say(part, f"{w} | found where told is wrong", {key(q): out[q["n"]]["right"] for q in these if told.get(q["n"]) is False}); say(part, f"{w} | read at once", {key(q): read[q["n"]] for q in these if q["n"] in read}); say(part, f"{w} | some list gives every shown pair", {key(q): out[q["n"]]["fit"] > 0 for q in these})
        say(part, f"{place} | all | of questions with a list that gives every shown pair, right", {(q["from"], q["n"]): out[q["n"]]["right"] for q in Q if q["place"] == place and out[q["n"]]["fit"]})


def without(lib, Q):
    """The library without the programs that do an operation of the kinds of one half. What a program does: on 24 grids the operation whose answer it writes most often, at least on three quarters of five grids or more"""
    r = random.Random(3); ks = sorted(set(map(str, map(tuple, (q["kind"] for q in paper["alone"]))))); away = set(r.sample(ks, len(ks) // 2)); gs = [i for i in r.sample(range(len(b.grids)), len(b.grids)) if 9 <= b.grids[i][1].size <= 100][:24]
    used = sorted({N[i] for q in paper["alone"] for i in (q["op"],)}); z = e.apply([(b.grids[g][1].tolist(), tuple(c)) for c in lib for g in gs], slots=60000, rows=512); does = []
    import bank as BK
    for k in range(len(lib)):
        hit, n = collections.Counter(), collections.Counter()
        for j, g in enumerate(gs):
            w = z[k * len(gs) + j]; m = BK.mark(np.ascontiguousarray(np.array(w, np.int8))) if w else 0
            for i in used:
                if b.table[g, i] and b.table[g, i] != b.same[g]: n[i] += 1; hit[i] += bool(m and m == b.table[g, i])
        does.append({i for i in used if n[i] >= 3 and hit[i] >= .75 * n[i]})
    keep = [c for c, s in zip(lib, does) if not any(str(KIND(i)) in away for i in s)]; Q = [q for q in Q if q["steps"] == 2 and any(str(KIND(N[i])) in away for i in q["ops"])]; Q = r.sample(Q, min(60, len(Q)))
    print(f"  without: {len(lib) - len(keep)} of {len(lib)} programs taken out, {sum(not s for s in does)} have no name; {len(Q)} questions", clock(), flush=True); out = searched(desk(keep), Q, "without"); full = rows["found"]; res["without"] = {"programs taken out": len(lib) - len(keep), "of": len(lib), "kinds": sorted(away)}
    rows["without"] = {str(k): v for k, v in out.items()}; key = lambda q: (q["from"], q["n"])  # noqa: E731
    say("without", "the needed programs are missing | right", {key(q): out[q["n"]]["right"] for q in Q}); say("without", "the needed programs are missing | some list gives every shown pair", {key(q): out[q["n"]]["fit"] > 0 for q in Q}); say("without", "the same questions with the whole library | right", {key(q): full[str(q["n"])]["right"] for q in Q})


def verdict():
    """the marks against the place the run never met"""
    get = lambda part, name, f="right": res.get(part, {}).get(name, {}).get(f); v = {}  # noqa: E731
    have = {"alone, 22 kinds, grids up to 200 cells": get("alone", f"{NEVER} | 22 kinds | own program | up to 200 cells"), "alone, less new grids of known tasks, points": get("alone", f"{NEVER} less known new, 22 kinds, up to 200 cells", "points"),
            "alone, another operation's program (pass up to, fail above)": get("alone", f"{NEVER} | 22 kinds | other program | up to 200 cells"), "two in a row, told": get("row", f"{NEVER} | two in a row"), "three in a row, told": get("row", f"{NEVER} | three in a row"),
            **{f"{w}, found": get("found", f"{NEVER} | {w} | found") for w in ("one", "two", "three")}, "of questions with a list that gives every shown pair, right": get("found", f"{NEVER} | all | of questions with a list that gives every shown pair, right"),
            **{f"real rules of {w}": get("real", f"barc | {w} | found") for w in ("one", "two", "three")}}
    for k, (good, bad) in MARKS.items():
        x = have[k]; up = "another" not in k; v[k] = [x, None if x is None else "pass" if (x >= good if up else x <= good) else "fail" if (x < bad if up else x > bad) else "undecided"]; print(f"  {k:70} {x}  {v[k][1]}")
    res["verdict"] = {"place": NEVER, **v}


for part in ("alone", "row"):
    if part in PARTS: print(part, flush=True); {"alone": alone, "row": row}[part](); save(); print(clock(), flush=True)
if {"found", "real", "without"} & set(PARTS):
    lib = library(e.tag, a.out, "library_bank"); print("library", len(lib), "programs", clock(), flush=True); d = desk(lib); print("undoers", len(d.undo), clock(), flush=True)
    for part in ("found", "real"):
        if part in PARTS: print(part, flush=True); Q = questions(part); told, read = beside(d, Q); report(part, Q, searched(d, Q, part), told, read); save(); print(clock(), flush=True)
    if "without" in PARTS and "found" in rows: print("without", flush=True); without(lib, [q for q in questions("found") if str(q["n"]) in rows["found"]]); save()
print("the marks", flush=True); verdict(); save(); print(clock(), "GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
