"""make_exam.py made <processes>     The questions of the exam, all on pictures that no arm trains on, three pairs shown, only questions that the shown pairs settle. One set for all arms, in three parts of halves: A (shared by ARC tasks), B (one task), R (the other practised halves, arm C only).
 choice, act            the half alone; the act on true marks
 row                    a choice and an act that no arm ever joins: shown by other rules (three pictures with marks of the choice, three triples of the act after other choices), and from three pairs of the rule itself
 fixed                  for every half: 8 pictures whose pair may become its one program, 8 to choose among them (both training pictures), 20 exam pictures of tasks that do not use the half, and up to 8 pictures of every ARC task that does use it"""
import os, sys; sys.dont_write_bytecode = True
os.environ.update(MDLARC_NEO_PARTS="list", MDLARC_NEO_PARTS_SHARE="0.14", MDLARC_NEO_TWO_GRIDS="24", MDLARC_NEO_CODE="once", MDLARC_NEO_PROGRAM="codes", MDLARC_NEO_CROSS_KEYS="end", MDLARC_NEO_CROSS_TAIL="1", MDLARC_NEO_DEMO_READS="pair", MDLARC_NEO_PROGRAM_READ="all", MDLARC_NEO_BOOK_ENTRIES="512", MDLARC_NEO_BOOK_SIZE="32")
from arms import Arm, PP
Q = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts"; sys.path[:0] = [Q + "/plan"]
import collections, hashlib, json, pickle, random, time
import numpy as np
import make_lists as ml, make_parts as mp
from make_parts import OUT, act, choose, j, pool, say
sys.path.append("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
CAP = 1500; cells = lambda ps: sum(len(g) * len(g[0]) for p in ps for g in p.values())  # noqa: E731
e14 = lambda g: [[14 if v == -1 else int(v) for v in r] for r in g]  # noqa: E731
def alone(D, form, k, many, name):
    got, rng = [], random.Random(f"exam {form} {k} {name}"); members = [c for c, _ in D.choices[k]] if form == "choice" else D.acts[k]
    for turn in range(60 * many):
        if len(got) == many: break
        b = members[turn % len(members)]
        if form == "choice":
            at = next(v for c, v in D.choices[k] if c == b); e = D._apart(rng, [(int(p),) for p in rng.choices(at, k=12)], 4, set())
            if e is None: continue
            *shown, (x,) = e; fits = np.logical_and.reduce([D.of[p] == D.of[p, b] for p, in shown]); there = D.of[x][fits]; q = dict(form="choice", part=b, shown=[p for p, in shown], asked=x)
            if not (there[there >= 0] == D.of[x, b]).all(): continue
        else:
            e = D._acts_shown(rng, b, 4, set())
            if e is None: continue
            row = lambda z: D.ids[D.first[z[0]] + z[1]]  # noqa: E731
            fits = np.logical_and.reduce([row(z) == row(z)[b] for z in e[:-1]]); there = row(e[-1])[fits]; q = dict(form="act", part=b, shown=e[:-1], asked=e[-1])
            if not (there[there > 0] == row(e[-1])[b]).all(): continue
        shown, asked = D.pairs(q)
        if cells([*shown, asked]) <= CAP: got.append(dict(form=form, cls=int(k), half=int(b), shown=shown, asked=asked, tasks_shown=len(shown)))
    return got
def rows(D, name, many, open_all):
    """never met, both ways of showing"""
    held = D.t["held"] & D.C[:, None] & D.B[None]; E = collections.defaultdict(list); e = D.t["entry"]; e = e[D.B[e[:, 2]]]; why = collections.Counter()
    for p, w, b in e.tolist():
        for c in np.flatnonzero((D.of[p] == w) & held[:, b] & D.free[:, D.task[p]]): E[int(c), b].append((p, w))
    E = {k: v for k, v in E.items() if len({D.task[p] for p, _ in v}) >= 4}
    ks = sorted(E); jobs = [(c, b, [KEEP[p] for p, _ in random.Random(f"same {c} {b}").sample(E[c, b], min(8, len(E[c, b])))]) for c, b in ks]
    with pool() as pl: S = pl.map(ml.same_as, jobs, chunksize=1)
    known = {k for k, w, o in S if w or o}; say(name, "joinings never met with four tasks of exam pictures", len(ks), "left out as a whole training task or an operation of the bank", len(known)); by = collections.defaultdict(list)
    for k in ks:
        if k not in known: by[int(D.cc[k[0]]), int(D.cb[k[1]])].append(k)
    got = []; rng = random.Random(f"rows {name}"); order = sorted(by); all_ = lambda p: np.where(D.of[p][:, None] >= 0, D.ids[D.first[p] + np.maximum(D.of[p], 0)], 0)  # noqa: E731
    per = collections.Counter()
    for turn in range(400):
        for k in order:
            if len(got) == many or per[k] >= max(6, 2 * many // max(1, len(order))): continue
            c, b = by[k][turn % len(by[k])]; own = D._apart(rng, E[c, b], 4, set())
            if own is None: continue
            (x, w), *mine = own; T = [all_(p) for p, _ in own]; goal = [int(t[c, b]) for t in T]; fits = np.logical_and.reduce([t == v for t, v in zip(T, goal)])
            if (fits & open_all).any(): why["a practised joining gives the same four pairs"] += 1; continue
            tasks = {D.task[p] for p, _ in own}; at = next(v for d, v in D.choices[k[0]] if d == c); sc = D._apart(rng, [(int(p),) for p in rng.choices(at, k=20)], 3, {D.task[x]}); sa = D._acts_shown(rng, b, 3, {D.task[x]}, int(D.cc[c])) if b in D.after else None
            if not sc or not sa: why["too few pictures"] += 1; continue
            fc = np.logical_and.reduce([D.of[p] == D.of[p, c] for p, in sc]); th = D.of[x][fc]; r = lambda z: D.ids[D.first[z[0]] + z[1]]; fb = np.logical_and.reduce([r(z) == r(z)[b] for z in sa]); tb = D.ids[D.first[x] + w][fb]  # noqa: E731
            if not (th[th >= 0] == D.of[x, c]).all() or not (tb[tb > 0] == goal[0]).all(): why["not settled by what is shown"] += 1; continue
            other = np.logical_and.reduce([t == v for t, v in zip(T[1:], goal[1:])]) & (T[0] != goal[0]) & (T[0] > 0)
            u = rng.choice([v for v in D._cb if v != k[1]]); un = rng.choice(D.after[rng.choice(D.acts[u])]); ub = next(q for q in D.acts[u] if un in D.after[q])
            X, W, Y = D.picture, D.marking, D.answer; tr = lambda p, m, f: [X(p), W(p, m), Y(p, m, f)]  # noqa: E731
            q = dict(cls=list(k), half=[int(c), int(b)], own=[tr(p, m, b) for p, m in mine], asked=tr(x, w, b), by_choice=[[X(p), W(p, D.of[p, c])] for p, in sc], by_act=[tr(p, m, b) for p, m, _ in sa], unrelated=tr(un[0], un[1], ub), own_settled=not bool(other.any()))
            if max(sum(len(g) * len(g[0]) for z in v for g in z) for v in (q["own"], q["by_act"])) + sum(len(g) * len(g[0]) for g in q["asked"]) > 1.5 * CAP: why["too large"] += 1; continue
            got.append(q); per[k] += 1
    say(name, "questions never met", len(got), "joinings", len({tuple(q["half"]) for q in got}), "class pairs", len(per), "own pairs settle it", sum(q["own_settled"] for q in got), dict(why)); return got
def fixed(E, D, name, some=None):
    """E: training pictures, D: exam pictures"""
    out = []
    for form in ("choice", "act"):
        halves = [int(i) for i in np.flatnonzero(D.C if form == "choice" else D.B)]
        if some: halves = [h for h in some[form]]
        for h in halves:
            rng = random.Random(f"fixed {name} {form} {h}")
            def draw(Z, n, tasks):
                if form == "choice": v = next((a for q in Z.choices.values() for c, a in q if c == h), []); v = [(int(p), int(Z.of[p, h])) for p in v]
                else: v = [(p, w) for p, w, _ in Z.after.get(h, [])]
                rng.shuffle(v); got = []
                for p, w in v:
                    if Z.task[p] in tasks: continue
                    y = [Z.picture(p), Z.marking(p, w)] + ([Z.answer(p, w, h)] if form == "act" else [])
                    if sum(len(g) * len(g[0]) for g in y) > 450: continue
                    got.append(y); tasks.add(Z.task[p])
                    if len(got) == n: break
                return got
            tasks = set(); cand = draw(E, 8, tasks); sel = draw(E, 8, tasks); test = draw(D, 20, set())
            if len(cand) < 4 or len(sel) < 4 or len(test) < 10: continue
            out.append(dict(form=form, half=h, cls=int((D.cc if form == "choice" else D.cb)[h]), cand=cand, sel=sel, test=test, home=home(form, h)))
    say(name, "halves with a test of one program", collections.Counter(q["form"] for q in out), "pictures of the tasks that use them", sum(len(v) for q in out for v in q["home"].values())); return out
def home(form, h):
    """{task that uses the half: [picture, marks(, answer)]} on that task's own pictures. An act: after the task's own choice."""
    out = {}; I = j.MAKER.inputs; p = PARTS[form][h]
    for t in p["tasks"][:12]:
        rng = random.Random(f"home {form} {h} {t}"); got = []; cut = HOME_CUT.get((h, t)) if form == "act" else None
        if form == "act" and cut is None: continue
        for i in rng.sample(range(I.many(t)), min(I.many(t), 150)):
            x = I.grid(t, i)
            if len(x) * len(x[0]) > 200: continue
            if form == "choice": w = choose(p, x, 0.5); y = None
            else: w = choose(dict(kind=KIND[t, cut], task=t, value=cut), x, 0.5); y = act(p, x, w, 0.5) if w else None
            if w is None or w == x or (form == "act" and (y is None or y != I.grid(t, i, 1))): continue
            got.append([list(map(list, x)), e14(w)] + ([list(map(list, y))] if form == "act" else []))
            if len(got) == 8: break
        if len(got) >= 5: out[t] = got
    return out
if __name__ == "__main__":
    import bank as BK, bank_practice as BP, ops
    j.start(mp.D, j.RE_ARC, None); PARTS = ml.PARTS = mp.PARTS = pickle.load(open(OUT / "parts.pkl", "rb")); P = ml.P = pickle.load(open(OUT / "table.pkl", "rb")); mp.CELLS = 400
    exam = np.array([random.Random(f"exam {hashlib.md5(repr(p[1]).encode()).hexdigest()}").random() < 0.2 for p in P]); KEEP = np.flatnonzero(exam).tolist(); p0 = BP.practice(); ml.BK, ml.ops = BK, ops
    ml.OPS = [p0.bank.ops[i] for k in BP.KINDS for i in p0.members[k]]; ml.TASKS = sorted(t for t in {c["task"] for c in j.MAKER.cuts} if j.MAKER.split[t] == "known")
    CN = json.load(open("made/count.json"))["rows"]; KIND = {(c["task"], c["value"]): c["kind"] for c in j.MAKER.cuts}; HOME_CUT = {}
    for h, p in enumerate(PARTS["act"]):
        back = next((r["back"] for r in CN if r["task"] == p["task"] and r["value"] == p["value"]), None)
        for r in sorted(CN, key=lambda r: r["bl"]):
            if back is not None and r["back"] == back: HOME_CUT.setdefault((h, r["task"]), r["value"])
    X, F = {}, {}; D = {a: Arm("made/exam.npz", a) for a in "ABC"}; E = {a: Arm("made/train.npz", a) for a in "AB"}; open_all = D["C"].joined; say("read")
    for a, per in (("A", (12, 60)), ("B", (12, 60)), ("C", (3, 5))):
        no = set() if a != "C" else {("choice", k) for q in "AB" for k in D[q]._cc} | {("act", k) for q in "AB" for k in D[q]._cb}; name = "R" if a == "C" else a
        for form, ks, n in (("choice", D[a]._cc, per[0]), ("act", D[a]._cb, per[1])):
            X[name, form] = [q for k in ks if (form, k) not in no for q in alone(D[a], form, k, n, name)]; say(name, form, "questions", len(X[name, form]), "classes", len({q["cls"] for q in X[name, form]}), "halves", len({q["half"] for q in X[name, form]}))
        if a != "C": X[name, "row"] = rows(D[a], name, 300, open_all); F[name] = fixed(E[a], D[a], name)
    pickle.dump(dict(alone=X, fixed=F), open(OUT / "exam.pkl", "wb")); say("exam", round((OUT / "exam.pkl").stat().st_size / 2**20), "MB")
