"""make_lists.py <out folder> <processes>     After make_parts.py: what is kept back, the partners of every act, the answers for training, the test. Writes parts_table.npz (training) and parts_test.json (never read by the training).
Everything is drawn by CLASS: halves that do the same up to a turn or an exchange of two colours count as one half, since training turns and recolours every question."""
import collections, hashlib, json, pickle, random, sys, time
sys.dont_write_bytecode = True
import numpy as np
import make_parts as mp
from make_parts import OUT, N, a, act, choose, j, m, pool, say
MOST_EXAM = 700
def rows(P):                                                                              # the table as arrays; markings of one picture stand together
    first = np.cumsum([0] + [len(p[2]) for p in P]); return first, np.stack([p[3] for p in P]), np.concatenate([p[4] for p in P])

def evaluation(q):                                                                        # joinings that give the demonstrations of an evaluation task, up to one change of the answers' colours. Its test pairs are not read
    name, demos, _ = EVAL[q]; left = None; mp.CELLS = 900
    for x, y in demos:
        marks = collections.defaultdict(list)
        for c, p in enumerate(PARTS["choice"]):
            if left is None or any(k[0] == c for k in left):
                w = choose(p, x)
                if w is not None: marks[w].append(c)
        now = {}
        for w, cs in marks.items():
            for b, p in enumerate(PARTS["act"]):
                old = [c for c in cs if left is None or (c, b) in left]
                if not old: continue
                z = act(p, x, w)
                if z is None: continue
                for c in old:
                    r = j.recolouring(z, y, {} if left is None else left[c, b])
                    if r is not None: now[c, b] = r
        left = now
        if not left: break
    mp.CELLS = 150; return name, sorted(left or ())

def answers(q):                                                                           # the grids of the wanted (marking, act) of one picture; None where the answer depends on the order in which sets are walked
    k, want = q; _, x, marks, _, ids = P[k]; out = {}
    for w, b in want:
        i = int(ids[w, b])
        if i in out: continue
        y = act(PARTS["act"][b], x, marks[w], 0.5); out[i] = y if y is not None and act(PARTS["act"][b], x, marks[w], 0.5, j.MAKER.backwards) == y else None
    return k, out

_settled = {}
def settled(k, c, b):
    if (k, c, b) not in _settled: x, w = P[k][1], P[k][2][P[k][3][c]]; y = act(PARTS["act"][b], x, w, 0.5); _settled[k, c, b] = y is not None and act(PARTS["act"][b], x, w, 0.5, j.MAKER.backwards) == y
    return _settled[k, c, b]

def same_as(q):                                                                           # is this joining a whole training task or a practised operation of the bank?
    c, b, ps = q; pairs = [(P[k][1], act(PARTS["act"][b], P[k][1], P[k][2][P[k][3][c]])) for k in ps]
    whole = [t for t in TASKS if all(j.run(j.MAKER.whole(t), x, seconds=0.2) == y for x, y in pairs)]
    ops_ = [str(o) for o in OPS if all((r := BK.result(ops.View(np.asarray(x, np.int8)), o)) is not None and tuple(map(tuple, r.tolist())) == y for x, y in pairs)]
    return (c, b), whole, ops_

def in_the_bank(q):                                                                       # does an operation that the finished run practises already make this choice, or do this act?
    side, i = q; r = random.Random(f"bank {q}"); part = PARTS[side][i]; hit = collections.Counter(); n = 0
    for k in r.sample(range(len(P)), 900):
        x = P[k][1]; h = np.asarray(x, np.int8); g = np.bincount(h.ravel(), minlength=10).argmax()
        if side == "choice":
            c = P[k][3][i]
            if c < 0: continue
            w = np.asarray(P[k][2][c]); goal = (w != -1) & (h != g)
            if not goal.any(): continue
            n += 1
            for o in KEEP:
                y = BK.result(ops.View(h), o); hit[o] += y is not None and y.shape == h.shape and np.array_equal((y != g) & (h != g), goal)
        else:                                                                              # an act after 'keep s': the bank's operation of the same s, on the marks of s
            s = r.choice(SEEN); y0 = BK.result(ops.View(h), ("keep", s))
            if y0 is None or y0.shape != h.shape: continue
            m_ = (y0 != g) & (h != g); w = tuple(tuple(int(v) if q_ else -1 for v, q_ in zip(a_, b_)) for a_, b_ in zip(h, m_))
            if not m_.any() or w == x: continue
            y = act(part, x, w)
            if y is None: continue
            n += 1
            for name in FORMS_OF_ACT:
                z = BK.result(ops.View(h), FORMS_OF_ACT[name](s)) if FORMS_OF_ACT[name](s) in ALL else None; hit[name] += z is not None and tuple(map(tuple, z.tolist())) == y
        if n == 40: break
    return q, n, (hit.most_common(1)[0] if hit else ("", 0))

if __name__ == "__main__":
    import bank as BK, bank_practice as BP, ops
    j.start(mp.D, j.RE_ARC, None); PARTS = pickle.load(open(OUT / "parts.pkl", "rb")); mp.PARTS = PARTS; P = pickle.load(open(OUT / "table.pkl", "rb")); C, B = PARTS["choice"], PARTS["act"]
    first, of, ids = rows(P); exam = np.array([random.Random(f"exam {hashlib.md5(repr(p[1]).encode()).hexdigest()}").random() < 0.2 for p in P]); say("table", len(P), "pictures", int(first[-1]), "markings; pictures for the test", int(exam.sum()))
    task_no = {t: i for i, t in enumerate(sorted({p[0] for p in P}))}; U = np.zeros((2, len(C), len(B)), np.int32)
    for k, p in enumerate(P):
        v = of[k] >= 0; free = np.array([p[0] not in q["tasks"] for q in C]); U[int(exam[k])][v & free] += (p[4][of[k][v & free]] > 0)
    one = same = np.zeros(len(B)); n = np.zeros(len(B)); one = np.zeros(len(B))            # acts that do not look at the marks
    for p in P:
        if len(p[2]) > 2: q = p[4]; u = (q > 0).sum(0) > 2; n += u; one += u & ((q == q.max(0)) | (q == 0)).all(0)
    blind = one / np.maximum(n, 1) > 0.9; say("acts that do not look at the marks, left out", int(blind.sum()), [B[i]["text"][:80] for i in np.flatnonzero(blind)])
    enough_c = np.array([(of[~exam][:, c] >= 0).sum() >= 60 and (of[exam][:, c] >= 0).sum() >= 15 for c in range(len(C))]); enough_b = (np.minimum(U[0], 1)[enough_c].sum(0) >= 10) & ~blind
    say("choices with 60 pictures", int(enough_c.sum()), "acts", int(enough_b.sum())); cc, cb = np.array([q["class"] for q in C]), np.array([q["class"] for q in B])
    by_size = collections.defaultdict(list); [by_size[len(p[1]), len(p[1][0])].append(k) for k, p in enumerate(P)]; place = np.zeros((2, len(C)))          # choices that look at the size of the grid alone: the same cells on another picture of the size
    for v in by_size.values():
        for k, l in zip(v, v[1:]):
            for c in np.flatnonzero((of[k] >= 0) & (of[l] >= 0)): place[:, c] += 1, tuple(tuple(q != -1 for q in e) for e in P[k][2][of[k, c]]) == tuple(tuple(q != -1 for q in e) for e in P[l][2][of[l, c]])
    size_only = place[1] / np.maximum(place[0], 1) > 0.9; enough_c &= ~size_only; say("choices that look at the size of the grid alone, left out", int(size_only.sum()))
    bank_ = BP.practice().bank; ALL = set(bank_.ops); KEEP = [o for o in bank_.ops if o[0] == "keep"]; SEEN = sorted({o[1] for o in KEEP}); FORMS_OF_ACT = {"cut out": lambda s: ("crop", s), "erase": lambda s: ("erase", s), "alone": lambda s: ("crop alone", s), "keep": lambda s: ("keep", s), **{f"paint {v}": (lambda s, v=v: ("paint", s, "self", "over", v)) for v in range(10)}}
    with pool() as p: known_ = p.map(in_the_bank, [("choice", i) for i in np.flatnonzero(enough_c)] + [("act", int(i)) for i in np.flatnonzero(enough_b)], chunksize=1)
    in_bank = {q: str(h[0]) for q, n_, h in known_ if n_ >= 10 and h[1] >= 0.9 * n_}; say("halves the finished run's bank already practises in another form:", {s: sum(k[0] == s for k in in_bank) for s in ("choice", "act")}, [v for k, v in in_bank.items() if k[0] == "act"])
    EVAL = [e for e in j.read_demonstrations(j.EVALUATION)]
    with pool() as p: E = p.map(evaluation, range(len(EVAL)), chunksize=2)
    evals = {k for _, v in E for k in v}; say("evaluation tasks whose demonstrations a joining gives", sum(bool(v) for _, v in E), "joinings never asked", len(evals))
    usable = (U[0] >= 20) & (U[1] >= 4) & enough_c[:, None] & enough_b[None]
    for c, b in evals: usable[c, b] = False
    # what is kept back
    rng = random.Random("kept back v1"); groups = lambda side, ok: sorted({q["class"] for i, q in enumerate(PARTS[side]) if ok[i]}); members = lambda side, k: [q for q in PARTS[side] if q["class"] == k]  # noqa: E731
    shared = lambda side, k: any(len(q["tasks"]) > 1 for q in members(side, k)); ground = {q["class"] for q in C if q["ground"]}; paints = {q["class"] for q in B if q["paints"]}  # noqa: E731
    gc, gb = [k for k in groups("choice", enough_c) if k not in ground], [k for k in groups("act", enough_b) if k not in paints]
    bank_c, bank_b = ({q["class"] for i, q in enumerate(PARTS[s]) if (s, i) in in_bank} for s in ("choice", "act")); gc, gb = [k for k in gc if k not in bank_c], [k for k in gb if k not in bank_b]
    alone = collections.Counter(); seen_ = collections.Counter()                          # how often the marks of a class are no other class's marks on a picture
    for k in np.flatnonzero(exam):
        v = collections.defaultdict(set); [v[int(w)].add(int(cc[c])) for c, w in enumerate(of[k]) if w >= 0 and enough_c[c]]
        for ks_ in v.values(): seen_.update(ks_); alone.update(ks_ if len(ks_) == 1 else ())
    gc = [k for k in gc if alone[k] >= 40 and alone[k] >= 0.25 * seen_[k]]; sc = [k for k in gc if shared("choice", k)]; new_c = set(rng.sample(sc, min(12, len(sc) * 2 // 3))); new_c |= set(rng.sample([k for k in gc if k not in sc], 20 - len(new_c)))
    sb = [k for k in gb if shared("act", k)]; new_b = set(rng.sample(sb, min(4, len(sb) * 2 // 3))); new_b |= set(rng.sample([k for k in gb if k not in sb], 15 - len(new_b))); say("classes of choices that can be told from all others", len(gc), "of them in two ARC tasks", len(sc), "new", len(new_c & set(sc)), "| acts not in the bank, not mere painting", len(gb), "in two ARC tasks", len(sb), "new", len(new_b & set(sb)))
    held = lambda x, y: random.Random(f"held {x} {y} v1").random() < 0.1  # noqa: E731
    H = np.array([[held(x, y) for y in cb] for x in cc]); nc, nb = np.isin(cc, list(new_c)), np.isin(cb, list(new_b)); open_ = usable & ~H & ~nc[:, None] & ~nb[None]
    acts = [k for k in groups("act", enough_b) if k not in new_b and open_[:, cb == k].any()]; rng.shuffle(acts); dose = {}
    for i, k in enumerate(acts):
        partners = sorted({int(x) for x in cc[(open_[:, cb == k] & (U[0][:, cb == k] >= 60)).any(1)]}); dose[k] = (2, 8, 0)[i % 3] if len(partners) >= 8 else 0
        if dose[k]: open_[np.ix_(~np.isin(cc, rng.sample(partners, dose[k])), cb == k)] = False
    dose_of = np.array([dose.get(k, -1) for k in cb]); say("classes: choices", len(gc) + len(ground), "new", len(new_c), "| acts", len(groups("act", enough_b)), "new", len(new_b), "of them shared by ARC tasks", len(new_b & set(sb)), "| joinings usable", int(usable.sum()), "kept back", int((usable & H & ~nc[:, None] & ~nb[None]).sum()), "practised", int(open_.sum()), "acts by partners", dict(collections.Counter(dose.values())), "| partners of an act with all, middle", int(np.median(open_[:, dose_of == 0].sum(0))))
    say("choices practised", int((enough_c & ~nc).sum()), "acts practised", int(open_.any(0).sum()), "| halves in two or more ARC tasks: choices practised", sum(len(q["tasks"]) > 1 for i, q in enumerate(C) if enough_c[i] and not nc[i] and not q["ground"]), "new", sum(len(q["tasks"]) > 1 for i, q in enumerate(C) if enough_c[i] and nc[i]), "acts practised", sum(len(q["tasks"]) > 1 for i, q in enumerate(B) if open_[:, i].any()), "new", sum(len(q["tasks"]) > 1 for i, q in enumerate(B) if nb[i]))
    # answers for training
    many = (of[~exam] >= 0).sum(0); want = {}; practised_c = enough_c & ~nc
    for k in np.flatnonzero(~exam):
        r = random.Random(f"stored {k}"); at = [c for c in np.flatnonzero((of[k] >= 0) & practised_c) if P[k][0] not in C[c]["tasks"]]; s = set()
        if at:
            for c in {r.choices(at, [1 / many[c] for c in at])[0] for _ in range(mp.STORED)}: s |= {(int(of[k, c]), b) for b in np.flatnonzero(open_[c]) if ids[first[k] + of[k, c], b]}
        for c in at: s |= {(int(of[k, c]), b) for b in np.flatnonzero(open_[c] & (dose_of > 0)) if ids[first[k] + of[k, c], b] and random.Random(f"dose {k} {c} {b}").random() < (1 if dose_of[b] == 2 else 0.4)}
        want[k] = [(w, int(b)) for w, b in s if P[k][0] not in B[b]["tasks"]]
    with pool() as p: A = dict(p.imap_unordered(answers, [(int(k), v) for k, v in want.items() if v], chunksize=8))
    unsettled = sum(y is None for v in A.values() for y in v.values()); stored = sum(y is not None for v in A.values() for y in v.values()); say("answers stored", stored, "left out because they depend on the order of a set", unsettled)
    keep = np.flatnonzero(~exam); new = {int(k): i for i, k in enumerate(keep)}; flat = lambda gs: np.concatenate([np.array([14 if v == -1 else v for r in g for v in r], np.uint8) for g in gs])  # noqa: E731
    keys, grids = [], []
    for k in keep:
        for i, y in sorted(A.get(int(k), {}).items()):
            if y is not None: keys.append((new[int(k)], i)); grids.append(y)
    size = lambda gs: np.array([(len(g), len(g[0])) for g in gs], np.uint8)  # noqa: E731
    entry = [(new[int(k)], w, b) for k in keep for w, b in want.get(int(k), []) if A.get(int(k), {}).get(int(ids[first[k] + w, b])) is not None]
    np.savez_compressed(OUT / "parts_table.npz", form="parts-table-v1", picture_task=np.array([task_no[P[k][0]] for k in keep], np.int16), picture_size=size([P[k][1] for k in keep]), pictures=flat([P[k][1] for k in keep]), first=np.cumsum([0] + [len(P[k][2]) for k in keep]),
        marks=flat([w for k in keep for w in P[k][2]]), marks_of=of[keep], answer=np.concatenate([P[k][4] for k in keep]), answer_key=np.array(keys, np.int32), answer_size=size(grids), answers=flat(grids), entry=np.array(entry, np.int32), choice_class=cc, act_class=cb, choice_asked=practised_c, joined=open_,
        part_of_task=np.array([[t in q["tasks"] for t in sorted(task_no)] for q in C]), act_of_task=np.array([[t in q["tasks"] for t in sorted(task_no)] for q in B]))
    say("training table", round((OUT / "parts_table.npz").stat().st_size / 2**20), "MB", "entries", len(entry))
    # the test: exam pictures only
    TASKS = sorted(t for t in {c["task"] for c in j.MAKER.cuts} if j.MAKER.split[t] == "known"); p0 = BP.practice(); OPS = [p0.bank.ops[i] for k in BP.KINDS for i in p0.members[k]]
    ep = np.flatnonzero(exam); where = lambda c, b: [int(k) for k in ep if of[k, c] >= 0 and ids[first[k] + of[k, c], b] and P[k][0] not in C[c]["tasks"] and P[k][0] not in B[b]["tasks"]]  # noqa: E731
    full = dose_of == 0; G = {"practised": open_ & full[None], "never met": usable & H & ~nc[:, None] & full[None], "never met, act with 8 partners": usable & H & ~nc[:, None] & (dose_of == 8)[None], "never met, act with 2 partners": usable & H & ~nc[:, None] & (dose_of == 2)[None],
         "new act": usable & ~nc[:, None] & nb[None], "new choice": usable & nc[:, None] & (full & open_.any(0))[None]}
    asked = {}
    for g, M in G.items():
        r = random.Random(f"test {g} v1"); byb = collections.defaultdict(list); [byb[cb[b]].append((int(c), int(b))) for c, b in np.argwhere(M)]; s = []
        while len(s) < 160 and any(byb.values()):                                            # spread over the classes of acts
            for k in sorted(byb):
                if byb[k] and len(s) < 160: s.append(byb[k].pop(r.randrange(len(byb[k]))))
        asked[g] = s
    jobs = [(c, b, w[:8]) for s in asked.values() for c, b in s if len(w := where(c, b)) >= 4]
    with pool() as p: S = p.map(same_as, jobs, chunksize=1)
    known = {k: (w, o) for k, w, o in S if w or o}; say("test joinings looked at", len(jobs), "that are a whole training task", sum(bool(w) for _, w, _ in S), "or a practised operation of the bank", sum(bool(o) for *_, o in S), "left out")
    met = open_ | False; Q, told = [], {}
    full_ids = lambda k: np.where(of[k][:, None] >= 0, ids[first[k] + np.maximum(of[k], 0)], 0)  # noqa: E731
    for g, s in asked.items():
        r = random.Random(f"questions {g} v1"); got = []; why = collections.Counter()
        s = [(c, b, where(c, b)) for c, b in s if (c, b) not in known or g == "practised"]; s = [q for q in s if len(q[2]) >= 4]
        for turn in range(40):
            for c, b, w in s:
                if len(got) == MOST_EXAM: break
                ks = r.sample(w, 4); T = [full_ids(k) for k in ks]; goal = [int(t[c, b]) for t in T]
                fits = np.logical_and.reduce([t == v for t, v in zip(T, goal)])                # joinings that give all four pairs
                if g != "practised" and (fits & met).any(): why["a practised joining gives the same four pairs"] += 1; continue
                other = np.logical_and.reduce([t == v for t, v in zip(T[1:], goal[1:])]) & (T[0] != goal[0]) & (T[0] > 0)      # another answer that the three shown pairs allow
                cs = [int(k) for k in ep if of[k, c] >= 0 and k not in ks and P[k][0] not in C[c]["tasks"]]; bs = [(int(k), int(c2)) for c2 in np.flatnonzero(open_[:, b] if not nb[b] else usable[:, b] & ~nc) if cc[c2] != cc[c] for k in r.sample(list(ep), 60) if of[k, c2] >= 0 and k not in ks and ids[first[k] + of[k, c2], b] and P[k][0] not in B[b]["tasks"]][:400]
                if len(cs) < 3 or len(bs) < 3: why["too few pictures"] += 1; continue
                shown_c = r.sample(cs, 3); shown_b = r.sample(bs, 3); x = ks[0]
                rc = np.logical_and.reduce([of[k] == of[k, c] for k in shown_c]); rb = np.logical_and.reduce([ids[first[k] + of[k, c2]] == ids[first[k] + of[k, c2], b] for k, c2 in shown_b])
                ok_c = bool((of[x][rc & (of[x] >= 0)] == of[x, c]).all()); ok_b = bool(((q := ids[first[x] + of[x, c]][rb]) [q > 0] == goal[0]).all())
                wrong = [int(q) for q in np.flatnonzero(open_[:, b] | usable[:, b]) if of[x, q] >= 0 and of[x, q] != of[x, c] and T[0][q, b] not in (0, goal[0]) and practised_c[q]]; wrong_b = [int(q) for q in np.flatnonzero(open_.any(0)) if T[0][c, q] not in (0, goal[0])]
                if not wrong or not wrong_b: why["no wrong part to compare with"] += 1; continue
                wc, wb = r.choice(wrong), r.choice(wrong_b); wk = [int(k) for k in ep if of[k, wc] >= 0 and k != x]; wt = [(int(k), int(c2)) for c2 in np.flatnonzero(open_[:, wb]) for k in r.sample(list(ep), 40) if of[k, c2] >= 0 and k != x and ids[first[k] + of[k, c2], wb]][:200]
                if len(wk) < 3 or len(wt) < 3: why["too few pictures"] += 1; continue
                u = r.choice(np.argwhere(open_ & full[None] & (cc != cc[c])[:, None] & (cb != cb[b])[None])); un = [k for k in where(*u) if k not in ks]
                if not un: continue
                un0, wrong_shown = r.choice(un), r.sample(wt, 3)
                practised_marks = {int(v) for q, v in enumerate(of[x]) if practised_c[q] and v >= 0}
                if g == "new choice" and int(of[x, c]) in practised_marks: why["a practised choice marks the same cells"] += 1; continue
                if any(not settled(k, c2, b2) for k, c2, b2 in [*((k, c, b) for k in ks), *((k, c2, b) for k, c2 in shown_b), *((k, c2, wb) for k, c2 in wrong_shown), (un0, int(u[0]), int(u[1]))]): why["depends on the order of a set"] += 1; continue
                got.append(dict(group=g, choice=c, act=b, classes=[int(cc[c]), int(cb[b])], own=ks[1:], asked=x, choice_shown=shown_c, act_shown=shown_b, wrong_choice=wc, wrong_choice_shown=r.sample(wk, 3), wrong_act=wb, wrong_act_shown=wrong_shown, unrelated=[int(u[0]), int(u[1]), un0], choice_settled=ok_c, act_settled=ok_b, own_settled=not other.any(), marks_of_a_practised_choice=int(of[x, c]) in practised_marks, act_only_paints=bool(B[b]["paints"]),
                    no_other_marks=[len({int(of[k, q]) for q in np.flatnonzero((t == v).any(1))}) == 1 for k, t, v in zip(ks[1:], T[1:], goal[1:])], no_other_choice=[int((ids[first[k]:first[k + 1], b] == ids[first[k] + of[k, c], b]).sum()) == 1 for k in ks[1:]]))
        Q += got; told[g] = (len(got), len({(q["choice"], q["act"]) for q in got}), dict(why)); say(g, "questions", len(got), "joinings", told[g][1], "| settled by what is shown: choice", sum(q["choice_settled"] for q in got), "act", sum(q["act_settled"] for q in got), "own pairs", sum(q["own_settled"] for q in got), "| asked marks also a practised choice's", sum(q["marks_of_a_practised_choice"] for q in got), "| left out", dict(why))
    use = sorted({k for q in Q for k in (*q["own"], q["asked"], *q["choice_shown"], *q["wrong_choice_shown"], q["unrelated"][2], *(k for k, _ in q["act_shown"]), *(k for k, _ in q["wrong_act_shown"]))})
    grid = lambda g: ["".join("." if v == -1 else str(v) for v in r) for r in g]  # noqa: E731
    def triple(k, c, b): x, w = P[k][1], P[k][2][of[k, c]]; y = act(B[b], x, w, 0.5); return [grid(x), grid(w), grid(y)]
    for q in Q:
        c, b = q["choice"], q["act"]; q["triples"] = dict(own=[triple(k, c, b) for k in q["own"]], asked=triple(q["asked"], c, b), act=[triple(k, c2, b) for k, c2 in q["act_shown"]], unrelated=triple(q["unrelated"][2], *q["unrelated"][:2]), wrong_act=[triple(k, c2, q["wrong_act"]) for k, c2 in q["wrong_act_shown"]]); q["marks"] = dict(choice=[[grid(P[k][1]), grid(P[k][2][of[k, c]])] for k in q["choice_shown"]], wrong_choice=[[grid(P[k][1]), grid(P[k][2][of[k, q["wrong_choice"]]])] for k in q["wrong_choice_shown"]], wrong_choice_on_asked=grid(P[q["asked"]][2][of[q["asked"], q["wrong_choice"]]]))
    for (s, i), v in in_bank.items(): PARTS[s][i]["in the bank as"] = v
    for i in np.flatnonzero(size_only): PARTS["choice"][i]["size only"] = True
    json.dump(dict(form="parts-test-v1", questions=Q, counts=told, parts={s: [{k: v for k, v in q.items()} for q in PARTS[s]] for s in PARTS}, new_choices=sorted(map(int, new_c)), new_acts=sorted(map(int, new_b)), partners={int(k): v for k, v in dose.items()}, held=[[int(c), int(b)] for c, b in np.argwhere(usable & H)], same_as_known={f"{c} {b}": v for (c, b), v in known.items()}), open(OUT / "parts_test.json", "w"))
    say("test", len(Q), "questions,", round((OUT / "parts_test.json").stat().st_size / 2**20, 1), "MB")
