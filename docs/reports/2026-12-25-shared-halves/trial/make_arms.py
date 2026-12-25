"""make_arms.py made <processes>      CPU only. Chooses the halves of the arms, what is kept back, and writes made/train.npz (pictures the training may use) and made/exam.npz (pictures never trained on), both in the form of parts_table.npz.
Everything goes by CLASS: halves that do the same up to a turn or an exchange of two colours are one, because every question is turned and recoloured."""
import collections, hashlib, json, pickle, random, sys, time
sys.dont_write_bytecode = True; sys.path.insert(0, "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/plan")
import numpy as np
import make_lists as ml, make_parts as mp
from make_parts import OUT, a, act, j, pool, say
def linear_sum_assignment(a):
    """the cheapest matching of rows to different columns (Hungarian method; no more rows than columns)"""
    n, m = a.shape; u, v, p, way = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0; least, used = [1e18] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True; i0, delta, j1 = p[j0], 1e18, 0
            for q in range(1, m + 1):
                if used[q]: continue
                cur = a[i0 - 1, q - 1] - u[i0] - v[q]
                if cur < least[q]: least[q], way[q] = cur, j0
                if least[q] < delta: delta, j1 = least[q], q
            for q in range(m + 1):
                if used[q]: u[p[q]] += delta; v[q] -= delta
                else: least[q] -= delta
            j0 = j1
            if p[j0] == 0: break
        while j0: p[j0] = p[way[j0]]; j0 = way[j0]
    col = [0] * n
    for q in range(1, m + 1):
        if p[q]: col[p[q] - 1] = q - 1
    return list(range(n)), col
if __name__ == "__main__":
    j.start(mp.D, j.RE_ARC, None); PARTS = ml.PARTS = mp.PARTS = pickle.load(open(OUT / "parts.pkl", "rb")); P = ml.P = pickle.load(open(OUT / "table.pkl", "rb")); C, B = PARTS["choice"], PARTS["act"]
    T = json.load(open("../parts/plan/made/parts_test.json"))["parts"]                                      # the same halves with two notes: already practised by the bank in another form, looks at the size of the grid alone
    old = np.load("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_parts/src/parts_table.npz"); done = {"choice": old["choice_asked"], "act": old["joined"].any(0)}
    first, of, ids = ml.rows(P); exam = np.array([random.Random(f"exam {hashlib.md5(repr(p[1]).encode()).hexdigest()}").random() < 0.2 for p in P])
    cc, cb = np.array([q["class"] for q in C]), np.array([q["class"] for q in B]); classes = {"choice": cc, "act": cb}
    users = {s: collections.defaultdict(set) for s in PARTS}; [users[s][int(classes[s][i])].update(q["tasks"]) for s in PARTS for i, q in enumerate(PARTS[s])]
    A, BB, table = {}, {}, {}
    for s in PARTS:
        A[s] = [i for i, q in enumerate(PARTS[s]) if len(q["tasks"]) > 1 and not T[s][i].get("size only")]
        about = lambda k, m: dict(cls=int(k), halves=[int(i) for i in m], lines=float(np.mean([PARTS[s][i]["lines"] for i in m])), kind=collections.Counter(PARTS[s][i]["kind"] for i in m).most_common(1)[0][0], paints=any(PARTS[s][i].get("paints") for i in m), bank=any("in the bank as" in T[s][i] for i in m), ground=any(PARTS[s][i].get("ground") for i in m), tasks=len(users[s][int(k)]))  # noqa: E731
        ka = [about(k, [i for i in A[s] if classes[s][i] == k]) for k in sorted({int(classes[s][i]) for i in A[s]})]
        kb = [about(k, np.flatnonzero((classes[s] == k) & done[s])) for k in sorted({int(classes[s][i]) for i in np.flatnonzero(done[s])}) if len(users[s][k]) == 1]
        kb = [q for q in kb if not any(T[s][i].get("size only") for i in q["halves"])]
        if s == "act": kb = [q for q in kb if q["cls"] != 101]                                             # the same as act 28 but for its colour, which the test for twins missed; both in B would make one act count twice
        cost = np.array([[3 * (x["kind"] != y["kind"]) + 20 * (x["paints"] != y["paints"]) + 4 * (x["bank"] != y["bank"]) + abs(x["lines"] - y["lines"]) + 1e-3 * random.Random(f"{x['cls']} {y['cls']}").random() for y in kb] for x in ka])
        r, c = linear_sum_assignment(cost); BB[s] = sorted(i for q in c for i in kb[q]["halves"]); table[s] = [(ka[x], kb[y]) for x, y in zip(r, c)]
        for name, v in (("A", ka), ("B", [kb[y] for y in c]), ("one-task classes to choose from", kb)): say(s, name, "classes", len(v), "halves", sum(len(q["halves"]) for q in v), "lines mean", round(np.mean([q["lines"] for q in v]), 2), "median", np.median([q["lines"] for q in v]), "kinds", dict(collections.Counter(q["kind"] for q in v)), "only paint", sum(q["paints"] for q in v), "in the bank in another form", sum(q["bank"] for q in v))
    # which joinings can be used
    U = np.zeros((2, len(C), len(B)), np.int32)
    for k, p in enumerate(P):
        v = of[k] >= 0; free = np.array([p[0] not in q["tasks"] for q in C]) & v; U[int(exam[k])][free] += p[4][of[k][free]] > 0
    ml.EVAL = [e for e in j.read_demonstrations(j.EVALUATION)]                                          # demonstrations only
    with pool() as p: E = p.map(ml.evaluation, range(len(ml.EVAL)), chunksize=2)
    evals = {k for _, v in E for k in v}; say("evaluation tasks whose demonstrations a joining gives", sum(bool(v) for _, v in E), "joinings never asked", len(evals))
    use_c = done["choice"].copy(); use_c[A["choice"]] = True; use_b = done["act"].copy(); use_b[A["act"]] = True
    usable = (U[0] >= 20) & (U[1] >= 4) & use_c[:, None] & use_b[None]
    for c, b in evals: usable[c, b] = False
    held = np.array([[random.Random(f"shared {x} {y} v1").random() < 0.2 for y in cb] for x in cc]); open_ = usable & ~held
    arm = {"A": (np.isin(np.arange(len(C)), A["choice"]), np.isin(np.arange(len(B)), A["act"])), "B": (np.isin(np.arange(len(C)), BB["choice"]), np.isin(np.arange(len(B)), BB["act"])), "C": (use_c, use_b)}
    for n, (x, y) in arm.items(): q = usable & x[:, None] & y[None]; pairs = lambda M: len({(int(cc[c]), int(cb[b])) for c, b in np.argwhere(M)}); say("arm", n, "choices", int(x.sum()), "in classes", len(set(cc[x])), "acts", int(y.sum()), "in classes", len(set(cb[y])), "joinings practised", int((q & ~held).sum()), "kept back", int((q & held).sum()), "in class pairs", pairs(q & ~held), pairs(q & held))
    # answers. exam: every joining inside A and inside B; training: a sample of choices on each picture, each with all acts of its arm
    many = np.maximum((of >= 0).sum(0), 1); want = {}
    for k in range(len(P)):
        r = random.Random(f"stored shared {k}"); s = set(); mine = lambda side: [c for c in np.flatnonzero((of[k] >= 0) & arm[side][0]) if P[k][0] not in C[c]["tasks"]]  # noqa: E731
        for side in "AB":
            at = mine(side); cs = set(at) if exam[k] else {r.choices(at, [1 / many[c] for c in at])[0] for _ in range(10)} if at else ()
            s |= {(int(of[k, c]), int(b)) for c in cs for b in np.flatnonzero(usable[c] & arm[side][1] & (True if exam[k] else ~held[c])) if ids[first[k] + of[k, c], b]}
        at = mine("C"); cs = {r.choices(at, [1 / many[c] for c in at])[0] for _ in range(4)} if at else ()
        s |= {(int(of[k, c]), int(b)) for c in cs for b in np.flatnonzero(open_[c]) if ids[first[k] + of[k, c], b]}
        want[k] = [(w, b) for w, b in s if P[k][0] not in B[b]["tasks"]]
    say("answers wanted", sum(map(len, want.values())))
    with pool() as p: ANS = dict(p.imap_unordered(ml.answers, [(k, v) for k, v in want.items() if v], chunksize=8))
    say("stored", sum(y is not None for v in ANS.values() for y in v.values()), "left out because they depend on the order of a set", sum(y is None for v in ANS.values() for y in v.values()))
    task_no = {t: i for i, t in enumerate(sorted({p[0] for p in P}))}; size = lambda gs: np.array([(len(g), len(g[0])) for g in gs], np.uint8); flat = lambda gs: np.concatenate([np.array([14 if v == -1 else v for r in g for v in r], np.uint8) for g in gs])  # noqa: E731
    for name, keep in (("train", np.flatnonzero(~exam)), ("exam", np.flatnonzero(exam))):
        new = {int(k): i for i, k in enumerate(keep)}; keys, grids = [], []
        for k in keep:
            for i, y in sorted(ANS.get(int(k), {}).items()):
                if y is not None: keys.append((new[int(k)], i)); grids.append(y)
        entry = [(new[int(k)], w, b) for k in keep for w, b in want[int(k)] if ANS.get(int(k), {}).get(int(ids[first[k] + w, b])) is not None]
        np.savez(OUT / f"{name}.npz", picture_task=np.array([task_no[P[k][0]] for k in keep], np.int16), picture_size=size([P[k][1] for k in keep]), pictures=flat([P[k][1] for k in keep]), first=np.cumsum([0] + [len(P[k][2]) for k in keep]), marks=flat([w for k in keep for w in P[k][2]]), marks_of=of[keep],
            answer=np.concatenate([P[k][4] for k in keep]), answer_key=np.array(keys, np.int32), answer_size=size(grids), answers=flat(grids), entry=np.array(entry, np.int32), choice_class=cc, act_class=cb, choice_asked=use_c, joined=open_, held=usable & held, usable=usable,
            part_of_task=np.array([[t in q["tasks"] for t in sorted(task_no)] for q in C]), act_of_task=np.array([[t in q["tasks"] for t in sorted(task_no)] for q in B]), **{f"{n}_choice": x for n, (x, _) in arm.items()}, **{f"{n}_act": y for n, (_, y) in arm.items()})
        say(name, "pictures", len(keep), "answers", len(keys), "entries", len(entry), round((OUT / f"{name}.npz").stat().st_size / 2**20), "MB")
    json.dump(dict(match=table, A={s: list(map(int, v)) for s, v in A.items()}, B={s: list(map(int, v)) for s, v in BB.items()}, tasks=sorted(task_no), parts={s: [{k: v for k, v in q.items()} for q in T[s]] for s in T}), open(OUT / "arms.json", "w"))
    for s in table:
        for x, y in table[s]: print(s, x["cls"], x["kind"], x["lines"], "bank" if x["bank"] else "", "paints" if x["paints"] else "", "tasks", x["tasks"], "|", PARTS[s][x["halves"][0]]["text"].strip().replace("\n", " ; ")[:90], " <-> ", y["cls"], y["kind"], y["lines"], "bank" if y["bank"] else "", "paints" if y["paints"] else "", "|", PARTS[s][y["halves"][0]]["text"].strip().replace("\n", " ; ")[:110])
