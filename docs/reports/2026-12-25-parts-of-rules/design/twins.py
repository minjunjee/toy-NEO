"""Kept-back joinings of a drawn choice and an act: does a PRACTISED joining give the same answer on every one of up to 12 grids (a twin)? And acts that paint one fixed colour: how many (act, colour) pairs a colour change per question can make.
twins.py <processes> <many>"""
import collections, pickle, random, sys, time
from multiprocessing import Pool
import joined_tasks as j, matrix as m, across as a
from cuts_read import D
held = lambda f, b: random.Random(f"{f} {b} steps v1").random() < 0.1
def job(k):
    M = j.MAKER; L = M.language; f, b = FR[k[0]], AC[k[1]]; hold = {f["task"], b["task"]}; rng = random.Random(str(k)); rows = []
    for t in rng.sample([t for t in TASKS if t not in hold], 12) + sorted(hold):
        for i, x in m.grids_of(t, f"twin {k}", 6)[:6]:
            w = m.drawing(f["kind"], x, j.run(L.part(f["task"], f["value"]), x, seconds=0.25))
            if w is None or w == x or all(q == -1 for r in w for q in r): continue
            y = a.act(L, b, x, w)
            if j.legal(y) and y != x and y != w: rows.append((x, y))
        if len(rows) >= 12: break
    if len(rows) < 6: return k, None, 0
    rows = rows[:12]; left = None; one = 0
    for n, (x, y) in enumerate(rows):
        D_ = collections.defaultdict(list)
        for c in FR.values() if left is None else {q[0]: FR[q[0]] for q in left}.values(): D_[m.drawing(c["kind"], x, j.run(L.part(c["task"], c["value"]), x, seconds=0.1))].append(c["front"])
        now = set()
        for w, cs in D_.items():
            if w is None: continue
            for q in (AC if left is None else {z[1] for z in left if z[0] in cs}):
                if a.act(L, AC[q], x, w, 0.1) == y: now |= {(c, q) for c in cs if left is None or (c, q) in left}
        left = now - {k}
        if n == 0: one = len(left)
        if not left: break
    return k, sorted(q for q in left if not held(*q)) , one
if __name__ == "__main__":
    t0 = time.time(); K = pickle.load(open(D / "matrix.pkl", "rb")); A = pickle.load(open(D / "across.pkl", "rb")); FR = {f["front"]: f for f in K["fronts"] if f["kind"] != "grid"}; AC = {b["back"]: b for b in A["acts"]}
    j.start(D, j.RE_ARC, None); TASKS = sorted(t for t in {c["task"] for c in j.MAKER.cuts} if j.MAKER.split[t] == "known"); a.K = K; a.PROBE = a.probes(120)
    ok = [(r[0], r[1]) for r in A["results"] if r[2]["own inputs"] or r[2]["inputs of others"]]; back = [k for k in ok if held(*k)]; pick = random.Random(1).sample(back, int(sys.argv[2]))
    with Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, None)) as p: R = p.map(job, pick, chunksize=2)
    R = [r for r in R if r[1] is not None]; tw = [r for r in R if r[1]]; print("usable", len(ok), "kept back", len(back), "looked at", len(R), "with a practised twin on 6 to 12 grids", len(tw), "median other rules that fit the first grid", sorted(r[2] for r in R)[len(R) // 2], tw[:6], round(time.time() - t0), "s")
    fixed = {}
    for q, b in AC.items():
        new = [set(c for r in y for c in r) - set(c for r in x for c in r) for x, w in a.PROBE if j.legal(y := a.act(j.MAKER.language, b, x, w))]; new = [n for n in new if n]
        if len(new) >= 5 and len(set.intersection(*new)) == 1 and max(map(len, new)) == 1: fixed[q] = set.intersection(*new)
    print("acts that bring exactly one fixed colour", len(fixed), "of", len(AC), collections.Counter(next(iter(v)) for v in fixed.values()))
