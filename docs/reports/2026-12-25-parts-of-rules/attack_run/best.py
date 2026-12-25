"""What could a perfect reader reach?  It knows every choice (103 that only choose, all 8 turned forms) and every act (123, all 8 turned forms) and which joinings are used, sees exactly what the design shows, and answers with the likeliest grid.
between: ONE pair (picture, answer) of a rule -> its marks        choice: 1, 2 or 3 pairs picture -> marks, asked on a new picture        act: 1, 2 or 3 triples, asked on a new picture with true marks
Pictures of at most 150 cells from programs that hold neither half. No ARC evaluation task.  best.py <processes> <questions>"""
import sys, pickle, random, collections, time
sys.dont_write_bytecode = True; sys.path[:0] = ["/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/design", "."]
from multiprocessing import Pool
import joined_tasks as j, matrix as m, across as a
from cuts_read import D
from orbits import turn, back
def picture(rng, hold):
    while True:
        t = rng.choice(TASKS)
        if t in hold: continue
        I = j.MAKER.inputs; x = I.grid(t, rng.randrange(I.many(t)))
        if 9 <= len(x) * len(x[0]) <= 150 and min(len(x), len(x[0])) > 2: return x
def marks(f, x, w=0):
    L = j.MAKER.language
    try: d = m.drawing(f["kind"], turn(x, w), j.run(L.part(f["task"], f["value"]), turn(x, w), seconds=0.15))
    except Exception: return None
    return None if d is None else back(d, w)
def good(x, d): return d is not None and d != x and len(d) == len(x) and any(q != -1 for r in d for q in r)
def does(b, x, d, w=0):
    try: y = a.act(j.MAKER.language, b, turn(x, w), turn(d, w), 0.15)
    except Exception: return None
    return back(y, w) if j.legal(y) else None
def best(votes): n = sum(votes.values()); return max(votes.values()) / n if n else None
def between(i):
    rng = random.Random(f"between {i}"); f, b = rng.choice(JOIN); F, B = FR[f], AC[b]; hold = {F["task"], B["task"]}
    for _ in range(60):
        x = picture(rng, hold); d = marks(F, x)
        if not good(x, d): continue
        y = does(B, x, d)
        if y is not None and y != x and y != d: break
    else: return None
    W = {c: marks(FR[c], x) for c in FR}; same = collections.defaultdict(list); [same[q].append(c) for c, q in W.items() if good(x, q)]
    fit = collections.Counter(); one_c = one_b = False
    for q, cs in same.items():
        for k in AC:
            if does(AC[k], x, q) == y:
                n = sum((c, k) in SET for c in cs); fit[q] += n
                if k == b and q != d: one_c = True
                if q == d and k != b and n: one_b = True
    top = max(fit.values()); return dict(marks=len([v for v in fit.values() if v]), best=top / sum(fit.values()), truth=fit[d] / sum(fit.values()), rival_choice=one_c, rival_act=one_b, cells=len(x) * len(x[0]))
def alone(a_):
    what, many, i = a_; rng = random.Random(f"{what} {many} {i}"); f, b = rng.choice(JOIN); F, B = FR[f], AC[b]; P = []
    for _ in range(200):
        c = f if what == "choice" else rng.choice(OF[b]); x = picture(rng, {F["task"], B["task"]}); d = marks(FR[c], x)
        if not good(x, d): continue
        y = does(B, x, d) if what == "act" else d
        if y is None or what == "act" and (y == x or y == d): continue
        P.append((x, d, y))
        if len(P) == many + 1: break
    if len(P) < many + 1: return None
    shown, (x, d, y) = P[:-1], P[-1]; votes = collections.Counter()
    for k in (FR if what == "choice" else AC):                                   # every part once, its turned forms share its weight
        fits = []
        for w in range(8):
            if all((marks(FR[k], p, w) if what == "choice" else does(AC[k], p, q, w)) == z for p, q, z in shown): fits.append(marks(FR[k], x, w) if what == "choice" else does(AC[k], x, d, w))
        for z in fits: votes[z] += 1 / 8
    return best(votes), votes[y] / sum(votes.values())
if __name__ == "__main__":
    t0 = time.time(); K = pickle.load(open(D / "matrix.pkl", "rb")); A = pickle.load(open(D / "across.pkl", "rb")); P = pickle.load(open(D / "pure.pkl", "rb")); JOIN = [tuple(k) for k in P["joinings"]]; SET = set(JOIN)
    FR = {f["front"]: f for f in K["fronts"] if f["front"] in P["good"]}; used = {k[1] for k in JOIN}; AC = {b["back"]: b for b in A["acts"] if b["back"] in used}; OF = collections.defaultdict(list); [OF[k[1]].append(k[0]) for k in JOIN]
    j.start(D, j.RE_ARC, None); TASKS = sorted(t for t in {c["task"] for c in j.MAKER.cuts} if j.MAKER.split[t] == "known"); N = int(sys.argv[2]); mean = lambda v: round(100 * sum(v) / len(v), 1)
    with Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, None)) as p:
        for what in ("choice", "act"):
            for many in (1, 2, 3):
                R = [r for r in p.imap_unordered(alone, [(what, many, i) for i in range(N)], chunksize=2) if r]; print(what, "shown", many, "questions", len(R), "| a perfect reader is right in", mean([r[0] for r in R]), "% | one answer possible in", mean([r[1] > .9999 for r in R]), "%", round(time.time() - t0), "s", flush=True)
        R = [r for r in p.imap_unordered(between, range(N), chunksize=1) if r]; pickle.dump(R, open("out/between.pkl", "wb"))
    say = lambda name, q: print("between,", name, len(q), "| a perfect reader is right in", mean([r["best"] for r in q]), "% | one marking possible in", mean([r["marks"] == 1 for r in q]), "%")
    say("all pairs", R); say("pairs where no other choice with the same act fits", [r for r in R if not r["rival_choice"]]); say("pairs where neither another choice nor another act fits", [r for r in R if not r["rival_choice"] and not r["rival_act"]]); print(round(time.time() - t0), "s")
