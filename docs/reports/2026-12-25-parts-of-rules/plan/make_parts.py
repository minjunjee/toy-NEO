"""make_parts.py <out folder> <processes>     The material of the added questions (PLAN.md): choices, acts, pictures, marks, answers, and what is kept back. CPU only.
 A parts     every first half (choice) and second half (act) of at most 8 lines of the 380 known training tasks' programs that is enough as written down, one of each that does the same
             (design/natural.py, design/pure.py); classes: halves that do the same up to a turn or an exchange of two colours are one class (attack_meaning/view_twins.py)
 B table     PICTURES RE-ARC inputs of at most 150 cells; on each the marks of every choice and, on every different marking, what every act answers, as a number (0: nothing usable)
 C lists     kept back by class: joinings, new choices, new acts; partners of the acts (2, 8, all); joinings that are an evaluation task's (demonstrations only), a whole training task's or a bank operation's
 D answers   the grids themselves for a part of the table, only answers that do not depend on the order in which sets are walked
Hand-written programs are used to make practice and to count; no name or number of a part reaches the model."""
import collections, hashlib, itertools, json, pickle, random, re, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.dont_write_bytecode = True; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "design"), "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src"]
import numpy as np
import joined_tasks as j, matrix as m, across as a, pure as pu
from cuts_read import D
OUT, N = Path(sys.argv[1]), int(sys.argv[2]); CELLS, PICTURES, LINES, STORED = 150, 12000, 8, 4
T0 = time.time(); say = lambda *q: print(*q, f"[{time.time() - T0:.0f} s]", flush=True)  # noqa: E731
def pool(): return Pool(N, j.start, (D, j.RE_ARC, None))
def turn(g, w):
    if w & 4: g = tuple(zip(*g))
    for _ in range(w & 3): g = tuple(zip(*g[::-1]))
    return tuple(tuple(r) for r in g)
def back(g, w):
    for _ in range((4 - (w & 3)) % 4): g = tuple(zip(*g[::-1]))
    if w & 4: g = tuple(zip(*g))
    return tuple(tuple(r) for r in g)
def swap(g, s): return g if s is None else tuple(tuple(s[1] if c == s[0] else s[0] if c == s[1] else c for c in r) for r in g)
SWAPS = [None] + list(itertools.combinations(range(10), 2))
def choose(p, x, sec=0.15):
    try: w = m.drawing(p["kind"], x, j.run(j.MAKER.language.part(p["task"], p["value"]), x, seconds=sec))
    except Exception: return None
    if w is None or w == x or len(w) != len(x) or any(len(r) != len(s) for r, s in zip(w, x)) or all(q == -1 for r in w for q in r): return None
    return w if all(q in (-1, p_) for r, s in zip(w, x) for q, p_ in zip(r, s)) else None
def act(p, x, w, sec=0.15, language=None):
    L = language or j.MAKER.language
    try: y = j.run(L.part(p["task"], "RETURN", (p["value"],)), x, a.value(p["kind"], w), seconds=sec)
    except Exception: return None
    return y if j.legal(y) and len(y) * len(y[0]) <= CELLS and y != x and y != w else None

def looks(q):                                                                              # a part seen through 8 turns x one exchange of colours, on the probes
    side, i, s = q; p = PARTS[side][i]; res = []
    for w in range(8):
        out = []
        for x, d in PROBE:
            vx, vd = turn(swap(x, s), w), turn(swap(d, s), w); o = choose(p, vx) if side == "choice" else act(p, vx, vd); out.append(None if o is None else swap(back(o, w), s))
        res.append(None if sum(o is not None for o in out) < 15 else hashlib.md5(repr(out).encode()).hexdigest())
    return side, i, s, res
def classes(names, of):
    root = {n: n for n in names}
    def find(n):
        while root[n] != n: n = root[n]
        return n
    plain = collections.defaultdict(list); [plain[of[n][None, 0]].append(n) for n in names if of[n][None, 0]]
    for n in names:
        for k in of[n].values():
            for q in plain.get(k, ()) if k else (): root[find(n)] = find(q)
    return {n: find(n) for n in names}

def parts():
    global PARTS, PROBE
    R = pickle.load(open(D / "natural.pkl", "rb")); known = lambda t: j.MAKER.split[t] == "known"; kind = {(c["task"], c["value"]): c for c in j.MAKER.cuts}; L = j.MAKER.language  # noqa: E731
    R = [r for r in R if r[2] == "choice"]; count = lambda r, *w: sum(bool(l.strip()) for l in L.text(r[0], *w).split("\n"))  # noqa: E731
    with pool() as p: Q = p.map(pu.pure, [kind[r[0], r[1]] for r in R], chunksize=8)
    R = [r for r, q in zip(R, Q) if q[2] > 0 and q[2] == q[3]]; F, B = collections.defaultdict(list), collections.defaultdict(list)
    for r in R:
        if r[3] is not None: F[r[3]].append((count(r, r[1]), r[0], r[1]))
        if r[4] is not None: B[r[4]].append((count(r, "RETURN", (r[1],)), r[0], r[1]))
    PARTS = {}
    for side, G in (("choice", F), ("act", B)):
        G = {k: sorted(v) for k, v in G.items()}; v = []
        for k, q in sorted(G.items(), key=lambda kv: kv[1][0][1:]):
            mine = [t for t in q if t[0] <= LINES and known(t[1])]
            if mine: n, task, value = mine[0]; v.append(dict(task=task, value=value, kind=kind[task, value]["kind"], lines=n, tasks=sorted({t[1] for t in q}), text=L.text(task, value) if side == "choice" else L.text(task, "RETURN", (value,))))
        PARTS[side] = v
    ground = lambda x: (lambda c: tuple(tuple(v if v != c else -1 for v in r) for r in x))(collections.Counter(v for r in x for v in r).most_common(1)[0][0])  # noqa: E731
    say("parts", {k: len(v) for k, v in PARTS.items()}, "in two or more ARC tasks", {k: sum(len(p["tasks"]) > 1 for p in v) for k, v in PARTS.items()})
    a.K = pickle.load(open(D / "matrix.pkl", "rb")); PROBE = [p for p in a.probes(150) if len(p[0]) * len(p[0][0]) <= CELLS][:60]
    with pool() as p: S = p.map(looks, [(side, i, s) for side in PARTS for i in range(len(PARTS[side])) for s in SWAPS], chunksize=4)
    of = {side: collections.defaultdict(dict) for side in PARTS}
    for side, i, s, res in S:
        for w, k in enumerate(res): of[side][i][s, w] = k
    for side in PARTS:
        c = classes(range(len(PARTS[side])), of[side])
        for i, q in enumerate(PARTS[side]): q["class"] = c[i]
        say(side, "classes up to a turn or an exchange of colours", len(set(c.values())), "of", len(c), "largest", collections.Counter(c.values()).most_common(3))
    for q in PARTS["choice"]:                                                               # 'everything that is not ground'
        got = [(choose(q, x), ground(x)) for x, _ in PROBE]; q["ground"] = sum(w == g for w, g in got) >= 0.9 * max(1, sum(w is not None for w, _ in got))
    for q in PARTS["act"]:                                                                  # only paints the marked cells in one colour
        n = one = 0
        for x, d in PROBE:
            y = act(q, x, d)
            if y is None: continue
            n += 1; ch = [(w, b) for r, s, t in zip(x, d, y) for p_, w, b in zip(r, s, t) if p_ != b] if len(x) == len(y) and len(x[0]) == len(y[0]) else []; one += bool(ch) and all(w != -1 for w, _ in ch) and len({b for _, b in ch}) == 1
        q["paints"] = n > 0 and one >= 0.9 * n
    say("choices that are everything not ground", sum(q["ground"] for q in PARTS["choice"]), "acts that only paint the marked cells", sum(q["paints"] for q in PARTS["act"]))

def picture(q):
    task, i = q; x = j.MAKER.inputs.grid(task, i); marks, of = {}, np.full(len(PARTS["choice"]), -1, np.int16)
    for c, p in enumerate(PARTS["choice"]):
        w = choose(p, x)
        if w is not None: of[c] = marks.setdefault(w, len(marks))
    names, ids = {}, np.zeros((len(marks), len(PARTS["act"])), np.uint16)
    for w, k in marks.items():
        for b, p in enumerate(PARTS["act"]):
            y = act(p, x, w)
            if y is not None: ids[k, b] = names.setdefault(y, len(names) + 1)
    return task, x, list(marks), of, ids
def table():
    rng = random.Random("pictures v1"); I = j.MAKER.inputs; tasks = sorted(t for t in {c["task"] for c in j.MAKER.cuts} if j.MAKER.split[t] == "known"); todo = []; seen = set()
    for t in tasks:
        got = []
        for i in rng.sample(range(I.many(t)), min(I.many(t), 400)):
            r, c = (int(v) for v in I.index[I.first[t][0] + i][1:3])
            if 9 <= r * c <= CELLS and min(r, c) > 2: got.append((t, i))
            if len(got) == 3 * PICTURES // len(tasks) // 2: break
        todo += got
    rng.shuffle(todo); todo = todo[:PICTURES]
    with pool() as p: P = [r for r in p.imap_unordered(picture, todo, chunksize=4) if len(r[2]) > 0]
    P = [p for p in sorted(P, key=lambda p: (p[0], p[1])) if not (p[1] in seen or seen.add(p[1]))]
    say("pictures", len(P), "of", len(todo), "tried, from", len({p[0] for p in P}), "tasks; different markings a picture, middle", int(np.median([len(p[2]) for p in P])), "programs run", sum(p[4].size for p in P)); return P
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); j.start(D, j.RE_ARC, None)
    if not (OUT / "parts.pkl").exists(): parts(); pickle.dump(PARTS, open(OUT / "parts.pkl", "wb"))
    PARTS = pickle.load(open(OUT / "parts.pkl", "rb"))
    if not (OUT / "table.pkl").exists(): pickle.dump(table(), open(OUT / "table.pkl", "wb"), protocol=4)
    say("done")
