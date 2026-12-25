"""Fresh questions for the halves of arms A and B, made by my own runner on RE-ARC pictures that are neither in made/train.npz nor in made/exam.npz (not even turned or recoloured). CPU.   fresh.py <processes> -> out/fresh.pkl
choice: three pictures with marks, a fourth asked. act: three triples after different choices, a fourth asked. row: a choice and an act of one arm whose class pair no arm practised, each shown by three other rules, on one new picture.
Settled: every choice (every act) of the whole library of 277 (117) that agrees with all three shown gives the asked answer, or nothing. The four pictures come from four tasks, none of which uses the half."""
import collections, json, pickle, random, sys
from multiprocessing import Pool
import numpy as np
import mine as M
J = json.load(open("../made/arms.json")); P = J["parts"]; SHOWN = 3
def body(q, act):
    s = dict(M.NS); L = q["text"].strip().split("\n"); exec(f"def part(I{', v0' if act else ''}):\n" + "".join("    " + l + "\n" for l in L) + f"    return {L[-1].split(' = ')[0]}", s); return s["part"]
FN = {"choice": [body(q, False) for q in P["choice"]], "act": [body(q, True) for q in P["act"]]}
def choose(i, x): return M.marks(x, M.run(FN["choice"][i], x, sec=0.2), P["choice"][i]["kind"])
def act(i, x, w):
    y = M.run(FN["act"][i], x, M.value(w, P["act"][i]["kind"]), sec=0.2); return y if M.legal(y) and len(y) * len(y[0]) <= 150 and y != x and y != w else None
def canon(g):
    best = None
    for w in range(8):
        h = M.turn(g, w); seen = {}; k = (len(h), len(h[0]), tuple(seen.setdefault(v, len(seen)) for r in h for v in r)); best = k if best is None or k < best else best
    return best
def table(q):
    """picture -> marks of every choice, and on every different marking the answer of every act"""
    t, x = q; of = [choose(i, x) for i in range(len(FN["choice"]))]; ms = list(dict.fromkeys(w for w in of if w)); return t, x, of, {w: [act(b, x, w) for b in range(len(FN["act"]))] for w in ms}
def cells(*g): return sum(len(q) * len(q[0]) for q in g)
if __name__ == "__main__":
    old = set()
    for f in ("train", "exam"):
        t = np.load(f"../made/{f}.npz"); s = t["picture_size"].astype(int); a = np.concatenate(([0], np.cumsum(s.prod(1)))); fl = t["pictures"]; old |= {canon(tuple(map(tuple, fl[a[i]:a[i + 1]].reshape(s[i]).tolist()))) for i in range(len(s))}
    e = np.load("../made/exam.npz"); held, cc, cb = e["held"], e["choice_class"], e["act_class"]; joined = {(int(cc[c]), int(cb[b])) for c, b in np.argwhere(e["joined"])}
    rng = random.Random("fresh"); todo = []
    for t in J["tasks"]:
        v = [x for x, _ in M.pictures(t) if 9 <= len(x) * len(x[0]) <= 150 and min(len(x), len(x[0])) > 2]; rng.shuffle(v); got = []
        for x in v[:200]:
            k = canon(x)
            if k in old: continue
            old.add(k); got.append((t, x))
            if len(got) == 14: break
        todo += got
    with Pool(int(sys.argv[1])) as p: T = [r for r in p.imap_unordered(table, todo, chunksize=4) if r[3]]
    T.sort(key=lambda r: (r[0], r[1])); print("fresh pictures", len(T), "of", len({r[0] for r in T}), "tasks", flush=True); Q = collections.defaultdict(list); nc, na = len(FN["choice"]), len(FN["act"])
    def four(rng, at, t, n=4, tries=60, no=()):
        got, seen = [], set(no)
        for _ in range(tries):
            q = rng.choice(at)
            if T[q[0]][0] in seen: continue
            seen.add(T[q[0]][0]); got.append(q)
            if len(got) == n: return got
    def settled_choice(c, shown, k): fits = [i for i in range(nc) if all(T[s][2][i] == T[s][2][c] for s in shown)]; return all(T[k][2][i] in (None, T[k][2][c]) for i in fits)
    def settled_act(b, shown, k, w): fits = [i for i in range(na) if all(T[s][3][v][i] == T[s][3][v][b] for s, v, _ in shown)]; return all(T[k][3][w][i] in (None, T[k][3][w][b]) for i in fits)
    where_c = {c: [(k,) for k, r in enumerate(T) if r[2][c] and r[0] not in P["choice"][c]["tasks"]] for a in "AB" for c in J[a]["choice"]}
    after = {}                                                                                      # act -> (picture, marks, choice of the same arm)
    for a in "AB":
        for b in J[a]["act"]: after[b] = [(k, r[2][c], c) for k, r in enumerate(T) if r[0] not in P["act"][b]["tasks"] for c in J[a]["choice"] if r[2][c] and r[3][r[2][c]][b] and r[0] not in P["choice"][c]["tasks"]]
    g = lambda w: [[14 if v == -1 else v for v in r] for r in w]  # noqa: E731
    for a in "AB":
        for side, many in (("choice", 12), ("act", 60)):
            for k in sorted({P[side][i]["class"] for i in J[a][side]}):
                ms = [i for i in J[a][side] if P[side][i]["class"] == k]; r = random.Random(f"{a} {side} {k}"); n = 0
                for turn in range(4000):
                    if n == many: break
                    i = ms[turn % len(ms)]
                    if side == "choice":
                        f = where_c[i] and four(r, where_c[i], T)
                        if not f: continue
                        s = [q[0] for q in f]
                        if cells(*[T[q][1] for q in s]) * 2 > 1500 or not settled_choice(i, s[:3], s[3]): continue
                        Q[a, side].append(dict(cls=k, half=i, shown=[(g(T[q][1]), g(T[q][2][i])) for q in s[:3]], asked=(g(T[s[3]][1]), g(T[s[3]][2][i]))))
                    else:
                        f = after[i] and four(r, after[i], T)
                        if not f or len({q[2] for q in f}) < 4: continue
                        if sum(cells(T[q][1], w, T[q][3][w][i]) for q, w, _ in f) > 1500 or not settled_act(i, f[:3], f[3][0], f[3][1]): continue
                        tr = [(g(T[q][1]), g(w), g(T[q][3][w][i])) for q, w, _ in f]; Q[a, side].append(dict(cls=k, half=i, shown=tr[:3], asked=tr[3]))
                    n += 1
        r = random.Random(f"{a} row"); pairs = [(c, b) for c in J[a]["choice"] for b in J[a]["act"] if held[c, b]]; assert not any((int(cc[c]), int(cb[b])) in joined for c, b in pairs); by = collections.defaultdict(list); [by[int(cc[c]), int(cb[b])].append((c, b)) for c, b in pairs]; per = collections.Counter()
        for turn in range(300):
            for k in sorted(by):
                if len(Q[a, "row"]) >= 300 or per[k] >= 12: continue
                c, b = by[k][turn % len(by[k])]; at = [(p_, w) for p_, w, d in after[b] if d == c]
                if not at: continue
                x, w = r.choice(at); sc = four(r, where_c[c], T, 3, no={T[x][0]}); sa = four(r, [q for q in after[b] if cc[q[2]] != cc[c]] or [(0, None, None)], T, 3, no={T[x][0]})
                if not sc or not sa or sa[0][1] is None: continue
                if cells(*[T[q][1] for q, in sc]) * 2 > 1500 or sum(cells(T[q][1], v, T[q][3][v][b]) for q, v, _ in sa) + cells(T[x][1], w, T[x][3][w][b]) > 2200: continue
                if not settled_choice(c, [q for q, in sc], x) or not settled_act(b, sa, x, w): continue
                Q[a, "row"].append(dict(cls=k, half=(c, b), by_choice=[(g(T[q][1]), g(T[q][2][c])) for q, in sc], by_act=[(g(T[q][1]), g(v), g(T[q][3][v][b])) for q, v, _ in sa], asked=(g(T[x][1]), g(w), g(T[x][3][w][b])))); per[k] += 1
    pickle.dump(dict(Q), open("out/fresh.pkl", "wb")); print({k: (len(v), "classes", len({str(q["cls"]) for q in v})) for k, v in Q.items()})
