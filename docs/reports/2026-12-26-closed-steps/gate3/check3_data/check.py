"""check.py   Every practised task of 4 x 90 loader batches, read from its tokens and judged by words written anew here (no library)."""
import sys, os, pickle, json, collections, itertools, numpy as np
from multiprocessing import Pool
A = os.path.dirname(os.path.abspath(__file__)); G3 = A + "/../gate3"; F = A + "/../../final/arc"; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
from common import END_PAIR_TOKEN_ID as END, IO_SEPARATOR_TOKEN_ID as IO, NEXT_LINE_TOKEN_ID as NL
def ground(x): n = np.bincount(x.ravel(), minlength=10); return int(n.argmax()), int((n == n.max()).sum())
def comps(x, inside, diag, one):
    h, w = x.shape; lab = np.zeros((h, w), int); n = 0; nb = [(1, 0), (-1, 0), (0, 1), (0, -1)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if diag else [])
    for a in range(h):
        for b in range(w):
            if not inside[a, b] or lab[a, b]: continue
            n += 1; lab[a, b] = n; st = [(a, b)]
            while st:
                i, j = st.pop()
                for di, dj in nb:
                    p, q = i + di, j + dj
                    if 0 <= p < h and 0 <= q < w and inside[p, q] and not lab[p, q] and (not one or x[p, q] == x[i, j]): lab[p, q] = n; st.append((p, q))
    return [lab == i for i in range(1, n + 1)]
def box(t): a, b = np.nonzero(t); return a.min(), a.max(), b.min(), b.max()
def shut(t):
    """cells that cannot get out of the thing by the sides"""
    p = np.pad(~t, 1, constant_values=True); out = [c for c in comps(p.astype(int), p, False, False)]; free = next(c for c in out if c[0, 0]); return (p & ~free)[1:-1, 1:-1]
def words(x):
    """{(word, form): marks}, every word of the library in every form, written anew, and some that the library does not have"""
    g, _ = ground(x); fig = x != g; h, w = x.shape; out = {}
    if not fig.any(): return out
    U = lambda ts: np.logical_or.reduce(ts) if len(ts) else np.zeros((h, w), bool)
    for kind in ("o4", "o8", "m8", "m4"):
        ts = comps(x, fig, kind[1] == "8", kind[0] == "o"); sz = [int(t.sum()) for t in ts]; bx = [box(t) for t in ts]; P = lambda name, take: out.__setitem__((name, kind), U([t for t, k in zip(ts, take) if k]))  # noqa: E731
        rim = [b[0] == 0 or b[1] == h - 1 or b[2] == 0 or b[3] == w - 1 for b in bx]; full = [s == (b[1] - b[0] + 1) * (b[3] - b[2] + 1) for s, b in zip(sz, bx)]
        P("at rim", rim); P("off rim", [not r for r in rim]); P("size 1", [s == 1 for s in sz]); P("size over 1", [s > 1 for s in sz]); P("full box", full); P("not full box", [not f for f in full])
        if len(ts) <= 60: hol = [bool(shut(t).any()) for t in ts]; P("with hole", hol); P("no hole", [not v for v in hol])
        P("*all largest", [s == max(sz) for s in sz]); 
        if len(ts) > 1:
            def one(name, v, best):
                if v.count(best) == 1: P(name, [a == best for a in v])
            one("largest", sz, max(sz)); one("smallest", sz, min(sz)); one("top", [b[0] for b in bx], min(b[0] for b in bx)); one("bottom", [b[1] for b in bx], max(b[1] for b in bx)); one("leftmost", [b[2] for b in bx], min(b[2] for b in bx)); one("rightmost", [b[3] for b in bx], max(b[3] for b in bx))
            P("all but largest", [s != max(sz) for s in sz]); ar = [(b[1] - b[0] + 1) * (b[3] - b[2] + 1) for b in bx]; one("*biggest box", ar, max(ar))
            if kind[0] == "m": nc = [len(np.unique(x[t])) for t in ts]; one("most colours", nc, max(nc))
            if len(ts) <= 60:
                sh = [(t[b[0]:b[1] + 1, b[2]:b[3] + 1].shape, t[b[0]:b[1] + 1, b[2]:b[3] + 1].tobytes()) for t, b in zip(ts, bx)]; n = collections.Counter(sh)
                if sum(n[s] == 1 for s in sh) == 1: P("odd shape", [n[s] == 1 for s in sh])
                if len(n) > 1 and list(n.values()).count(max(n.values())) == 1: P("commonest shape", [n[s] == max(n.values()) for s in sh])
            if kind[0] == "o":
                cs = [int(x[t][0]) for t in ts]; n = collections.Counter(cs)
                if sum(n[c] == 1 for c in cs) == 1: P("odd colour", [n[c] == 1 for c in cs])
                if len(n) > 1 and list(n.values()).count(max(n.values())) == 1: P("*colour of most things", [n[c] == max(n.values()) for c in cs])
        P("*any", [True] * len(ts))
    m = np.zeros((h, w), bool); m[0] = m[-1] = True; m[:, 0] = m[:, -1] = True; out["rim", "cells"] = m; m = np.zeros((h, w), bool); m[0, 0] = m[0, -1] = m[-1, 0] = m[-1, -1] = True; out["corners", "cells"] = m
    m = np.zeros((h, w), bool)
    for i in range(h):
        if len(set(x[i])) == 1 and x[i, 0] != g: m[i] = True
    for j in range(w):
        if len(set(x[:, j])) == 1 and x[0, j] != g: m[:, j] = True
    out["full lines", "cells"] = m; m = np.zeros((h, w), bool)
    for i in range(h - 1):
        for j in range(w - 1):
            if x[i, j] != g and (x[i:i + 2, j:j + 2] == x[i, j]).all(): m[i:i + 2, j:j + 2] = True
    out["solid 2x2", "cells"] = m; out["not solid 2x2", "cells"] = fig & ~m; n = np.bincount(x[fig], minlength=10); have = n[n > 0]
    if (n == have.max()).sum() == 1: out["common", "cells"] = x == int(n.argmax())
    if len(have) > 1 and (n == have.min()).sum() == 1: out["rare", "cells"] = x == int(np.flatnonzero(n == have.min())[0])
    for c in range(10): out["a colour", c] = x == c
    return out
def ray(x, m, way):
    g, _ = ground(x); out = np.zeros(x.shape, bool)
    for i, j in zip(*np.nonzero(m)):
        for di, dj in (((0, 1), (0, -1)) if way == "h" else ((1, 0), (-1, 0))):
            p, q = i + di, j + dj
            while 0 <= p < x.shape[0] and 0 <= q < x.shape[1] and x[p, q] == g and not m[p, q]: out[p, q] = True; p += di; q += dj
    return out
def canon(g):
    out = []
    for q in range(4):
        for a in (np.rot90(g, q), np.fliplr(np.rot90(g, q))): d = {}; out.append((a.shape, tuple(d.setdefault(int(v), len(d)) for v in a.ravel())))
    return min(out)
def trimmed(x):
    g, _ = ground(x); f = x != g
    if not f.any(): return x
    b = box(f); return x[b[0]:b[1] + 1, b[2]:b[3] + 1]
def grids(ids):
    out, g, row = [], [], []
    for t in ids[1:]:
        if t < 10: row.append(t)
        elif t == NL: g.append(row); row = []
        elif t in (IO, END):
            if row: g.append(row); row = []
            out.append(np.array(g, np.int8)); g = []
    return out
def part(b, name, i): q = b[name]; a, z = q["cu_seqlens"][i:i + 2].tolist(); return grids(q["input_ids"][a:z].tolist())
def raw(b, i, note):
    """the task as arrays, in the question's names, and what is told"""
    al, ha = part(b, "alone", i), part(b, "half", i); k = len(ha) // 2; t = b["table"][i].numpy(); assert sorted(t[:10]) == list(range(10)) and t[10] == 10; back = np.argsort(t[:10]); cu = [0] + b["many"].cumsum(0).tolist(); Pk = []
    for j in range(k): dx, dy, hx, hy = al[2 * j], al[2 * j + 1], ha[2 * j], ha[2 * j + 1]; assert (dx == hx).all(); g = ground(dx)[0]; m = (hx == hy) & (hx != g); assert (hy[~m] == g).all(); Pk.append((back[dx], back[dy], m, dx))
    for j in range(2):
        x, y = al[2 * (k + j)], al[2 * (k + j) + 1]; s = slice(cu[2 * i + j], cu[2 * i + j + 1]); assert (b["y"][s].numpy() == y.ravel()).all(); bare = part(b, "bare", 2 * i + j); assert (bare[-1] == x).all() and len(bare) == 2 * k + 1 and all((p == q).all() for p, q in zip(bare[:-1], al)); m = b["marks"][s].numpy().reshape(x.shape); u = b["put"][s].numpy().reshape(x.shape); x2, y2 = b["x2"][s].numpy().reshape(x.shape), b["y2"][s].numpy().reshape(x.shape)
        assert (x2[~u] == x[~u]).all() and (y2[~u] == y[~u]).all() and (x2[u] == y2[u]).all() and not (u & m).any() and (x[u] == ground(x)[0]).all() and (y[u] == ground(x)[0]).all(); Pk.append((x, y, m, None))
    return dict(k=k, P=Pk, table=t, wanted=int(b["wanted"][i]), word=int(b["word"][i]), note=note)
SIDE = {"top", "bottom", "leftmost", "rightmost"}
def judge(T):
    P, k, note = T["P"], T["k"], T["note"]; W0 = note[0].split("|")[-1]; choice, deed = note[1], note[2]; form = choice.split("|")[0]; r = dict(word=W0, choice=choice, deed=deed, task=note[3], bad=[]); bad = r["bad"].append
    V = [words(p[0]) for p in P]; M = [p[2] for p in P]
    for (x, y, m, _) in P:
        g, ties = ground(x)
        if ties != 1: bad("two commonest colours")
        if not m.any() or (m & (x == g)).any() or m.sum() >= (x != g).sum(): bad("not a real choice")
    fits = lambda key, on: all(key in V[j] and V[j][key].any() and (V[j][key] == M[j]).all() for j in on); sh, all_ = range(k), range(k + 2); keys = set().union(*V)  # noqa: E731
    shown = {q for q in keys if fits(q, sh)}; whole = {q for q in shown if fits(q, all_)}; r["words told"] = sorted({q[0] for q in shown if q[1] != "m4" and q[0][0] != "*"}); r["other names"] = sorted({q for q in shown if q[1] == "m4" or q[0][0] == "*"}, key=str)
    if T["note"][5] is None:
        ok = [q for q in whole if (q[0] == W0 or {q[0], W0} <= SIDE) and q[1] == form]
        if not ok: bad("marks are not those of the choice")
        r["turned"] = ok[0][0] if ok else None
        if T["wanted"] != 10: bad("told a colour where none is chosen by")
    else:
        c = {int(v) for x, _, m, _ in P for v in x[m]}; d = {int(v) for x, _, m, dx in P[:k] for v in dx[m]}
        if len(c) != 1 or not fits(("a colour", next(iter(c))), all_): bad("marks are not those of one colour")
        if d != {T["wanted"]} or T["table"][next(iter(c))] != T["wanted"]: bad("told another colour")
        r["names"] = (next(iter(c)), T["wanted"]); r["turned"] = W0
    f = {q[1] for q in shown if q[0] == r["turned"] and q[1] in ("o4", "o8", "m8")}; f2 = {q[1] for q in whole if q[0] == r["turned"]}; r["a form of the word that fits the shown and not the asked"] = bool(f - f2)
    # the deed, from pictures and answers alone
    new = {int(v) for x, y, _, _ in P for v in y[x != y]}; D = []
    if all((y == np.where(m, ground(x)[0], x)).all() for x, y, m, _ in P): D.append("erase")
    if len(new) == 1:
        c = next(iter(new)); 
        if all((y == np.where(m, c, x)).all() for x, y, m, _ in P): D.append("paint")
        for w in "hv":
            if all((y == np.where(ray(x, m, w), c, x)).all() and (y != x).any() for x, y, m, _ in P): D.append("ray")
    r["deed read"] = sorted(set(D))
    if "erase" in D: D = ["erase"]
    if set(D) != {deed}: bad(f"deed {deed} but the grids say {D}")
    r["pictures"] = [canon(p[0]) for p in P]; r["trimmed"] = [canon(trimmed(p[0])) for p in P]; r["answers"] = [canon(p[1]) for p in P]; return r
def both(g): return [canon(a) for a in g], [canon(trimmed(a)) for a in g]
if __name__ == "__main__":
    PR3 = pickle.load(open(G3 + "/practice.pkl", "rb")); LONE = {w.split("|")[-1] for w in PR3["held"]}; NW = {w.split("|")[-1]: d for w, d in PR3["not_with"].items()}; D = pickle.load(open(F + "/data.pkl", "rb")); G = pickle.load(open(F + "/gate_held.pkl", "rb")); Q = pickle.load(open(F + "/squares.pkl", "rb")); E3 = pickle.load(open(G3 + "/exam3.pkl", "rb"))
    J = []; own = []
    for f in ("103", "1101", "2104", "3105"):
        B, N = pickle.load(open(f"{A}/out/gate3_{f}_p8.pkl", "rb")); assert len(B) == len(N)
        for b, n in zip(B, N):
            assert (b["wanted"] >= 0).tolist() == [False] * 16 + [True] * 8 and len(n) == 8 and b["asks"].tolist() == [2] * 24
            for i in range(16, 24): J.append(raw(b, i, n[i - 16])); assert PR3["words"][J[-1]["word"]] == n[i - 16][0]
    sets = {"exam tasks (gate_held)": [a for _, g in G["tasks"] for x, y, _ in g for a in (x, y)], "held of data.pkl": [a for _, g in D["held"] for x, y, _ in g for a in (x, y)], "hand-made": [a for g in Q["tasks"].values() for x, y, _ in g for a in (x, y)], "new pictures of exam3": [x for g in E3["pictures"].values() for x in g]}
    with Pool(12) as w: R = w.map(judge, J, chunksize=20); C = {q: w.map(both, [v[i:i + 50] for i in range(0, len(v), 50)]) for q, v in sets.items()}
    pickle.dump(R, open(A + "/out/judged.pkl", "wb")); print(len(R), "practised tasks;", "with a fault:", sum(bool(r["bad"]) for r in R), collections.Counter(b for r in R for b in r["bad"]))
    for r in [r for r in R if r["bad"]][:8]: print("   ", {k: v for k, v in r.items() if k not in ("pictures", "trimmed", "answers")})
    print("words that fit all shown pictures, more than the one:", collections.Counter(tuple(r["words told"]) for r in R if len(r["words told"]) != 1).most_common(12))
    print("a held word fits the shown pictures:", sum(bool(set(r["words told"]) & LONE) for r in R), "| in a form the library has not (m4), or a near word:", collections.Counter(q[0] for r in R for q in r["other names"] if q[0] in LONE or q[0] in ("*all largest", "*biggest box", "*colour of most things")).most_common(), "tasks with 'largest' m4 / all largest / biggest box", sum(any(q[0] in ("largest", "*all largest", "*biggest box") for q in r["other names"]) for r in R))
    print("held deeds practised:", sum(NW[r["word"]] == r["deed"] for r in R), "| deeds that could also be read otherwise", collections.Counter(tuple(r["deed read"]) for r in R)); names = [r["names"] for r in R if "names" in r]; print("tasks by a colour", len(names), "question's names", sorted(collections.Counter(a for a, _ in names).items()), "told", sorted(collections.Counter(b for _, b in names).items()))
    print("another form of the word fits the shown but not the asked:", sum(r["a form of the word that fits the shown and not the asked"] for r in R), "of", len(R), collections.Counter(r["word"] for r in R if r["a form of the word that fits the shown and not the asked"]).most_common())
    for q, v in C.items():
        whole, trim = {c for a, _ in v for c in a}, {c for _, b in v for c in b}; big = lambda c: len(c[1]) >= 9 and len(set(c[1])) > 1  # noqa: E731
        print("  ", q, len(sets[q]), "grids: practised pictures among them", sum(p in whole for r in R for p in r["pictures"]), "of", sum(len(r["pictures"]) for r in R), "| practised answers", sum(p in whole for r in R for p in r["answers"]), "| the same without the empty border", sum(p in trim and big(p) for r in R for p in r["trimmed"]))
    ct = collections.Counter((r["turned"] == r["word"]) for r in R if r["word"] in SIDE); print("tasks whose word is top, bottom, leftmost or rightmost:", sum(ct.values()), "| after the turn still the stored word:", ct[True]); json.dump({str(k): v for k, v in collections.Counter((r["word"], r["deed"]) for r in R).items()}, open(A + "/out/words_deeds.json", "w"))
