"""exam.py <processes>   the plan's exam for its 24 pieces, on pictures that no trial and no run of halves saw. CPU. -> out/exam.pkl
 choice, act     three pairs shown, a fourth asked, four tasks, none of which has the piece in its solution; every piece of the plan and every half of the library that fits the three shown gives the asked answer, or nothing
 fixed           every piece, a named colour or direction each: 8 pairs that may become its program, 8 to choose among them, 20 to 40 pictures of other tasks to ask (tasks of the first two and of the last are apart)
 rule            a choice and then an act: three own pairs and an asked picture, both halves show (the answer is another one with everything, all but the commonest colour, or the commonest colour chosen, and with every other act that is not told
                 a colour or a direction), every pair of pieces that fits the three own pairs gives the asked answer, or nothing; and the same rule shown by others: three pictures of the choice, three triples of the act"""
import collections, json, pickle, random, sys, time
from multiprocessing import Pool
import numpy as np
import pieces as P
from pieces import M, S
T = pickle.load(open("out/table.pkl", "rb")); NC, NA = len(P.C), len(P.A); g = lambda w: [[14 if v == -1 else v for v in r] for r in w]; cells = lambda *q: sum(len(z) * len(z[0]) for z in q)  # noqa: E731
G = [(k, w) for k, r in enumerate(T) for w in r["after"]]; by_id = collections.defaultdict(list); [by_id[q["id"]].append(b) for b, q in enumerate(P.A)]; IDS = list(by_id); PLAIN = [b for b, q in enumerate(P.A) if q["told"] is None]
def four(r, at, n, no=(), key=lambda q: T[q[0]]["task"], tries=60):
    got, seen = [], set(no)
    for _ in range(tries):
        q = r.choice(at)
        if key(q) in seen: continue
        seen.add(key(q)); got.append(q)
        if len(got) == n: return got
def ok_choice(i, shown, k):
    fits = [c for c in range(NC) if all(T[s]["loose"][c] == T[s]["of"][i] for s in shown)]; lib = [c for c in range(277) if all(T[s]["lib"][c] == T[s]["of"][i] for s in shown)]
    return all(T[k]["loose"][c] in (None, T[k]["of"][i]) for c in fits) and all(T[k]["lib"][c] in (None, T[k]["of"][i]) for c in lib)
def ok_act(b, shown, q):
    v = lambda z: T[z[0]]["after"][z[1]]; y = v(q)[0][b]  # noqa: E731
    return all(v(q)[s][c] in (None, y) for s, n in ((0, NA), (1, 117)) for c in range(n) if all(v(z)[s][c] == v(z)[0][b] for z in shown))
AT = {i: [(k,) for k, r in enumerate(T) if r["of"][i] and r["task"] not in P.C[i]["tasks"]] for i in range(NC)}; TO = {b: [(k, w) for k, w in G if T[k]["after"][w][0][b] is not None and T[k]["task"] not in P.A[b]["tasks"]] for b in range(NA)}
def who(k, w): return tuple(i for i in range(NC) if T[k]["of"][i] == w)
def tr(q, b): k, w = q; return (g(T[k]["x"]), g(w), g(T[k]["after"][w][0][b]))
def alone(q):
    form, name, many = q; r = random.Random(f"{form} {name}"); out = []
    for _ in range(6000):
        if len(out) == many: break
        if form == "choice":
            f = four(r, AT[name], 4)
            if not f: continue
            s = [z[0] for z in f]
            if 2 * cells(*[T[k]["x"] for k in s]) > 1500 or not ok_choice(name, s[:3], s[3]): continue
            out.append(dict(piece=P.C[name]["id"], shown=[(g(T[k]["x"]), g(T[k]["of"][name])) for k in s[:3]], asked=(g(T[s[3]]["x"]), g(T[s[3]]["of"][name]))))
        else:
            b = r.choice(by_id[name]); f = four(r, TO[b], 4)
            if not f or len({who(*z) for z in f}) < 4 or cells(*[y for z in f for y in tr(z, b)]) > 1500 or not ok_act(b, f[:3], f[3]): continue
            out.append(dict(piece=name, told=P.A[b]["told"], shown=[tr(z, b) for z in f[:3]], asked=tr(f[3], b)))
    return form, name, out
TASKS = sorted({r["task"] for r in T}); SETUP = set(random.Random("setup").sample(TASKS, len(TASKS) // 2))
def fixed(q):
    form, n = q; r = random.Random(f"fixed {form} {n}"); at = AT[n] if form == "choice" else TO[n]; one = lambda z: (g(T[z[0]]["x"]), g(T[z[0]]["of"][n])) if form == "choice" else tr(z, n)  # noqa: E731
    first, last = [z for z in at if T[z[0]]["task"] in SETUP], [z for z in at if T[z[0]]["task"] not in SETUP]; r.shuffle(first); r.shuffle(last)
    def take(v, many, no, most=450):
        got = []
        for z in v:
            if T[z[0]]["task"] in no or cells(*one(z)) > most: continue
            no.add(T[z[0]]["task"]); got.append(z)
            if len(got) == many: break
        return got
    no = set(); cand = take(first, 8, no, 300); sel = take(first, 8, no); test = take(last, 40 if form == "choice" or P.A[n]["told"] is None else 20, set())
    return dict(form=form, n=n, id=(P.C if form == "choice" else P.A)[n]["id"], told=None if form == "choice" else P.A[n]["told"], cand=list(map(one, cand)), sel=list(map(one, sel)), test=list(map(one, test)), test_tasks=[T[z[0]]["task"] for z in test])
def trivial(x):
    e = {(r, c): v for r, q in enumerate(x) for c, v in enumerate(q)}; top = collections.Counter(e.values()).most_common(2); n = top[0][0] if len(top) > 1 and top[0][1] > top[1][1] else None; mk = lambda f: tuple(tuple(v if f(v) else -1 for v in q) for q in x)  # noqa: E731
    return [mk(lambda v: True)] + ([] if n is None else [mk(lambda v: v != n), mk(lambda v: v == n)])
def rule(q):
    c, bid, many = q; r = random.Random(f"rule {c} {bid}"); out = []; bs = by_id[bid]; shows = {}
    def both(k, b):
        """is it a picture on which both halves show? choices that are everything / not the commonest / the commonest by themselves are let through, as in the plan"""
        if (k, b) not in shows:
            w = T[k]["of"][c]; y = T[k]["after"][w][0][b]; tv = trivial(T[k]["x"]); same = [n for n, z in enumerate(tv) if z == w]
            shows[k, b] = y is not None and not any(T[k]["after"][w][0][o] == y for o in PLAIN if P.A[o]["id"] != bid) and all(P.act(b, T[k]["x"], z) != y for n, z in enumerate(tv) if n not in same and n not in ITSELF[c])
        return shows[k, b]
    at = {b: [k for k, r_ in enumerate(T) if r_["of"][c] and r_["task"] not in P.C[c]["tasks"] and r_["task"] not in P.A[b]["tasks"] and r_["after"][r_["of"][c]][0][b] is not None] for b in bs}; good = 0
    for _ in range(1500):
        if len(out) == many: break
        b = r.choice(bs)
        if len(at[b]) < 30: continue
        f = four(r, at[b], 4, key=lambda k: T[k]["task"])
        if not f: continue
        ans = lambda k, i, a: None if T[k]["loose"][i] is None or T[k]["of"][i] is None else T[k]["after"][T[k]["of"][i]][0][a]; y = [ans(k, c, b) for k in f]  # noqa: E731
        if cells(*[T[k]["x"] for k in f], *y) > 1500 or not all(both(k, b) for k in f): continue
        good += 1; fits = [(i, a) for i in range(NC) for a in range(NA) if all(ans(k, i, a) == v for k, v in zip(f[:3], y))]
        if not all(ans(f[3], i, a) in (None, y[3]) for i, a in fits): continue
        x = f[3]; w = T[x]["of"][c]; sc = four(r, AT[c], 3, no={T[x]["task"]}); sa = four(r, [z for z in TO[b] if T[z[0]]["of"][c] != z[1]], 3, no={T[x]["task"]})
        if not sc or not sa: continue
        out.append(dict(c=c, b=b, pair=(P.C[c]["id"], bid), told=P.A[b]["told"], own=[tr((k, T[k]["of"][c]), b) for k in f[:3]], asked=tr((x, w), b), by_choice=[(g(T[k]["x"]), g(T[k]["of"][c])) for k, in sc], by_act=[tr(z, b) for z in sa], fits=len(fits), fit_pairs=len({(i, P.A[a]["id"]) for i, a in fits})))
    return (P.C[c]["id"], bid), out, good
ITSELF = {}
for c in range(NC):
    n = [0, 0, 0]; m = 0
    for r_ in T[::5]:
        if r_["of"][c] is None: continue
        m += 1
        for i, z in enumerate(trivial(r_["x"])): n[i] += z == r_["of"][c]
    ITSELF[c] = {i for i in range(3) if n[i] >= 0.9 * max(1, m)}
if __name__ == "__main__":
    t0 = time.time(); EXAM = {(q["choice"], q["act"]) for q in P.PLAN["exam"]}; cid = [q["id"] for q in P.C]; mine = {(c, a) for c in cid for a in ("general 2", "general 4", "general 5", "general 14")} | EXAM | {(c, a) for c in cid for a in ("general 49", "short 15", "short 38", "general 18")}
    print("choices that are everything / all but the commonest / the commonest colour by themselves", {cid[c]: v for c, v in ITSELF.items() if v}, flush=True)
    with Pool(int(sys.argv[1])) as p:
        L = p.map(alone, [("choice", i, 60) for i in range(NC)] + [("act", i, 60) for i in IDS], chunksize=1); F = p.map(fixed, [("choice", i) for i in range(NC)] + [("act", b) for b in range(NA)], chunksize=1)
        R = p.map(rule, [(cid.index(c), a, 8 if (c, a) in EXAM else 3) for c, a in sorted(mine)], chunksize=1)
    for f, n, v in L: print(f, n if f == "act" else cid[n], len(v), end=" | ")
    print(); print("fixed", [(q["id"], q["told"], len(q["cand"]), len(q["sel"]), len(q["test"])) for q in F if len(q["test"]) < 20 or len(q["cand"]) < 8 or len(q["sel"]) < 8])
    print("rules of the exam", [(k, len(v), n) for k, v, n in R if k in EXAM]); print("other rules", [(k, len(v)) for k, v, n in R if k not in EXAM and v]); print("none for", [k for k, v, n in R if not v])
    pickle.dump(dict(alone=L, fixed=F, rules=[dict(q, exam=k in EXAM) for k, v, _ in R for q in v]), open("out/exam.pkl", "wb")); print("done", round(time.time() - t0), "s")
