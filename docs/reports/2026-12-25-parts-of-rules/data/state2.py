"""One more form: a step sees the CURRENT picture (the last full grid written, the input at first) and the selection written since then, not the original input for ever.
Bottleneck size of the largest step for the 400 programs, each edge checked by running."""
import ast, collections, json, random, statistics as st, sys
from multiprocessing import Pool
import joined_tasks as j
from cuts_read import D, write, read, FORMS, is_bare


def job(task):
    L = j.MAKER.language; M = j.MAKER; prog = L.lines[task]; order = [n for n, _ in prog]; last = prog[-1][1]; o = last.id if isinstance(last, ast.Name) else None
    rng = random.Random("chain " + task); G = []
    for i in rng.sample(range(M.inputs.many(task)), 60):
        x, y = M.inputs.grid(task, i), M.inputs.grid(task, i, 1)
        if len(x) * len(x[0]) <= 300: G.append((x, y))
        if len(G) == 5: break
    if len(G) < 3: G = [(M.inputs.grid(task, i), M.inputs.grid(task, i, 1)) for i in range(4)]
    cuts = {c["value"]: c["kind"] for c in M.cuts if c["task"] == task}; names = [n for n in order[:-1] if n in cuts]
    V = {n: [j.run(L.part(task, n), x, seconds=2) for x, _ in G] for n in names}; V["RETURN"] = [y for _, y in G]
    pics, sels = [], []
    for n in names:
        k = cuts[n]
        if k in ("number", "colour") or any(v is None for v in V[n]): continue
        if k == "grid":
            if all(j.legal(v) for v in V[n]) and not all(v == x for v, (x, _) in zip(V[n], G)): pics.append(n)
            continue
        Ws = [write(k, x, v, -1) for (x, _), v in zip(G, V[n])]
        if any(w is None for w in Ws): continue
        if any(all(read(k, w, -1, f, L, is_bare(k, v)) == v for w, v in zip(Ws, V[n])) for f in (FORMS + ["colour"] if k == "objects" else [None])): sels.append(n)
    seq = {n: i for i, n in enumerate(["I"] + order)}
    def cost(p, s, v):
        given = tuple(q for q in (p, s) if q not in ("I", None)); lines = L.needed(task, v, given)
        if p != "I":                                                            # the picture stands in the place of the input
            f = L.part(task, v, given)
            for i, (x, _) in enumerate(G):
                a = [V[p][i]] + [V[q][i] for q in given]
                if j.run(f, *a, seconds=1) != V[v][i]: return None
        return len(lines) - (v == "RETURN" and o is not None and o not in given)
    best = {("I", None): (0, 0)}; todo = sorted([(p, s) for p in ["I"] + pics for s in [None] + sels if s is None or seq[s] > seq[p]], key=lambda q: max(seq[q[0]], seq[q[1]] if q[1] else 0)); end = None
    for p, s in todo:
        if (p, s) not in best: continue
        big, n = best[p, s]; at = max(seq[p], seq[s] if s else 0)
        for v in [q for q in pics + sels if seq[q] > at] + ["RETURN"]:
            c = cost(p, s, v)
            if c is None: continue
            new = (max(big, c), n + 1); to = None if v == "RETURN" else (v, None) if v in pics else (p, v)
            if v == "RETURN": end = min(end or new, new)
            elif to not in best or new < best[to]: best[to] = new
    return dict(task=task, largest=end[0], steps=end[1])


if __name__ == "__main__":
    tasks = sorted(j.Language((j.RE_ARC / "dsl.py").read_text(), (j.RE_ARC / "verifiers.py").read_text()).lines)
    with Pool(int(sys.argv[1]), j.start, (D / "given", j.RE_ARC, None)) as p: R = list(p.imap(job, tasks))
    json.dump(R, open(D / "state2.json", "w")); v = [r["largest"] for r in R]
    print("current picture + selection: median largest step", st.median(v), {k: f"{sum(x <= k for x in v)/4:.1f}% ({sum(x <= k for x in v)})" for k in (3, 5, 8, 12)}, "two steps or more in the best list", sum(r["steps"] >= 2 for r in R))
    A, B = json.load(open("second.json")); by = collections.defaultdict(list); [by[r["task"]].append(r) for r in A]
    ok = lambda r: not r["same"] and (r["alone"] if r["kind"] == "grid" else r["clipped"])
    for least in (1, 2): print("programs with a cut, both sides >=", least, sum(any(ok(r) and min(r["f"], r["b"]) >= least for r in q) for q in by.values()), "and at most 8:", sum(any(ok(r) and min(r["f"], r["b"]) >= least and max(r["f"], r["b"]) <= 8 for r in q) for q in by.values()))
    U = list({tuple(r["parts"]): r for r in B}.values()); ok2 = lambda r: r["alone"] if r["kind"] == "grid" else r["clipped"]
    print("made pairings", sum(map(ok2, U)), "/", len(U), f"{100*sum(map(ok2,U))/len(U):.1f}%", "exact writing", f"{100*sum(r['alone'] if r['kind']=='grid' else r['input'] for r in U)/len(U):.1f}%")
