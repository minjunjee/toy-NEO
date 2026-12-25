"""The 400 hand-written programs as lists of steps, each step writing one grid. How large is the largest step?
  alone       a step sees only the grid written before it
  input       a step sees the original input and the grid written before it
  all         a step sees the original input and every grid written before it
  all, any    the same, but numbers and colours may be handed on too (upper bound)
A step's size = lines of the program needed for it when what it sees is given (one call a line; lines that build a function count; a line needed in two steps counts in both).
Written: a value whose drawing gives it back exactly on all grids tried (cuts_read.write/read, an empty cell has a symbol of its own). `alone` is run with the drawing on black or on
the commonest colour in the place of the input."""
import collections, json, sys, random
from multiprocessing import Pool
import joined_tasks as j
from cuts_read import D, write, read, FORMS, is_bare
N = 6


def job(task):
    L = j.MAKER.language; M = j.MAKER; prog = L.lines[task]; order = [n for n, _ in prog]
    whole = len(L.needed(task, "RETURN")); whole -= isinstance(prog[-1][1], __import__("ast").Name)
    rng = random.Random("chain " + task); grids = []
    for i in rng.sample(range(M.inputs.many(task)), 60):
        x, y = M.inputs.grid(task, i), M.inputs.grid(task, i, 1)
        if len(x) * len(x[0]) <= 300: grids.append((x, y))
        if len(grids) == N: break
    if len(grids) < 3: grids = [(M.inputs.grid(task, i), M.inputs.grid(task, i, 1)) for i in range(4)]
    cuts = {c["value"]: c["kind"] for c in M.cuts if c["task"] == task}
    names = [n for n in order[:-1] if n in cuts]
    vals = {}
    for n in names:
        f = L.part(task, n); vals[n] = [j.run(f, x, seconds=2) for x, _ in grids]
    ok = {}                                                                     # value -> how its drawing is read
    for n in names:
        k = cuts[n]
        if k in ("number", "colour") or any(v is None for v in vals[n]): continue
        if k == "grid" and not all(j.legal(v) for v in vals[n]): continue
        Ws = [write(k, x, v, -1) for (x, _), v in zip(grids, vals[n])]
        if any(w is None for w in Ws): continue
        for form in (FORMS + ["colour"] if k == "objects" else [None]):
            if all(read(k, w, -1, form, L, is_bare(k, v)) == v for w, v in zip(Ws, vals[n])): ok[n] = form; break
    size = lambda to, given: len(L.needed(task, to, tuple(given))) - (to == "RETURN" and isinstance(prog[-1][1], __import__("ast").Name) and prog[-1][1].id not in given)
    def trivial(n):                                                             # the drawing is the input itself
        for e0 in (0, None):
            es = [0 if e0 == 0 else collections.Counter(q for r in x for q in r).most_common(1)[0][0] for x, _ in grids]
            if all(write(cuts[n], x, v, e) == x for (x, _), v, e in zip(grids, vals[n], es)): return True
        return False
    ok = {n: f for n, f in ok.items() if not trivial(n)}
    W = [n for n in names if n in ok]; out = dict(task=task, whole=whole, cuts=len(names), written=len(W))
    # all earlier grids, and anything handed on
    for tag, use in (("all", W), ("any", names)):
        steps, given, seen = [], [], set()
        for n in use + ["RETURN"]:
            s = size(n, given)
            steps.append((n, s)); given.append(n)
        out[tag] = dict(steps=len(steps), largest=max(s for _, s in steps), sizes=[s for _, s in steps])
    # one grid before, and the input: the path whose largest step is smallest
    def path(cost):
        best = {"I": (0, 0, None)}; seq = ["I"] + W + ["RETURN"]
        for v in seq[1:]:
            c = [(max(best[u][0], cost(u, v)), best[u][1] + 1, u) for u in seq[:seq.index(v)] if u in best and cost(u, v) is not None]
            if c: best[v] = min(c)
        way, v = [], "RETURN"
        while v and v in best: way.append(v); v = best[v][2]
        return best.get("RETURN", (whole,))[0], way[::-1]
    out["input"] = dict(zip(("largest", "way"), path(lambda u, v: size(v, (u,) if u != "I" else ()))))
    # the drawing in the place of the input
    works = {}
    def alone(u, v):
        if u == "I": return size(v, ())
        if (u, v) not in works:
            k = cuts[u]; good = False
            for empty in ((0, None) if k in ("object", "objects") else (0,)):   # drawn on black or on the commonest colour
                right = True
                for (x, y), val, i in zip(grids, vals[u], range(99)):
                    e = empty if empty is not None else collections.Counter(q for r in x for q in r).most_common(1)[0][0]
                    w = write(k, x, val, e); d = None if w is None else read(k, w, e, ok[u], L, is_bare(k, val))
                    want = y if v == "RETURN" else vals[v][i]
                    if d is None or j.run(L.part(task, v, (u,)), w, d, seconds=1) != want: right = False; break
                good |= right
                if good: break
            works[u, v] = good
        return size(v, (u,)) if works[u, v] else None
    out["alone"] = dict(zip(("largest", "way"), path(alone)))
    # best single cut: front writes a grid, back sees input and grid, larger side as small as possible
    two = [(max(size(n, ()), size("RETURN", (n,))), size(n, ()), size("RETURN", (n,)), n, cuts[n]) for n in W]
    out["two input"] = min(two) if two else None
    two = [t for t in two if alone(t[3], "RETURN") is not None]
    out["two alone"] = min(two) if two else None
    # texts of the steps of `all`, for counting how much is shared
    given, texts = [], []
    for n in W + ["RETURN"]:
        texts.append(L.text(task, n, tuple(g for g in given))); given.append(n)
    out["texts"] = texts
    return out


if __name__ == "__main__":
    tasks = sorted(j.Language((j.RE_ARC / "dsl.py").read_text(), (j.RE_ARC / "verifiers.py").read_text()).lines)
    with Pool(int(sys.argv[1]), j.start, (D / "given", j.RE_ARC, None)) as p: rows = list(p.imap(job, tasks, chunksize=2))
    json.dump(rows, open(D / "chains.json", "w")); print(len(rows))
