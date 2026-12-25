"""The search over one split, for built questions (rule and operation as ONE pair) and for ordinary tasks. Used by built.py; nothing runs here by itself.

A candidate is: nothing (the program is read straight off the demonstrations), or one operation p, a turn or an exchange, FIRST or LAST. LAST: the operation that undoes p is run on every shown output, the
network reads the pairs (input, what is left). FIRST: p is run on every shown input, the network reads the pairs (what comes out, output). Then every demonstration is asked with the codes of the
OTHER demonstrations (leave one out). The middle grids are the true ones, not written ones; whether the network can carry p out on them with its practised program is recorded (`can`).

A question: {"task", "demos": [(x, y)], "new": [(x, y)], "built": (place, op) or None, "skip": tasks not taken from the library}, grids as tuples of tuples (tup)."""
from trained import *

KNOWN_FOR = 5
CAND = [("last", p) for p in OPERATIONS] + [("first", p) for p in OPERATIONS]
inverse = lambda o: ("turn", {1: 3, 3: 1}.get(o[1], o[1])) if o[0] == "turn" else o  # noqa: E731
tup = lambda g: tuple(tuple(int(c) for c in r) for r in g)  # noqa: E731
as_pairs = lambda ps: [(tup(p["input"]), tup(p["output"])) for p in ps]  # noqa: E731
doing = lambda e: lambda o, g: tup(e.do(o, g))  # noqa: E731
ends_of = lambda ps: [(len(y[0]), len(y) - 1) for _, y in ps]  # noqa: E731


def read(e, pairs):
    """[(x, y)] -> their codes; the same pair is read once"""
    once = {p: i for i, p in enumerate(dict.fromkeys(pairs))}; return e.programs_of([{"input": x, "output": y} for x, y in once])[[once[p] for p in pairs]]


def candidates(demos, do):
    """[(place, p, the pairs that are left)]; ("none", None, demos) first; those that change nothing in any pair are left out"""
    out = [("none", None, demos)]
    for place, p in CAND:
        left = [(x, do(inverse(p), y)) for x, y in demos] if place == "last" else [(do(p, x), y) for x, y in demos]
        if left != demos: out.append((place, p, left))
    return out


def library_of(e, tasks):
    """The programs that training tasks write for their own pairs: one row a pair, the task's name of every row, and where the pairs end"""
    pairs = [(t, p) for t in tasks for p in as_pairs(e.own[t])]
    return {"names": np.array([t for t, _ in pairs]), "codes": read(e, [p for _, p in pairs]), "ends": {t: ends_of([p for s, p in pairs if s == t]) for t in tasks}}


def search(e, asked, library=None, tops=1):
    """Adds "rows" to every question, a dict for every candidate: can, codes, for each demonstration loo (right from the others), lp, n; known: the library task whose codes look most like it, and whether that program gives the demonstrations"""
    do = doing(e)
    for q in asked: q["cands"] = candidates(q["demos"], do)
    # 1. can the network carry the operation out on the shown grids?
    at = {}; item = lambda o, g, task: at.setdefault((o, g, P.half(task)), len(at))  # noqa: E731
    for q in asked:
        q["ops"] = [[] if place == "none" or p[0] == "exchange" else [item(inverse(p), y, q["task"]) for _, y in q["demos"]] if place == "last" else [item(p, x, q["task"]) for x, _ in q["demos"]] for place, p, _ in q["cands"]]
    side = {P.half(q["task"]): q["task"] for q in asked}; ok = e.check([(g, do(o, g), e.practised(o, side[h])) for o, g, h in at])[0]
    for q in asked: q["rows"] = [{"place": place, "op": p, "can": all(bool(ok[i]) for i in ids), "ops": len(ids)} for (place, p, _), ids in zip(q["cands"], q["ops"])]
    # 2. what the network reads from what is left; 3. every demonstration from the codes of the others
    codes, i, items, own = read(e, [pair for q in asked for _, _, left in q["cands"] for pair in left]), 0, [], []
    for q in asked:
        for r, (_, _, left) in zip(q["rows"], q["cands"]):
            r["codes"] = codes[i:i + len(left)]; i += len(left); ends = ends_of(left)
            for j, (x, y) in enumerate(left):
                keep = [k for k in range(len(left)) if k != j]; items.append((x, y, r["codes"][keep], [ends[k] for k in keep])); own.append(r)
    for r, ok, lp, n in zip(own, *e.check(items)): r.setdefault("loo", []).append(bool(ok)); r.setdefault("lp", []).append(float(lp)); r.setdefault("n", []).append(int(n))
    if not library: return asked
    # 4. is what is left the program of a known task? the task whose stored codes agree best, then its program run on the demonstrations
    names, bank = library["names"], library["codes"]; rows = {t: np.flatnonzero(names == t) for t in np.unique(names)}; order = list(rows); index = np.array([order.index(t) for t in names]); items, own = [], []
    for q in asked:
        skip = np.array([t in q["skip"] for t in order]); likely = sorted(range(len(q["rows"])), key=lambda c: -total(q["rows"][c]))[:KNOWN_FOR]
        run = {0, *likely} | {c for c, r in enumerate(q["rows"]) if q["built"] and (r["place"], r["op"]) == q["built"]}
        for c, (r, (_, _, left)) in enumerate(zip(q["rows"], q["cands"])):
            same = (r["codes"][:, None] == bank[None]).mean(-1); best = np.zeros((len(left), len(order)))                 # (demonstrations, stored pairs) -> (demonstrations, tasks)
            for j in range(len(left)): np.maximum.at(best[j], index, same[j])
            score = best.mean(0); score[skip] = -1; r["known"] = []
            for t in np.argsort(-score, kind="stable")[:tops]:
                k = {"task": order[t], "alike": float(score[t]), "ok": [], "lp": []}; r["known"].append(k)
                if c in run:
                    for x, y in left: items.append((x, y, bank[rows[order[t]]], library["ends"][order[t]])); own.append(k)
    for k, ok, lp, _ in zip(own, *e.check(items)): k["ok"].append(bool(ok)); k["lp"].append(float(lp))
    return asked


def answers(e, asked, which, library=None):
    """For the candidates which(q) of every question: is the answer to every new grid right? "new": with the codes read off the demonstrations, "new op": is the operation itself carried out there; known "new": with the known task's program."""
    do, items, own, ops, opown = doing(e), [], [], [], []
    for q in asked:
        for c in which(q):
            r, (place, p, left) = q["rows"][c], q["cands"][c]; many = len(q["new"]); r["new"], r["new op"], r["new lp"] = [None] * many, [True] * many, [None] * many; known = r["known"][0] if r.get("known") else None
            if known: known["new"] = [None] * many
            for j, (x, y) in enumerate(q["new"]):
                a, b = (x, y) if place == "none" else (x, do(inverse(p), y)) if place == "last" else (do(p, x), y)
                items.append((a, b, r["codes"], ends_of(left))); own.append((r, j))
                if known and known["ok"] and all(known["ok"]): t = known["task"]; items.append((a, b, library["codes"][library["names"] == t], library["ends"][t])); own.append((known, j))
                if place != "none": ops.append((*((b, y) if place == "last" else (x, a)), e.practised(p, q["task"]))); opown.append((r, j))
    for (r, j), ok, lp, _ in zip(own, *e.check(items)):
        r["new"][j] = bool(ok)
        if "new lp" in r: r["new lp"][j] = float(lp)
    for (r, j), ok in zip(opown, e.check(ops)[0]): r["new op"][j] = bool(ok)


total = lambda r: sum(r["lp"])  # noqa: E731


def picked(q):
    """Candidates whose answers are looked at: nothing, what was built, the likeliest (all, and those the network can carry out), and some that give every demonstration, by themselves or with a known program"""
    rows, gives = q["rows"], lambda r: r.get("known") and r["known"][0]["ok"] and all(r["known"][0]["ok"]); order = sorted(range(len(rows)), key=lambda c: -total(rows[c]))
    return sorted({0, *order[:2], *[c for c in order if rows[c]["can"]][:2], *[c for c in order if all(rows[c]["loo"])][:4], *[c for c in order if gives(rows[c])][:4], *[c for c, r in enumerate(rows) if q["built"] and (r["place"], r["op"]) == q["built"]]})


def slim(q): return {k: v for k, v in q.items() if k not in ("cands", "ops")}
