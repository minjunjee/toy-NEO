"""Second pass: trivial cuts, cells that run off the grid, lines worked out twice. Over programs, and over the made pairings."""
import ast, collections, json, random, statistics as st, sys
from multiprocessing import Pool
import joined_tasks as j
from cuts_read import D, write, read, FORMS, is_bare


def common(x): return collections.Counter(q for r in x for q in r).most_common(1)[0][0]


def clip(kind, x, v):
    """the part of a value that lies on the grid"""
    on = lambda at: isinstance(at, tuple) and len(at) == 2 and all(type(q) is int for q in at) and 0 <= at[0] < len(x) and 0 <= at[1] < len(x[0])
    try:
        if kind == "cells": return frozenset(a for a in v if on(a))
        if kind == "object": return frozenset(m for m in v if on(m[1]))
        if kind == "objects": return frozenset(t for t in (frozenset(m for m in t if on(m if type(m[1]) is int else m[1])) for t in v) if t)
    except Exception: return None
    return v


def carried(L, kind, back, rows):
    """rows (x, v, y). which of: input = back sees the input and the drawing; input, clipped; alone = the drawing in the place of the input; same = the drawing is the input or the output."""
    out = dict(input=False, clipped=False, alone=False, same=False)
    if kind in ("number", "colour") or any(v is None for _, v, _ in rows): return out
    if kind == "grid" and not all(j.legal(v) for _, v, _ in rows): return out
    for tag in ("input", "clipped"):
        vs = [v if tag == "input" else clip(kind, x, v) for x, v, _ in rows]
        if any(v is None for v in vs): continue
        Ws = [write(kind, x, v, -1) for (x, _, _), v in zip(rows, vs)]
        if any(w is None for w in Ws): continue
        for form in FORMS + ["colour"] if kind == "objects" else [None]:
            ok = True
            for (x, v, y), w in zip(rows, Ws):
                d = read(kind, w, -1, form, L, is_bare(kind, v))
                if d is None or j.run(back, x, d, seconds=2) != y: ok = False; break
            out[tag] |= ok
        if tag == "input" and out["input"]: out["clipped"] = True; break
    for empty in ("black", "common"):
        es = [0 if empty == "black" else common(x) for x, _, _ in rows]
        Ws = [write(kind, x, v, e) for (x, v, _), e in zip(rows, es)]
        if any(w is None for w in Ws): continue
        out["same"] |= all(w == x for w, (x, _, _) in zip(Ws, rows)) or all(w == y for w, (_, _, y) in zip(Ws, rows))
        for form in FORMS + ["colour"] if kind == "objects" else [None]:
            ok = True
            for (x, v, y), w, e in zip(rows, Ws, es):
                d = read(kind, w, e, form, L, is_bare(kind, v))
                if d is None or j.run(back, w, d, seconds=2) != y: ok = False; break
            out["alone"] |= ok
        if kind in ("grid", "cells", "place"): break
    return out


def program(task):
    M = j.MAKER; L = M.language; rng = random.Random("second " + task); rows = []
    for i in rng.sample(range(M.inputs.many(task)), 60):
        x, y = M.inputs.grid(task, i), M.inputs.grid(task, i, 1)
        if len(x) * len(x[0]) <= 400: rows.append((x, y))
        if len(rows) == 8: break
    if len(rows) < 4: rows = [(M.inputs.grid(task, i), M.inputs.grid(task, i, 1)) for i in range(5)]
    out = []
    data = lambda n, given=(): {m for m, _ in L.needed(task, n, given)}
    last = L.lines[task][-1][1]; o = {last.id} if isinstance(last, ast.Name) else set()
    before = []
    for c in [c for c in M.cuts if c["task"] == task]:
        n = c["value"]; f, b = L.part(task, n), L.part(task, "RETURN", (n,)); front, back = data(n), data("RETURN", (n,)) - {"RETURN"}
        r = [(x, j.run(f, x, seconds=2), y) for x, y in rows]
        got = carried(L, c["kind"], b, r); twice = len(front & back)
        out.append(dict(task=task, value=n, kind=c["kind"], f=len(front), b=len(back | {"RETURN"}) if not o else len(back), twice=twice, **got))
    return out


def made(a):
    note, pairs = a; L = j.MAKER.language; by = {(c["task"], c["value"]): c for c in j.MAKER.cuts}
    if note["back"][0] == "drawn": return None
    b, c = by[tuple(note["front"])], by[tuple(note["back"])]
    front, back = L.part(b["task"], b["value"]), L.part(c["task"], "RETURN", (c["value"],))
    return dict(kind=note["kind"], role=note["role"], parts=note["parts"], lines=note["lines"], **carried(L, note["kind"], back, [(x, j.run(front, x, seconds=2), y) for x, y in pairs]))


if __name__ == "__main__":
    P = json.load(open(D / "given/parts.json")); tasks = sorted({c["task"] for c in P["cuts"]})
    fam = j.families_of(sorted((D / "given/stream").glob("*[0-9].npz"))); jobs = [(n, p) for notes, ts in fam for n, p in zip(notes, ts)]
    with Pool(int(sys.argv[1]), j.start, (D / "given", j.RE_ARC, None)) as p:
        A = [r for q in p.imap(program, tasks, chunksize=2) for r in q]; B = [r for r in p.imap(made, jobs, chunksize=8) if r]
    json.dump([A, B], open(D / "second.json", "w"))
    pc = lambda a, b: f"{100*a/max(1,b):5.1f}% ({a}/{b})"
    keys = ("input", "clipped", "alone", "same")
    print("PROGRAM CUTS")
    for k in (*j.KINDS, "all"):
        q = [r for r in A if k in (r["kind"], "all")]; print(f"{k:8}", {t: pc(sum(r[t] for r in q), len(q)) for t in keys}, "alone and not same", pc(sum(r["alone"] and not r["same"] for r in q), len(q)), "nothing twice", pc(sum(not r["twice"] for r in q), len(q)))
    print("MADE TASKS, all / different pairings")
    for name, S in (("tasks", B), ("asked", [r for r in B if r["role"] == "asked"]), ("pairings", list({tuple(r["parts"]): r for r in B}.values()))):
        for k in (*j.KINDS, "all"):
            q = [r for r in S if k in (r["kind"], "all")]
            print(name, f"{k:8}", {t: pc(sum(r[t] for r in q), len(q)) for t in keys}, "alone and not same", pc(sum(r["alone"] and not r["same"] for r in q), len(q)))
    print("PROGRAMS of 400 with a cut that ...")
    by = collections.defaultdict(list)
    for r in A: by[r["task"]].append(r)
    for name, ok in (("grid alone", lambda r: r["alone"] and not r["same"]), ("input + grid", lambda r: r["clipped"] and not r["same"])):
        for least in (1, 2, 3):
            s = {t for t, q in by.items() if any(ok(r) and min(r["f"], r["b"]) >= least for r in q)}
            clean = {t for t, q in by.items() if any(ok(r) and min(r["f"], r["b"]) >= least and not r["twice"] for r in q)}
            short = {t for t, q in by.items() if any(ok(r) and min(r["f"], r["b"]) >= least and max(r["f"], r["b"]) <= 8 for r in q)}
            print(f"  {name:13} both sides >= {least} lines: {pc(len(s),400)}  and no line worked out twice {pc(len(clean),400)}  and both sides <= 8 lines {pc(len(short),400)}")
