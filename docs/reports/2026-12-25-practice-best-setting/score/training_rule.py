"""What the rule of rule.py is worth on new grids of the training tasks: the list alone on 8 grids a task, against the vote and the one piece on the first 4"""
import collections, json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from pooled import *
from rule import *
F, W = load("found-training"), {r["task"]: r for r in load("whole-training")}; G = json.loads(next(Path("/home/minjun_dev/toy-NEO/scripts/arc/lists/cache").glob("grids-base-*.json")).read_text())["unseen"]; rows = []
for t, v in sorted(F.items()):
    ls = believed("training", t, v)
    for g in range(8 if ls else 0):
        s, y = lists_say({"lists": ls}, g, least=LEAST), text(G[t][g]["output"]); r = {"task": t, "length": s["length"], "demos": v["demonstrations"], "share": s["for"] / max(1, s["of"]), "list": s["answer"] == y, "any": y in dict(s["ranked"])}
        if g < 4: V = [text(z) for z, _ in W[t]["votes"][g]] + [None] * 2; o = W[t]["one"][g]; r |= {"one": o is not None and text(o) == y, "first": V[0] == y, "two": y in V[:2], "new": y in two(V[0], V[1], s["answer"])}
        rows.append(r)
def mean(k, rs):
    by = collections.defaultdict(list)
    for r in rs: by[r["task"]].append(r[k])
    m = np.array([np.mean(b) for b in by.values()]); d = m[np.random.default_rng(0).integers(0, len(m), (5000, len(m)))].mean(1); return f"{sum(r[k] for r in rs)}/{len(rs)} = {100 * m.mean():.0f}% ({100 * np.percentile(d, 2.5):.0f} to {100 * np.percentile(d, 97.5):.0f})"
def show(what, rs):
    if rs: f = [r for r in rs if "one" in r]; print(what, "|", len({r["task"] for r in rs}), "tasks | list right", mean("list", rs), "| on the first four: list", mean("list", f), "one piece", mean("one", f), "vote first", mean("first", f), "two of the vote", mean("two", f), "with the list", mean("new", f))
show("all", rows); [show(f"length {n}", [r for r in rows if r["length"] == n]) for n in (1, 2)]; [show(f"{d} demonstrations", [r for r in rows if min(r["demos"], 4) == d]) for d in (2, 3, 4)]
[show(f"share of voices {a} to {b}", [r for r in rows if a <= r["share"] < b]) for a, b in ((0, .5), (.5, .8), (.8, 1), (1, 2))]
by = collections.defaultdict(list); [by[r["task"]].append(r) for r in rows]; n = [sum(r["list"] for r in v) for v in by.values()]; print("tasks by new grids right of 8:", sorted(collections.Counter(n).items())); f = {t: [r for r in v if "one" in r] for t, v in by.items()}
d = {t: sum(r["new"] - r["two"] for r in v) for t, v in f.items()}; print("tasks better with the list", sum(x > 0 for x in d.values()), "worse", sum(x < 0 for x in d.values()), "same", sum(x == 0 for x in d.values()), "| over all 400 tasks, two answers", f"{100 * sum(d.values()) / 4 / 400:+.2f} points if the others stay"); print("worse:", [t for t in d if d[t] < 0])
for n in (1, 2):
    a = collections.defaultdict(lambda: [0, 0])
    for t, v in F.items():
        for l, ok, of in v["tried"]:
            if l == n and of and ok >= of - 1: a[t][0] += of * (ok == of); a[t][1] += of if ok == of else 1
    m = [x / y for x, y in a.values()]; print(f"length {n}: a demonstration left out (not the smallest), asked of the lists that give the others: {sum(x for x, _ in a.values())} of {sum(y for _, y in a.values())} right, {len(a)} tasks, mean over tasks {100 * np.mean(m):.0f}%")
