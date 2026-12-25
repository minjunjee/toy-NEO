"""What are the lists worth on new grids of the training tasks? For choosing the rule; no evaluation task is read.
weigh.py <found file> [least ways] [shortest|all]     needs out/found-<file>.json and out/whole-<file>.json (vote.py)"""
import collections, json, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from pooled import *
name, least, shortest = sys.argv[1], int((sys.argv[2:] + ["1"])[0]), (sys.argv[3:] + ["shortest"])[0] == "shortest"
found, whole = load(f"found-{name}"), {r["task"]: r for r in load(f"whole-{name}")}; G = json.loads(next(Path("/home/minjun_dev/toy-NEO/scripts/arc/lists/cache").glob("grids-base-*.json")).read_text())["unseen"]
rows = []
for t, v in sorted(found.items()):
    if t not in whole or not any(right_ways(l) >= least for l in v["lists"]): continue
    for g in range(len(whole[t]["votes"])):
        s, y, vs = lists_say(v, g, least=least, shortest=shortest), text(G[t][g]["output"]), [(text(z), n) for z, n in whole[t]["votes"][g]]; top = [z for z, _ in vs[:2]]
        rows.append({"task": t, "grid": g, "length": s["length"], "share": s["for"] / max(s["of"], 1), "voices": s["of"], "lists": s["lists"], "all lists": s["all lists"], "demos": v["demonstrations"], "list": s["answer"] == y, "any": y in [a for a, _ in s["ranked"]], "none": s["answer"] is None,
                     "one": whole[t]["one"][g] is not None and text(whole[t]["one"][g]) == y, "first": top[:1] == [y], "second": top[1:] == [y], "voted": y in [z for z, _ in vs], "in two": s["answer"] in top, "is first": top[:1] == [s["answer"]], "first share": vs[0][1] / 80 if vs else 0, "second share": vs[1][1] / 80 if len(vs) > 1 else 0})
def interval(f, rs, draws=2000):
    by = collections.defaultdict(list)
    for r in rs: by[r["task"]].append(f(r))
    k, rng = [np.mean(b) for b in by.values()], np.random.default_rng(0); m = [np.mean([k[i] for i in rng.integers(0, len(k), len(k))]) for _ in range(draws)]; return f"{100 * np.mean(k):.0f}% ({100 * np.percentile(m, 2.5):.0f} to {100 * np.percentile(m, 97.5):.0f})"
def show(what, rs):
    if not rs: return
    print(f"{what}: {len({r['task'] for r in rs})} tasks, {len(rs)} grids | list", interval(lambda r: r["list"], rs), "| one piece", interval(lambda r: r["one"], rs), "| vote 1st", interval(lambda r: r["first"], rs), "| either of two", interval(lambda r: r["first"] or r["second"], rs), "| list as 2nd", interval(lambda r: r["first"] or r["list"], rs), "| list as 1st, vote's 1st as 2nd is the same count")
if __name__ == "__main__":
    show("all", rows)
    for n in (1, 2, 3): show(f"length {n}", [r for r in rows if r["length"] == n])
    for a, b in ((0, .5), (.5, .8), (.8, 1), (1, 2)): show(f"share of voices {a} to {b}", [r for r in rows if a <= r["share"] < b])
    for d in (2, 3, 4): show(f"{d} demonstrations" + (" or more" if d == 4 else ""), [r for r in rows if r["demos"] == d or d == 4 and r["demos"] > 4])
    new = [r for r in rows if not r["in two"] and not r["none"]]; show("the list says something the two vote answers do not", new); print("   among these right: the list", sum(r["list"] for r in new), "the vote's second", sum(r["second"] for r in new), "the first", sum(r["first"] for r in new), "of", len(new))
    print("the list says the same as the first", sum(r["is first"] for r in rows), "right", sum(r["is first"] and r["list"] for r in rows), "| as the second", sum(r["in two"] and not r["is first"] for r in rows), "right", sum(r["in two"] and not r["is first"] and r["list"] for r in rows))
    for t in sorted({r["task"] for r in rows}): rs = [r for r in rows if r["task"] == t]; print(t, "length", rs[0]["length"], "demos", rs[0]["demos"], "voices", rs[0]["voices"], "lists", rs[0]["all lists"], "| list", sum(r["list"] for r in rs), "any", sum(r["any"] for r in rs), "share", round(np.mean([r["share"] for r in rs]), 2), "| one", sum(r["one"] for r in rs), "first", sum(r["first"] for r in rs), "two", sum(r["first"] or r["second"] for r in rs), "voted at all", sum(r["voted"] for r in rs), "of", len(rs), "| first share", round(np.mean([r["first share"] for r in rs]), 2), "ways", [right_ways(l) for l in found[t]["lists"]][:4], found[t]["lists"][0]["acts"])
