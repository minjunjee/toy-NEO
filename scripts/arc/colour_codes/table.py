"""How much of ARC is written in shared parts, counted by what the programs DO, not by equal code numbers.
A task T counts if a program put together from two other tasks, places 1..k of A and k+1..6 of C, both with ANOTHER RULE than T, solves T (4 of 8 counting grids), while neither A's nor C's own whole program solves T, and while
of all other tasks' fronts (backs) at most one in ten does it with T's own back (front). A and C are chosen on 8 other grids. k = 4 or 5. The exact count of the third colleague asks for equal code numbers instead."""
from mine import *
r = Mine(sys.argv[1]); t0 = time.time(); K = [int(k) for k in (sys.argv[2] if len(sys.argv) > 2 else "4")]
flat = [(t, p) for t in TASKS for p in OWN[t]]; by = collections.defaultdict(list)
for (t, _), c in zip(flat, r.read([p for _, p in flat])): by[t].append(c)
prog = {t: tuple(int(x) for x in medoid(np.stack(v))) for t, v in by.items()}
every = [(t, n, q) for t in TASKS for n, q in enumerate(NEW[t])]; ok = r.check([(q["input"], q["output"], prog[t]) for t, n, q in every]); right = collections.defaultdict(list)
for (t, n, _), v in zip(every, ok): right[t].append(bool(v))
works = [t for t in TASKS if sum(right[t][:8]) >= 4 and sum(right[t][8:]) >= 4]; w16 = [t for t in TASKS if sum(right[t][8:]) >= 4]; print("==", r.tag, "| programs", len(set(prog.values())), "| works on the counting grids", len(w16), "| and on the choosing grids", len(works), flush=True)
area = lambda q: len(q["input"]) * len(q["input"][0]) + len(q["output"]) * len(q["output"][0])
first = {t: min((n for n in range(8) if right[t][n]), key=lambda n: area(NEW[t][n])) for t in works}
import pickle; KEEP = OUT / f"seen-{r.tag}.pkl"; seen = pickle.load(open(KEEP, "rb")) if KEEP.exists() else {}
def ask(todo):
    """{(t, program, n)} -> asked once"""
    todo = [x for x in dict.fromkeys(todo) if x not in seen]
    for i in range(0, len(todo), 40000):                                                  # kept on disk, so that a run stopped by the 30 minutes goes on where it was
        part = todo[i: i + 40000]
        for x, v in zip(part, r.check([(NEW[t][n]["input"], NEW[t][n]["output"], p) for t, p, n in part])): seen[x] = bool(v)
        pickle.dump(seen, open(KEEP, "wb")); print("    ", i + len(part), "of", len(todo), round(time.time() - t0), "s", flush=True)
        if time.time() - t0 > 1500: sys.exit("NOT FINISHED, run again")
def solving(cands):
    """[(t, program)] -> those right on at least 4 of the 8 choosing grids; the smallest grid that T's own program does is asked first"""
    cands = list(dict.fromkeys(cands)); ask([(t, p, first[t]) for t, p in cands]); left = [(t, p) for t, p in cands if seen[t, p, first[t]]]; ask([(t, p, n) for t, p in left for n in range(8)]); return {(t, p) for t, p in left if sum(seen[t, p, n] for n in range(8)) >= 4}
def rough(cands):
    """[((t, side, x), program)]: which parts of other tasks do T's work. The smallest grid first. If more than 100 other tasks pass it, 40 of them are asked on the 8 grids; if by them more than 60 would do it, the part is not needed and the rest is not asked."""
    ask([(k[0], p, first[k[0]]) for k, p in cands]); left = collections.defaultdict(list); [left[k[:2]].append((k[2], p)) for k, p in cands if seen[k[0], p, first[k[0]]]]; good = {}
    good4 = lambda t, p: sum(seen[t, p, n] for n in range(8)) >= 4
    some = {k: (random.Random(str(k)).sample(v, 40) if len(v) > 100 else v) for k, v in left.items()}; ask([(t, p, n) for (t, _), v in some.items() for _, p in v for n in range(8)])
    more = [k for k in left if len(left[k]) > 100 and np.mean([good4(k[0], p) for _, p in some[k]]) * len(left[k]) <= 60]; ask([(k[0], p, n) for k in more for _, p in left[k] for n in range(8)])
    for k, v in left.items(): good[k] = [x for x, p in v if good4(k[0], p)] if len(v) <= 100 or k in more else [x for x, _ in v]
    return good
whole = solving([(t, prog[x]) for t in works for x in TASKS if x != t]); print("  whole programs asked", round(time.time() - t0), "s", flush=True); final = {}
for k in K:
    good = rough([((t, "front", x), prog[x][:k] + prog[t][k:]) for t in works for x in TASKS if x != t] + [((t, "back", x), prog[t][:k] + prog[x][k:]) for t in works for x in TASKS if x != t]); print("  k", k, "parts asked", round(time.time() - t0), "s", flush=True)
    for t in works: final[t, k] = dict(front=good.get((t, "front"), []), back=good.get((t, "back"), []))
pairs = {}
for (t, k), v in final.items():
    if len(v["front"]) > 40 or len(v["back"]) > 40: continue                              # a part that one in ten other tasks can stand in for is not needed
    for kind in ("strict", "loose"):
        A = [x for x in v["front"] if (relation(t, x) == "different" or (kind == "loose" and relation(t, x) == "same act")) and (t, prog[x]) not in whole]; C = [x for x in v["back"] if relation(t, x) == "different" and (t, prog[x]) not in whole]
        rng = random.Random(f"{t} {k}"); pr = [(a, c) for a in A for c in C if prog[a][:k] + prog[c][k:] not in (prog[a], prog[c]) and a != c]; pairs[t, k, kind] = rng.sample(pr, min(12, len(pr)))
ask([(t, prog[a][:k] + prog[c][k:], n) for (t, k, kind), v in pairs.items() for a, c in v for n in range(16)]); ask([(t, prog[x], n) for (t, k, kind), v in pairs.items() for ac in v for x in ac for n in range(16)])
done, need = {}, {}
for (t, k, kind), v in pairs.items():
    s = lambda p, a, b: sum(seen[t, p, n] for n in range(a, b)); v = sorted(v, key=lambda ac: -s(prog[ac[0]][:k] + prog[ac[1]][k:], 0, 8))
    for a, c in v[:1]:
        p = prog[a][:k] + prog[c][k:]
        if s(p, 0, 8) >= 4 and s(p, 8, 16) >= 4 and s(prog[a], 8, 16) < 4 and s(prog[c], 8, 16) < 4: done.setdefault((kind, t), []).append((k, a, c, s(p, 8, 16), p == prog[t], len(final[t, k]["front"]), len(final[t, k]["back"])))
paint = {}
for t in TASKS:
    ev = OWN[t] + NEW[t]; c = set.intersection(*[of(p["output"]) for p in ev]) - set().union(*[of(p["input"]) for p in ev]); paint[t] = sorted(c)
out = {"run": r.tag, "works": w16, "prog": prog, "right": right}
for kind in ("strict", "loose"):
    ts = sorted(t for x, t in done if x == kind); m, ci = interval([t in ts for t in TASKS]); new = [t for t in ts if paint[t]]
    exact = [t for t in ts if any(x[4] for x in done[kind, t])]
    out[kind] = {t: done[kind, t] for t in ts}; print(f"  {kind}: {len(ts)} = {100 * m:.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}] of 400 | of them paint a colour no input holds {len(new)}, others {len(ts) - len(new)} | the put-together program equals the task's own {len(exact)} | labels", dict(collections.Counter(LABEL[t] for t in ts)), "| the others:", [(t, LABEL[t], done[kind, t][0][1:3]) for t in ts if not paint[t]], flush=True)
bk = {t: [x for x in final[t, k]["back"]] for t in works for k in K[:1]}; n_front = [len(final[t, K[0]]["front"]) for t in works]; n_back = [len(final[t, K[0]]["back"]) for t in works]
print("  k", K[0], "| other tasks whose front does it, median", int(np.median(n_front)), "| whose back does it, median", int(np.median(n_back)), "| back free (more than 40 of 399 do it)", sum(x > 40 for x in n_back), "| front free", sum(x > 40 for x in n_front), "of", len(works), "| seconds", round(time.time() - t0))
json.dump(out | {"front, back": {f"{t} {k}": [v["front"], v["back"]] for (t, k), v in final.items()}, "paint": paint}, open(OUT / f"table-{r.tag}.json", "w"))
