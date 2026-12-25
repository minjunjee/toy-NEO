"""Mark 7: how many of ARC's 400 training tasks are written in parts that other tasks use, by what the parts DO. After scripts/arc/colour_codes/table.py, for runs with and without a colour beside the codes.

    ./run.sh <run> parts.py          again and again until it says done (it keeps what it asked); -> out/parts-<run>.json

A task T counts if codes 1..k of a task A and k+1..6 of a task C, both with another rule than T, together solve T (4 of 8 counting grids), while the whole program of neither does, and while of all other tasks' fronts (backs)
at most one in ten does it with T's own back (front). A and C are chosen on 8 other grids. k = 4 or 5. The colours beside the codes are always T's own: a colour is given to all tasks and is never a shared piece.
The mark is the number of tasks without those that paint a colour no input shows: today those are written as "an act" and "a colour code", which a colour beside the codes would give for nothing.
"""
import pickle, random, time
from net import *
from alike import relation
t0, MOST = time.time(), 1500                                 # seconds; run.sh stops at 1740
flat, by = [(t, p) for t in TASKS for p in OWN[t]], collections.defaultdict(list)
for (t, _), p in zip(flat, read([p for _, p in flat])): by[t].append(p)
prog, own_picks = {}, {}
for t, v in by.items():                                     # the pair's program that agrees most with the others
    codes = torch.stack([p["codes"] for p in v]); i = int((codes[:, None] == codes[None]).sum((1, 2)).argmax()); prog[t] = tuple(codes[i].tolist()); own_picks[t] = v[i]["picks"].tolist() if COLOUR else [NONE] * 6
KEEP = OUT / f"seen-{NAME}.pkl"; seen = pickle.loads(KEEP.read_bytes()) if KEEP.exists() else {}


def ask(todo):
    """{(task, codes, grid)}: is the grid answered by these codes beside the task's own colours? Asked once and kept."""
    todo = [x for x in dict.fromkeys(todo) if x not in seen]
    for i in range(0, len(todo), 20000):
        part = todo[i: i + 20000]; handed = put_together([p for _, p, _ in part], [own_picks[t] for t, _, _ in part])
        for x, v in zip(part, right([([h], NEW[x[0]][x[2]]["input"], NEW[x[0]][x[2]]["output"]) for h, x in zip(handed, part)])): seen[x] = v
        KEEP.write_bytes(pickle.dumps(seen)); print(f"    {round(time.time() - t0)} s, {i + len(part)} of {len(todo)}", flush=True)
        if time.time() - t0 > MOST: sys.exit("NOT FINISHED, run again")


ask([(t, prog[t], n) for t in TASKS for n in range(16)])
good = lambda t, p, a, b: sum(seen[t, p, n] for n in range(a, b)) >= 4  # noqa: E731
works = [t for t in TASKS if good(t, prog[t], 0, 8) and good(t, prog[t], 8, 16)]; area = lambda q: sum(len(q[k]) * len(q[k][0]) for k in q)  # noqa: E731
first = {t: min((n for n in range(8) if seen[t, prog[t], n]), key=lambda n: area(NEW[t][n])) for t in works}
print(f"{len(works)} tasks that work, {len(set(prog.values()))} different programs", flush=True)


def solving(cands):
    """[(task, codes)] -> those right on 4 of the 8 choosing grids; the smallest grid that the task's own program does is asked first"""
    ask([(t, p, first[t]) for t, p in cands]); left = [(t, p) for t, p in dict.fromkeys(cands) if seen[t, p, first[t]]]; ask([(t, p, n) for t, p in left for n in range(8)]); return {(t, p) for t, p in left if good(t, p, 0, 8)}


def rough(cands):
    """[((task, side, x), codes)] -> which other tasks' parts do it. If more than 100 pass the first grid, 40 of them are asked on all 8; if by them more than 60 would do it, the part is not needed and the rest is not asked."""
    ask([(k[0], p, first[k[0]]) for k, p in cands]); left, out = collections.defaultdict(list), {}
    for k, p in cands:
        if seen[k[0], p, first[k[0]]]: left[k[:2]].append((k[2], p))
    some = {k: random.Random(str(k)).sample(v, 40) if len(v) > 100 else v for k, v in left.items()}; ask([(k[0], p, n) for k, v in some.items() for _, p in v for n in range(8)])
    more = {k for k, v in left.items() if len(v) > 100 and np.mean([good(k[0], p, 0, 8) for _, p in some[k]]) * len(v) <= 60}; ask([(k[0], p, n) for k in more for _, p in left[k] for n in range(8)])
    for k, v in left.items(): out[k] = [x for x, p in v if good(k[0], p, 0, 8)] if len(v) <= 100 or k in more else [x for x, _ in v]
    return out


whole, final = solving([(t, prog[x]) for t in works for x in TASKS if x != t]), {}
for k in (4, 5):
    got = rough([((t, "front", x), prog[x][:k] + prog[t][k:]) for t in works for x in TASKS if x != t] + [((t, "back", x), prog[t][:k] + prog[x][k:]) for t in works for x in TASKS if x != t])
    final.update({(t, k): (got.get((t, "front"), []), got.get((t, "back"), [])) for t in works})
couples = {}
for (t, k), sides in final.items():
    if max(map(len, sides)) > 40: continue                  # a part that one in ten other tasks can stand in for is not needed
    a, c = ([x for x in side if relation(t, x) == "different" and (t, prog[x]) not in whole] for side in sides)
    v = [(x, y) for x in a for y in c if x != y and prog[x][:k] + prog[y][k:] not in (prog[x], prog[y])]; couples[t, k] = random.Random(f"{t} {k}").sample(v, min(12, len(v)))
ask([(t, p, n) for (t, k), v in couples.items() for a, c in v for p in (prog[a][:k] + prog[c][k:], prog[a], prog[c]) for n in range(16)])
found = {}
for (t, k), v in couples.items():
    for a, c in sorted(v, key=lambda ac: -sum(seen[t, prog[ac[0]][:k] + prog[ac[1]][k:], n] for n in range(8)))[:1]:
        p = prog[a][:k] + prog[c][k:]
        if good(t, p, 0, 8) and good(t, p, 8, 16) and not good(t, prog[a], 8, 16) and not good(t, prog[c], 8, 16): found.setdefault(t, []).append((k, a, c, p == prog[t]))
new = {t for t in TASKS if set.intersection(*(of(p["output"]) for p in OWN[t] + NEW[t])) - set().union(*(of(p["input"]) for p in OWN[t] + NEW[t]))}
mark = sorted(set(found) - new)
result = {"run": NAME, "tasks that work": len(works), "different programs": len(set(prog.values())), "written in parts of tasks with other rules": len(found), "of them painting a colour no input shows": len(set(found) & new),
          "mark 7: the others": len(mark), "of 400, 95%": over_tasks({(t,): t in mark for t in TASKS}), "which": {t: found[t] for t in mark}, "asked": len(seen)}
(OUT / f"parts-{NAME}.json").write_text(json.dumps(result | {"program": prog, "picks": own_picks}, indent=1)); print(json.dumps(result, indent=1)); print("done")
