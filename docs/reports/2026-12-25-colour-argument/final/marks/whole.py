"""Mark 8: does the program of a task A do A's rule on the grids of a task B, or whatever B's grids ask for? After the measurement behind acts.md of 2026-12-25.

    ./run.sh <run> whole.py          -> out/whole-<run>.json

Pairs of tasks with other rules, both with programs that work, whose first four codes are the same (cosine 0.9 or more counts as the same): what the shared codes do is asked where they are shared.
What A's rule gives on B's grids is worked out by A's hand-written solution; only grids where it gives a grid that is neither the input nor B's own answer are asked. Counted: pairs right on half of these or more.
Beside it: A's program on small grids of 12 unrelated tasks, as a share of the grids. A's program is A's codes with A's own colours.
"""
import itertools, random, time
from net import *
from alike import relation
from solutions import ask as solved
t0, flat, by = time.time(), [(t, p) for t in TASKS for p in OWN[t]], collections.defaultdict(list)
for (t, _), p in zip(flat, read([p for _, p in flat])): by[t].append(p)
prog = {}
for t, v in by.items(): codes = torch.stack([p["codes"] for p in v]); prog[t] = v[int((codes[:, None] == codes[None]).sum((1, 2)).argmax())]
keys = [(t, n) for t in TASKS for n in range(16)]; ok = dict(zip(keys, right([([prog[t]], NEW[t][n]["input"], NEW[t][n]["output"]) for t, n in keys]))); works = [t for t in TASKS if sum(ok[t, n] for n in range(8, 16)) >= 4]
alike = lambda a, b: near[prog[a]["codes"], prog[b]["codes"]].tolist()  # noqa: E731
rng = random.Random(5); every = [p for p in itertools.permutations(works, 2) if relation(*p) == "different"]; groups = {"the same first codes": [p for p in every if all(alike(*p)[:4])]}
groups["other first codes"] = rng.sample([p for p in every if not all(alike(*p)[:4])], min(600, len(every)))
result = dict(run=NAME, works=len(works)); asked = [(g, a, b, q) for g, v in groups.items() for a, b in v for q in NEW[b][8:]]; items, names = [], []
for (g, a, b, q), w in zip(asked, solved([(a, q["input"]) for _, a, _, q in asked])):
    items.append(([prog[a]], q["input"], q["output"])); names.append((g, a, b, "B's own answer"))
    if w and w not in (q["input"], q["output"]): items.append(([prog[a]], q["input"], w)); names.append((g, a, b, "A's rule"))
got = collections.defaultdict(list)
for k, v in zip(names, right(items)): got[k].append(v)
for g in groups:
    for what in ("A's rule", "B's own answer"):
        half = {(tuple(sorted((a, b))), a): float(np.mean(v) >= 0.5) for (h, a, b, w), v in got.items() if (h, w) == (g, what)}         # the two orders of a pair are drawn together
        result[f"{g}: {what}, pairs with half or more"] = over_tasks(half) if half else dict(n=0)
small, jobs = [(t, q["input"]) for t in TASKS for q in NEW[t][:8] if len(q["input"]) * len(q["input"][0]) <= 200], []
for a in works: jobs += [(a, t, x) for t, x in random.Random(f"foreign {a}").sample(small, min(60, len(small)))]
items, names, count = [], [], collections.Counter()
for (a, t, x), w in zip(jobs, solved([(a, x) for a, _, x in jobs])):
    if w and w != x and a != t and count[a] < 12 and relation(a, t) == "different": count[a] += 1; items.append(([prog[a]], x, w)); names.append((a, count[a]))
result["unrelated grids: A's rule, grids right"] = over_tasks(dict(zip(names, right(items))))
result["seconds"] = round(time.time() - t0); (OUT / f"whole-{NAME}.json").write_text(json.dumps(result, indent=1)); print(json.dumps(result, indent=1))
