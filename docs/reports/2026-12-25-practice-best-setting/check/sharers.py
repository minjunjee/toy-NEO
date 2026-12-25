"""18 of 26 steps done by the other task's program: how many different (task, step, owner)? And equal codes, again from the stored programs. No network."""
import collections, itertools, json, pickle, sys
from pathlib import Path
import numpy as np
O = Path("../own"); S = pickle.load(open(O / "data/steps.pkl", "rb"))["tasks"]; same = pickle.load(open(O / "data/rules.pkl", "rb"))["same"]
for run in ("rearc_all6_s42", "rearc_s42"):
    j = json.loads((O / f"out/steps-neo_on_arc_{run}.json").read_text()); rows = j["sharers"]; by = collections.defaultdict(list)
    for t, o, b, share, m, k in rows:
        place = next((s for l in S[t] if len(l) > 1 for s, (a, _) in enumerate(l) if json.dumps(a) == json.dumps(o)), None); by[t, place, b].append((share, k, tuple(map(str, o))))
    best = {k: max(v) for k, v in by.items()}; print(run, "rows", len(rows), "half or more", sum(r[3] >= .5 for r in rows), "| different (task, place, owner)", len(best), "half or more", sum(v[0] >= .5 for v in best.values()), "| different (task, place)", len({k[:2] for k in best}), "half or more by some owner", len({k[:2] for k, v in best.items() if v[0] >= .5}), "| tasks", len({k[0] for k in best}))
    twice = {k: [x[2] for x in v] for k, v in by.items() if len(v) > 1}; print("   counted more than once:", twice)
    per = json.loads((O / f"out/programs-neo_on_arc_{run}.json").read_text())["per"]; ok = {t for t, v in per.items() if v["home"] >= 4}; whole = collections.defaultdict(set); step = collections.defaultdict(set)
    for t, ls in S.items():
        for l in ls:
            for o, _ in l: (whole if len(l) == 1 else step)[json.dumps(o)].add(t)
    pairs = {(a, b) for o in whole for a in whole[o] for b in step.get(o, ()) if a in ok and b in ok and b not in same[a]}; A, B = sorted({a for a, _ in pairs}), sorted({b for _, b in pairs}); eq = lambda a, b: sum(x == y for x, y in zip(per[a]["program"], per[b]["program"])); non = [(a, b) for a in A for b in B if (a, b) not in pairs and a != b and b not in same[a]]
    e = {p: eq(*p) for p in pairs}; ts = sorted({t for p in pairs for t in p}); rng = np.random.default_rng(0); d = []
    for _ in range(3000):
        c = collections.Counter(ts[i] for i in rng.integers(0, len(ts), len(ts))); w = np.array([c[a] * c[b] for a, b in e], float)
        if w.sum(): d.append((w * np.array(list(e.values()))).sum() / w.sum())
    print("   equal codes, whole rule against step:", len(pairs), "pairs", round(np.mean(list(e.values())), 2), "[%.2f, %.2f]" % tuple(np.percentile(d, (2.5, 97.5))), "| pairs with none equal", sum(v == 0 for v in e.values()), "| others", len(non), round(np.mean([eq(*p) for p in non]), 2), sorted(((v, *p) for p, v in e.items() if v), reverse=True))
