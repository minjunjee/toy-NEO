"""Steps of the lists found by hand: is a step that is the whole rule of some other task more often done by another task's program than a step that is only ever a part? parts.py <steps file>. No network."""
import json, pickle, sys, collections
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import kinds, numpy as np
H = Path(__file__).resolve().parent; S = pickle.load(open(H / "data/steps.pkl", "rb"))["tasks"]; same = pickle.load(open(H / "data/rules.pkl", "rb"))["same"]; O = pickle.load(open(H / "data/ops.pkl", "rb"))
whole = collections.defaultdict(set)
for t, ls in S.items():
    for l in ls:
        if len(l) == 1: whole[kinds.general(l[0][0])].add(t)
for k, v in O["whole"].items(): whole[k] |= v
tup = lambda o: tuple(o)  # noqa: E731
rows = collections.defaultdict(list)
for t, v in json.load(open(sys.argv[1]))["reach"]["tasks"].items():
    for share, who, o in v: rows[bool(whole[kinds.general(tup(o))] - set(same[t]))].append((share, t, o, who[:2]))
r = np.random.default_rng(0)
for k, name in ((True, "the step is, but for colour and direction, the whole rule of another task"), (False, "it is only ever a part")):
    v = rows[k]; ts = sorted({t for _, t, *_ in v}); by = collections.defaultdict(list); [by[t].append(s >= .5) for s, t, *_ in v]
    b = [np.mean(np.concatenate([by[ts[i]] for i in r.integers(0, len(ts), len(ts))])) for _ in range(2000)]
    print(f"{name}: {len(v)} steps of {len(ts)} tasks, done on half of the true grids or more by a program of a task with another rule: {sum(s >= .5 for s, *_ in v)} = {100 * np.mean([s >= .5 for s, *_ in v]):.0f}% [{100 * np.percentile(b, 2.5):.0f}, {100 * np.percentile(b, 97.5):.0f}]")
    for s, t, o, w in sorted(v, key=lambda x: -x[0]): print("    ", f"{s:.0%}", t, o, w) if s >= .5 else None
