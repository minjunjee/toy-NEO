"""The 47 training tasks: gain by length and by whether the task is one of those the practised operations were taken from; trivial second answers. No network."""
import collections, json, sys
from pathlib import Path
import numpy as np
SP = Path("/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad"); S = SP / "lists_best/score/out"; A = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training")
G = json.loads((SP / "chain/lists/cache/grids-base-5e1ca03e.json").read_text())["unseen"]; F = json.loads((S / "found-training.json").read_text()); W = {r["task"]: r for r in json.loads((S / "whole-training.json").read_text())}; fam = json.loads((S / "acts.json").read_text())["families"]; hand = json.loads((S / "byhand-training-practised-3.json").read_text())
def say(t, g):
    seen = {c for p in json.loads((A / f"{t}.json").read_text())["train"] for r in p["input"] for c in r}; ls = [(l, [w for w, s in enumerate(l["shown"]) if all(s)]) for l in F[t]["lists"]]; ls = [x for x in ls if len(x[1]) >= 5]
    odd = lambda l: l["acts"][0][0] != "alone" and fam[l["acts"][0][0]]["either"] and len(l["acts"][0][1]) == 2 and not set(l["acts"][0][1]) <= seen
    ls = [x for x in ls if not odd(x[0])] or ls
    if not ls: return None
    n = min(len(l["acts"]) for l, _ in ls); c = collections.Counter(json.dumps(l["answers"][w][g]) for l, good in ls if len(l["acts"]) == n for w in good if l["answers"][w][g]); return n, c.most_common(1)[0][0] if c else None
rows = []
for t in F:
    if say(t, 0) is None: continue
    for g in range(4):
        n, z = say(t, g); y = json.dumps(G[t][g]["output"]); v = [json.dumps(a) for a, _ in W[t]["votes"][g]]; o = W[t]["one"][g] and json.dumps(W[t]["one"][g]); two = lambda s: y in list(dict.fromkeys(x for x in (v[:1] + [s] + v[1:2]) if x))[:2]
        rows.append(dict(t=t, n=n, list=z == y, first=v[:1] == [y], vote=y in v[:2], new=two(z), one=o == y, with_one=two(o), hand=any(k != "late" and l for k, l in hand[t].items())))
def ci(rs, k, m=None):
    by = collections.defaultdict(list); [by[r["t"]].append(r[k] - (r[m] if m else 0)) for r in rs]; x = np.array([np.mean(v) for v in by.values()], float); b = np.random.default_rng(0).choice(x, (10000, len(x))).mean(1); return f"{100*x.mean():.0f} ({100*np.percentile(b,2.5):.0f} to {100*np.percentile(b,97.5):.0f})"
for name, rs in (("all", rows), ("length 1", [r for r in rows if r["n"] == 1]), ("length 2", [r for r in rows if r["n"] == 2]), ("a hand-written practised list exists", [r for r in rows if r["hand"]]), ("none exists", [r for r in rows if not r["hand"]])):
    print(name, "|", len({r["t"] for r in rs}), "tasks", len(rs), "grids | list", ci(rs, "list"), "| vote's first", ci(rs, "first"), "| two vote answers", ci(rs, "vote"), "| first or list", ci(rs, "new"), "| gain", ci(rs, "new", "vote"), "grids", sum(r["new"] - r["vote"] for r in rs), "| the one piece as second", ci(rs, "with_one"), "gain", ci(rs, "with_one", "vote"))
print("training tasks a hand-written practised list of up to 3 writes:", sum(any(k != "late" and l for k, l in v.items()) for v in hand.values()), "| evaluation:", sum(any(k != "late" and l for k, l in v.items()) for v in json.loads((S / "byhand-evaluation-practised-3.json").read_text()).values()))
json.dump(rows, open(Path(__file__).resolve().parent / "out/train_side.json", "w"))
