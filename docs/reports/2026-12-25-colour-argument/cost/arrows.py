"""Ordered pairs that are a table in the rule: named a turns into named b, a into nothing else, and only named colours turn into b. Own pairs and 16 new grids."""
from groups import *
L = json.loads(LISTS.read_text()); out = {}
for t in sorted(L["own"]):
    named, bg = set(P[t]["named"]), P[t]["background"]; to, frm = collections.defaultdict(set), collections.defaultdict(set)
    for p in L["own"][t] + L["unseen"][t]:
        if shape(p["input"]) != shape(p["output"]): continue
        for r, s in zip(p["input"], p["output"]):
            for a, b in zip(r, s):
                if a != b: to[a].add(b); frm[b].add(a)
    v = sorted((a, b) for a in named for b in to[a] & named if to[a] == {b} and frm[b] <= named)
    if v: out[t] = v
c = lambda f: dict(sorted(collections.Counter(f(v) for v in out.values()).items()))  # noqa: E731
print("tasks with a table of ordered pairs", len(out), "| pairs:", c(len)); print({t: v for t, v in out.items()})
print("a is the background in", sum(all(a == P[t]["background"] for a, _ in v) for t, v in out.items()), "| background of the new grids known in", sum(P[t]["background"] is not None for t in P))
(HERE / "arrows.json").write_text(json.dumps(out))
