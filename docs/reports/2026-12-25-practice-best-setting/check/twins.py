"""The 25 tasks of 386: how many different rules? Families: tasks of which one hand-written rule gives the other's pairs, or whose whole rule is the same kind of operation. No network."""
import collections, json, pickle, sys
from pathlib import Path
import numpy as np
O = Path("/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/lists_best/own"); same = pickle.load(open(O / "data/rules.pkl", "rb"))["same"]; whole = pickle.load(open(O / "data/ops.pkl", "rb"))["whole"]
for run in ("rearc_all6_s42", "rearc_s42", "rearc_spliced_off_s42"):
    p = json.loads((O / f"out/programs-neo_on_arc_{run}.json").read_text()); ts = [t for t, v in p["per"].items() if "elsewhere" in v]; far = {t for t in ts if np.mean(p["per"][t]["elsewhere"]) >= .5}
    for name, kinds in (("same rule", False), ("same rule or same kind of operation", True)):
        up = {t: t for t in same}
        def top(t):
            while up[t] != t: t = up[t]
            return t
        for t, s in same.items():
            for u in s: up[top(t)] = top(u)
        if kinds:
            for v in whole.values():
                v = sorted(v); [up.__setitem__(top(a), top(v[0])) for a in v if a in up and v[0] in up]
        fam = collections.defaultdict(list); [fam[top(t)].append(t in far) for t in ts]; g = [(sum(v), len(v)) for v in fam.values()]; b = np.random.default_rng(0).integers(0, len(g), (10000, len(g))); a = np.array(g, float); m = 100 * a[b, 0].sum(1) / a[b, 1].sum(1)
        print(run, name, "|", len(far), "of", len(ts), "tasks =", round(100 * len(far) / len(ts), 1), "interval over families [%.1f, %.1f]" % tuple(np.percentile(m, (2.5, 97.5))), "| families", len(g), "with one that is carried elsewhere", sum(x > 0 for x, _ in g), [sorted(t for t in far if top(t) == f) for f in fam if any(fam[f]) and sum(fam[f]) > 1])
