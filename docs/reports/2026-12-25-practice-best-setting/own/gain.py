"""From the list searches: does a list solve what one piece does not, and with how many tasks do its programs come into use? No network."""
import collections, json, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
for f in sorted((H / "out").glob("lists-*.json")):
    T = json.load(open(f))["tasks"]; true = lambda c: all(m and n >= .75 * m for n, m, _ in c["truth"]); print(f.name, len(T))  # noqa: E731
    good = {t: c for t, v in T.items() for c in [next((c for c in v["long"] if c["measure"] >= 4 and true(c)), None)] if c}; r = np.random.default_rng(0); x = np.array([t in good for t in T]); print("  true lists", len(good), "interval", np.percentile(x[r.integers(0, len(x), (4000, len(x)))].sum(1), (2.5, 97.5)))
    print("  one piece fails on the counting grids (under 4 of 8):", sum(v["plain"][1] < 4 for v in T.values()), "| the first accepted list of two or more is right there:", {t: (v["plain"], v["long"][0]["judge"], v["long"][0]["measure"], true(v["long"][0])) for t, v in T.items() if v["plain"][1] < 4 and v["long"] and v["long"][0]["measure"] >= 4}, "| one program of another task is right there:", {t: (v["plain"], v["one"][0]["judge"], v["one"][0]["measure"]) for t, v in T.items() if v["plain"][1] < 4 and v["one"] and v["one"][0]["measure"] >= 4})
    use = collections.defaultdict(set); [use[tuple(d)].add(t) for t, c in good.items() for d in c["codes"]]; print("  programs in true lists", len(use), "| used by two or more tasks", sum(len(v) > 1 for v in use.values()), "| tasks that share one with another task", len({t for v in use.values() if len(v) > 1 for t in v}))
    print("  first accepted list of two or more: counting right", sum(v["long"][0]["measure"] for v in T.values() if v["long"]), "of", 8 * sum(bool(v["long"]) for v in T.values()))
