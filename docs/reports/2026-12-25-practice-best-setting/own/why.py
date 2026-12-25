"""For the reader: on which grids of other tasks does a program that goes far fail? why.py <programs file>. No network."""
import collections, json, pickle, sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; R = pickle.load(open(H / "data/rules.pkl", "rb")); per = json.load(open(sys.argv[1]))["per"]; G = json.load(open(H / "data/grids.json"))["unseen"]
far = [t for t in per if "elsewhere" in per[t] and np.mean(per[t]["elsewhere"]) >= .25]; print(len(far), "programs right on a quarter or more")
rows = []
for t in far:
    own = [p["input"] for p in G[t]]; cells = [len(g) * len(g[0]) for g in own]; black = np.mean([collections.Counter(c for r in g for c in r).most_common(1)[0][0] == 0 for g in own]); cols = [len({c for r in g for c in r}) for g in own]
    for i, ok in zip(per[t]["fixed"], per[t]["elsewhere"]):
        g = R["pool"][i][1]; z = R["table"][t][i]; n = len(g) * len(g[0]); c = collections.Counter(c for r in g for c in r); rows.append(dict(ok=ok, cells=n, out=len(z) * len(z[0]), size_seen=min(cells) <= n <= max(cells), colours_seen=min(cols) <= len(c) <= max(cols), black=c.most_common(1)[0][0] == 0, square=len(g) == len(g[0])))
def show(name, f):
    by = collections.defaultdict(list)
    for r in rows: by[f(r)].append(r["ok"])
    print("  ", name, {k: f"{100 * np.mean(v):.0f}% of {len(v)}" for k, v in sorted(by.items())})
show("cells of the grid", lambda r: next(k for k in (25, 50, 100, 150, 200, 400) if r["cells"] <= k)); show("cells of the answer", lambda r: next(k for k in (25, 50, 100, 200, 400, 900) if r["out"] <= k)); show("size inside what the task itself has", lambda r: r["size_seen"]); show("number of colours inside", lambda r: r["colours_seen"]); show("both", lambda r: (r["size_seen"], r["colours_seen"])); show("commonest colour is black", lambda r: r["black"])
