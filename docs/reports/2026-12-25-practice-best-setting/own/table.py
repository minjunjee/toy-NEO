"""All runs side by side, from the files in out/. No network."""
import collections, json, pickle, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; O = H / "out"; R = pickle.load(open(H / "data/rules.pkl", "rb")); same = R["same"]
RUNS = [p.name[9:-5] for p in sorted(O.glob("programs-*.json"))]
def ci(v, n=4000): b = np.random.default_rng(0); v = np.array(v, float); return f"{100 * v.mean():.1f} [{', '.join(f'{x:.1f}' for x in np.percentile(100 * v[b.integers(0, len(v), (n, len(v)))].mean(1), (2.5, 97.5)))}]"
got = {r: json.loads((O / f"programs-{r}.json").read_text()) for r in RUNS}
both = [t for t in got[RUNS[0]]["per"] if all("elsewhere" in d["per"][t] for d in got.values())]
for r, d in got.items():
    p = d["per"]; asked = [t for t in p if "elsewhere" in p[t]]; far = [t for t in asked if np.mean(p[t]["elsewhere"]) >= .5]
    print(f"1 | {r} | works at home {sum(v['home'] >= 4 for v in p.values())} of {len(p)}: {ci([v['home'] >= 4 for v in p.values()])} | carried out elsewhere {len(far)} of {len(asked)}: {ci([t in far for t in asked])} | right on a grid elsewhere {ci([np.mean(p[t]['elsewhere']) for t in asked])}, best of the task's programs {ci([np.mean(p[t]['best_elsewhere']) for t in asked])}, another task's {ci([np.mean(p[t]['floor']) for t in asked])}\n     ", *far)
true = lambda c: all(m and n >= .75 * m for n, m, _ in c["truth"])  # noqa: E731
for f in sorted(O.glob("lists-*.json")):
    d = json.loads(f.read_text()); T = d["tasks"]; print("2 |", f.name[6:-5], "|", d["programs"], "programs |", len(T), "tasks")
    for name in ("long", "one"):
        for kind in ("one rule after another", "operations by hand", "other"):
            ts = [t for t in T if T[t]["kind"] == kind]; acc = [t for t in ts if T[t][name]]; ok = [t for t in acc if any(c["measure"] >= 4 for c in T[t][name])]; tr = [t for t in ok if any(c["measure"] >= 4 and true(c) for c in T[t][name])]
            print(f"    {'two or three' if name == 'long' else 'one program of another task'} | {kind:24} | {len(ts)} tasks | accepted {len(acc)} | right on the counting grids {len(ok)} | and every step does its owner's rule {len(tr)}", *tr)
for f in sorted(O.glob("operations-*.json")):
    d = json.loads(f.read_text()); print("4 |", d["run"])
    for k, v in d["summary"].items(): print("   ", k, {w: (f"{x['exist']} of {x['operations']} operations", f"{x['exist_kinds']} of {x['kinds']} kinds", x["mean_over_kinds"]) if isinstance(x, dict) else x for w, x in v.items()})
