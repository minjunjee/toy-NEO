"""table.py <name ..>    the arms beside each other, from out/<name>.json and out/<name>.measure.json; and A minus B, C on A's halves against C on B's, with intervals drawn over halves"""
import json, sys, os, numpy as np, collections
rng = np.random.default_rng(1); N = sys.argv[1:]; I = json.load(open("made/arms.json"))["parts"]
f = lambda v: "-" if v is None else f"{v[2]:.0f} [{v[3][0]:.0f}, {v[3][1]:.0f}]" + f" ({v[1]})"  # noqa: E731
for n in N:
    if os.path.exists(f"out/{n}.json"):
        d = json.load(open(f"out/{n}.json")); print(f"\n{n}: steps {d['steps']}, training {d.get('training_seconds')} s, questions {d.get('questions')}, peak {d.get('peak_GiB')} GiB")
        for c in d["curve"]: print("  step", c["step"], c["questions"], " | ".join(f"{a} choice {f(v['choice'])} act {f(v['act'])}" for a, v in c["exam"].items()))
        print("  loss", d["loss"][::20])
M = {n: json.load(open(f"out/{n}.measure.json"))["rows"] for n in N if os.path.exists(f"out/{n}.measure.json")}; rows = list(dict.fromkeys(k for m in M.values() for k in m))
for k in rows:
    print("\n==", k)
    for q in dict.fromkeys(q for m in M.values() if k in m for q in m[k]):
        if q == "each half": continue
        for n in M:
            if k in M[n]:
                v = M[n][k].get(q); print(f"   {q[:80]:80} {n:8}", {a: f(b) for a, b in v.items()} if isinstance(v, dict) else f(v) if isinstance(v, list) and len(v) == 6 else v)
def by_class(n, part, form):
    g = collections.defaultdict(lambda: [0, 0])
    for h, (r, t) in M[n][f"{part} {form} alone"]["each half"].items(): c = I[form][int(h)]["class"]; g[c][0] += r; g[c][1] += t
    return np.array([a / b for a, b in g.values()])
def diff(x, y): d = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(5000)]; return round(100 * (x.mean() - y.mean()), 1), [round(100 * float(np.quantile(d, q)), 1) for q in (.025, .975)]
print("\n== differences, points, intervals drawn over halves")
for form in ("choice", "act"):
    if "A" in M and "B" in M: print(form, "A's halves in arm A minus B's halves in arm B", diff(by_class("A", "A", form), by_class("B", "B", form)))
    for n in ("C", "long100"):
        if n in M: print(form, f"in {n}: A's halves minus B's halves", diff(by_class(n, "A", form), by_class(n, "B", form)))
