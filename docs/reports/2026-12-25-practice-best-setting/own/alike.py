"""Question 3, without a network: do tasks with different rules that share an operation as a step write programs that are alike? alike.py <programs file>     Equal codes at the same place, of 6, mean over the programs that the pairs of both tasks write."""
import ast, collections, itertools, json, pickle, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import numpy as np, kinds
H = Path(__file__).resolve().parent; R = pickle.load(open(H / "data/rules.pkl", "rb")); same = R["same"]; S = pickle.load(open(H / "data/steps.pkl", "rb"))["tasks"]; L = json.load(open(H / "data/grids.json"))["own"]
per = json.load(open(sys.argv[1]))["per"]; T = [t for t in sorted(per) if per[t]["home"] >= 4]; size = {t: all(len(p["input"]) == len(p["output"]) and len(p["input"][0]) == len(p["output"][0]) for p in L[t]) for t in T}
hot = {t: np.zeros((6, 512)) for t in T}
for t in T:
    n = sum(m for _, m in per[t]["pairs"])
    for d, m in per[t]["pairs"]: hot[t][range(6), d] += m / n
E = np.stack([hot[t].ravel() for t in T]); E = E @ E.T; at = {t: i for i, t in enumerate(T)}; other = lambda a, b: b not in same[a]  # noqa: E731
kindset = {t: [{kinds.general(o) for o, _ in l} for l in S[t]] for t in S if t in at}; many = {t: min(len(l) for l in S[t]) for t in S}
share = lambda a, b: bool(set().union(*kindset[a]) & set().union(*kindset[b]))  # noqa: E731


def compare(yes, no, name, draws=1000):
    """mean over pairs, and the interval when tasks are drawn again: a pair weighs as often as both of its tasks were drawn"""
    if not yes: print(f"{name}: no pairs"); return
    r = np.random.default_rng(0); v = [np.array([[at[a], at[b]] for a, b in s]) for s in (yes, no)]; m = [E[s[:, 0], s[:, 1]] for s in v]; out = []
    for _ in range(draws): w = np.bincount(r.integers(0, len(T), len(T)), minlength=len(T)); k = [w[s[:, 0]] * w[s[:, 1]] for s in v]; out += [np.average(m[0], weights=k[0]) - np.average(m[1], weights=k[1])] if k[0].sum() and k[1].sum() else []
    print(f"{name}: {len(yes)} pairs of {len({t for p in yes for t in p})} tasks share it, {m[0].mean():.2f} of 6 codes equal; {len(no)} pairs that do not, {m[1].mean():.2f}; more by {m[0].mean() - m[1].mean():.2f} [{np.percentile(out, 2.5):.2f}, {np.percentile(out, 97.5):.2f}]")


print(sys.argv[1], "| tasks whose program works", len(T), "| with steps found by hand", len(kindset))
pairs = [(a, b) for a, b in itertools.combinations(sorted(kindset), 2) if other(a, b)]; no = [(a, b) for a, b in pairs if not share(a, b)]
for name, f in (("both rules are the one operation", lambda a, b: many[a] == many[b] == 1), ("one is the operation, the other has it as a step", lambda a, b: min(many[a], many[b]) == 1 < max(many[a], many[b])), ("both have it as a step", lambda a, b: min(many[a], many[b]) > 1)):
    yes = [(a, b) for a, b in pairs if share(a, b) and f(a, b)]; compare(yes, [(a, b) for a, b in no if f(a, b)], name); compare([p for p in yes if size[p[0]] == size[p[1]]], [(a, b) for a, b in no if f(a, b) and size[a] == size[b]], "   the same, only pairs that both keep or both change the size of the grid")
    print("      ", " ".join(f"{a}-{b}:{E[at[a], at[b]]:.1f}" for a, b in sorted(yes, key=lambda p: -E[at[p[0]], at[p[1]]])[:14]))
calls = {f.name[7:]: {n.id for n in ast.walk(f) if isinstance(n, ast.Name)} for f in ast.parse(Path("/data/minjun_dev/toy-NEO/arc/re-arc/verifiers.py").read_text()).body if isinstance(f, ast.FunctionDef)}; has = collections.defaultdict(set)
for t in T: [has[n].add(t) for n in calls[t] if not (n[0] == "x" and n[1:].isdigit())]
allp = [(a, b) for a, b in itertools.combinations(T, 2) if other(a, b) and size[a] == size[b]]; print("by a function in the hand-written solutions, only pairs that both keep or both change the size:")
for names in (("hmirror", "vmirror"), ("rot90", "rot180", "rot270", "dmirror", "cmirror"), ("subgrid",), ("upscale",), ("downscale",), ("hconcat", "vconcat"), ("switch",), ("gravitate",), ("shoot",), ("connect",), ("outbox",), ("inbox",), ("delta",), ("holes",), ("underfill",), ("compress",), ("trim",), ("hsplit", "vsplit"), ("move",), ("cover",), ("neighbors", "dneighbors"), ("replace",), ("box",), ("backdrop",)):
    g = set().union(*(has[n] for n in names))
    if len(g) > 3: compare([(a, b) for a, b in allp if a in g and b in g], [(a, b) for a, b in allp if (a in g) != (b in g)], f"   {'/'.join(names)}", 300)
