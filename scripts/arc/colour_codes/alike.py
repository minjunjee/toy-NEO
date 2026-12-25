"""Are tasks that share their first codes alike by their hand-written solutions? Text, blind label, run; against random groups of the same size and of tasks with the same kind of answer size."""
import ast, collections, itertools, json, math, random, sys
from pathlib import Path
import numpy as np
from groups import groups
from labels import LABEL
HERE = Path("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes"); OWN = json.loads((HERE / "lists-new.json").read_text())["own"]; TASKS = sorted(OWN)
funcs = {}
DSL = {f.name for f in ast.parse(Path("/data/minjun_dev/toy-NEO/arc/re-arc/dsl.py").read_text()).body if isinstance(f, ast.FunctionDef)}
for f in ast.parse(Path("/data/minjun_dev/toy-NEO/arc/re-arc/verifiers.py").read_text()).body:
    if isinstance(f, ast.FunctionDef) and f.name.startswith("verify_"): funcs[f.name[7:]] = {n.id for n in ast.walk(f) if isinstance(n, ast.Name) and n.id in DSL}
n = collections.Counter(w for v in funcs.values() for w in v); weight = {w: math.log(400 / c) for w, c in n.items()}
def text(a, b): u = sum(weight[w] for w in funcs[a] | funcs[b]); return sum(weight[w] for w in funcs[a] & funcs[b]) / u if u else 0.0
REL = json.load(open(HERE / "out/relation.json")) if (HERE / "out/relation.json").exists() else None
OWNREL = json.load(open(HERE / "out/relation-own.json")) if (HERE / "out/relation-own.json").exists() else {}
def relation(a, b):
    """same rule / same act (one colour of the answer replaced) / different: 4 of 8 new grids, or half of the other's own pairs, in either direction"""
    v = [(R.get(f"{x} {y}", [0, 0, None]), n) for x, y in ((a, b), (b, a)) for R, n in ((REL, 8), (OWNREL, len(OWN[y])))]
    return "same rule" if any(2 * r[0] >= n for r, n in v) else "same act" if any(2 * r[1] >= n for r, n in v) else "different"
same_size = {t: all(len(p["input"]) == len(p["output"]) and len(p["input"][0]) == len(p["output"][0]) for p in OWN[t]) for t in TASKS}
T = np.array([[text(a, b) if a != b else np.nan for b in TASKS] for a in TASKS]); LB = np.array([[LABEL[a] == LABEL[b] for b in TASKS] for a in TASKS], float); at = {t: i for i, t in enumerate(TASKS)}
if __name__ == "__main__":
    R = np.array([[relation(a, b) != "different" for b in TASKS] for a in TASKS], float); pool = {s: [at[t] for t in TASKS if same_size[t] == s] for s in (True, False)}
    print("any two tasks: text", round(float(np.nanmean(T)), 3), "label", round((LB.sum() - 400) / (400 * 399), 3), "run", round((R.sum() - 400) / (400 * 399), 4)); result = {}
    for run in ("neo_on_arc_rearc_spliced_off_s42", "neo_on_arc_rearc_s42", "neo_on_arc_base_spliced_off_s42"):
        prog = {t: tuple(p) for t, p in json.load(open(HERE / f"out/programs-{run}.json"))["program"].items()}
        for k in (5, 4, "whole"):
            if k == "whole":
                g = collections.defaultdict(list); [g[p].append(t) for t, p in prog.items()]; g = [v for v in g.values() if len(v) > 1]
            else: g = list(groups(prog, k).values())
            for note, keep in (("all pairs", lambda a, b: True), ("different only", lambda a, b: relation(a, b) == "different")):
                real, rand_a, rand_b, beat = {m: [] for m in "trl"}, {m: [] for m in "trl"}, {m: [] for m in "trl"}, []; pairs_n = 0; rng = np.random.default_rng(1)
                for v in g:
                    ij = [(at[a], at[b]) for a, b in itertools.combinations(v, 2) if (k == "whole" or prog[a] != prog[b]) and keep(a, b)]
                    if not ij: continue
                    pairs_n += len(ij); idx = sorted({i for p in ij for i in p}); where = {i: x for x, i in enumerate(idx)}
                    for m, M in zip("trl", (T, R, LB)): real[m].append(np.mean([M[p] for p in ij]))
                    a_draw = np.array([rng.choice(400, len(idx), replace=False) for _ in range(1000)]); b_draw = []
                    while len(b_draw) < 1000:
                        c = [int(rng.choice(pool[same_size[TASKS[i]]])) for i in idx]
                        if len(set(c)) == len(c): b_draw.append(c)
                    b_draw = np.array(b_draw)
                    for m, M in zip("trl", (T, R, LB)):
                        for store, D in ((rand_a, a_draw), (rand_b, b_draw)):
                            w = np.mean([M[D[:, where[i]], D[:, where[j]]] for i, j in ij], 0); store[m].append(np.nanmean(w))
                            if store is rand_b and m == "t": beat.append(np.mean(real["t"][-1] > w) + .5 * np.mean(real["t"][-1] == w))
                if not real["t"]: continue
                line = f"{run[11:]:22} first {k} {note:15} groups {len(real['t']):3} pairs {pairs_n:3}"
                for m, name in zip("tlr", ("text", "label", "run")):
                    d = np.array(real[m]) - np.array(rand_b[m]); boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; lo, hi = np.percentile(boot, (2.5, 97.5))
                    line += f" | {name} {np.mean(real[m]):.3f} random(a) {np.mean(rand_a[m]):.3f} random(b) {np.mean(rand_b[m]):.3f} more by {d.mean():.3f} [{lo:.3f}, {hi:.3f}]"
                    result[f"{run} | {k} | {note} | {name}"] = [len(d), pairs_n, float(np.mean(real[m])), float(np.mean(rand_a[m])), float(np.mean(rand_b[m])), float(d.mean()), float(lo), float(hi)]
                print(line, "| a real group beats a random one (b) by text in", round(float(np.mean(beat)), 2))
    json.dump(result, open(HERE / "out/alike.json", "w"), indent=0)
