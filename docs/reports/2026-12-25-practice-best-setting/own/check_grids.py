"""Are the 16 grids a task of lists-new.json new to a run of the best setting? Compared with every training pair, also turned (8 ways) and with its colours renamed, because training shows all of these views.
A pair that is a view of a training pair of ANY task is replaced by a new one from the task's generator, checked by the hand-written rule. Writes data/grids.json {"own", "unseen"} and data/grids-report.json."""
import collections, json, multiprocessing as mp, random, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
import mdl_edit_list as M
HERE = Path(__file__).resolve().parent; OLD = HERE.parents[1] / "colour/acts/lists-new.json"
ASSETS = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_all6_s42/assets")


def named(grids):
    """the grids with the colours renamed in the order in which they come up"""
    name = {}; return tuple(tuple(tuple(name.setdefault(c, len(name)) for c in r) for r in g) for g in grids)


def view(*grids): return hash(min(named([t(g) for g in grids]) for t in M.TURNS))


def views_of(job):
    task, pairs = job; return task, {view(p["input"]) for p in pairs}, {view(p["input"], p["output"]) for p in pairs if p.get("output")}, {json.dumps(p["input"]) for p in pairs}


def fresh(job):
    """new pairs that are no view of a training pair, up to `many`"""
    task, many, have = job; G, V = M.imported("generators", "verifiers"); make, rule = getattr(G, f"generate_{task}"), getattr(V, f"verify_{task}"); out, seen = [], set(have); random.seed(f"new pairs of {task} 25 December")
    for _ in range(6000):
        if len(out) == many: break
        try: p = make(0, 1); x, y = p["input"], p["output"]; good = M.is_grid(x) and M.is_grid(y) and x != y and M.tokens(x) + M.tokens(y) <= 900 and rule(x) == y
        except Exception: continue
        if good and (v := view(x, y)) not in PAIRS and v not in seen and json.dumps(x) not in INPUTS: seen.add(v); out.append({"input": [list(r) for r in x], "output": [list(r) for r in y]})
    return task, out


if __name__ == "__main__":
    lists = json.loads(OLD.read_text()); base = json.loads((ASSETS / "challenges.json").read_text()); rearc = json.loads((ASSETS / "rearc_challenges.json").read_text())
    print("training file:", len(rearc), "tasks,", sum(len(v["train"]) for v in rearc.values()), "generated pairs;", len(base), "tasks in challenges.json", {k: type(v).__name__ for k, v in next(iter(rearc.values())).items()}, flush=True)
    jobs = [(t, v["train"] + v.get("test", [])) for d in (base, rearc) for t, v in d.items()]; alone, PAIRS, INPUTS, by = set(), set(), set(), collections.defaultdict(set)
    with mp.Pool(16) as pool:
        for t, a, b, c in pool.imap_unordered(views_of, jobs, 4): alone |= a; PAIRS |= b; INPUTS |= c; by[t] |= b
    print("views of training pairs", len(PAIRS), "of inputs", len(alone), flush=True)
    n = collections.Counter(); keep = {}
    for t, ps in lists["unseen"].items():
        keep[t] = []
        for p in ps:
            v = view(p["input"], p["output"]); n["pairs"] += 1; n["same input in training"] += json.dumps(p["input"]) in INPUTS; n["a view of a training pair"] += v in PAIRS; n["of a pair of the same task"] += v in by[t]; n["input a view of a training input"] += view(p["input"]) in alone
            if v not in PAIRS and v not in {view(q["input"], q["output"]) for q in keep[t]}: keep[t].append(p)
    print("lists-new.json", dict(n), "| tasks with 16 left", sum(len(v) == 16 for v in keep.values()), flush=True); few = [(t, 16 - len(v), [view(p["input"], p["output"]) for p in v]) for t, v in keep.items() if len(v) < 16]
    with mp.Pool(16) as pool:                                      # forked, so PAIRS and INPUTS are there
        for t, out in pool.imap_unordered(fresh, few): keep[t] += out
    left = {t: len(v) for t, v in keep.items() if len(v) < 16}; made = sum(m for _, m, _ in few) - sum(16 - m for m in left.values())
    print("made anew", made, "for", len(few), "tasks | tasks still short", left)
    V, = M.imported("verifiers"); bad = [t for t, v in keep.items() for p in v if [list(r) for r in getattr(V, f"verify_{t}")(tuple(map(tuple, p["input"])))] != p["output"]]; print("pairs the hand-written rule does not give", len(bad), sorted(set(bad)))
    (HERE / "data/grids.json").write_text(json.dumps({"own": lists["own"], "unseen": keep})); (HERE / "data/grids-report.json").write_text(json.dumps({"counted": dict(n), "made": made, "short": left, "bad": bad}))
