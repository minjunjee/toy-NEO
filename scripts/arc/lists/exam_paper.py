"""Writes the paper of the exam "does a practised program mean the same on tasks never met, alone and in a row?" once, on the CPU, before any run is asked. The same paper is asked of every run (exam.py).
usage: exam_paper.py <folder with ops.py, bank.py, kinds.py, bank_practice.py of the best setting> <lists_ceiling.py's folder of BARC tasks> <its search result .pkl> <out folder>       about 10 minutes with 12 processes

Grids, INPUTS of demonstrations only; the outputs that the tasks themselves have are never read here, except the shown pairs of BARC tasks in `real`. Four places:
  evaluation   the 400 ARC-AGI-1 evaluation tasks. Test pairs are not read, neither their inputs nor their outputs
  barc         BARC tasks that no run here was trained on and that share no pair with a training task: never met by anybody, so the place where also a run that had the evaluation tasks in training can be asked
  known new    RE-ARC grids of the 400 training tasks that no run was trained on       known own   the training tasks' own demonstration inputs: met in training, but never with the operation that is asked
Operations: the 405 that the best-setting run practises (22 kinds, turns, flips, exchanges; without the eight pairs of kind and colour that it holds out). The base runs practise them all.
Parts
  alone   one operation on one grid: 27 kinds, four sizes of grids up to 200 cells and one of 201 to 400, ten questions each, two at most of a task. On the known places only tasks that never practised the kind
  row     two or three operations of different kinds, each changes the grid and none can be left out; the kinds are drawn equally. No quarter turn and no diagonal flip, which the base runs do not have
  found   the same lists as a task: three inputs of ONE task shown with the answers of the list, up to three more inputs of it asked. A question is kept when a perfect solver could answer it: of all lists of up to three of
          the operations that give the shown pairs (lists_ceiling.py) the shortest are as long as the built one, and their commonest answer is right on every asked grid
  real    BARC tasks, rules that a language model wrote, whose four shown pairs such a list gives and whose eight other pairs it gives too; by the length of the shortest list"""
import sys, json, random, collections, functools, itertools, multiprocessing, pickle, tempfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; OPS, BARC, FOUND, OUT = (Path(a).resolve() for a in sys.argv[1:5]); sys.path.insert(0, str(HERE / "tools"))
import numpy as np, lists_ceiling as L
ARC = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data"); L.load(OPS, ARC, "practised")
import bank, bank_practice as BP, ops
KNOWN = [i for i, k in enumerate(L.KNOWN) if k == "practised"]; KINDS = [k for k in BP.DRAWN]; OF = collections.defaultdict(list)
for i in KNOWN: OF[L.KIND(L.OPS[i])].append(i)
LISTS = [k for k in KINDS if k not in (("turn", "quarter"), ("turn", "diagonal flip"))]; GROUP = lambda k: "kinds" if k in BP.KINDS else k[0]  # noqa: E731
SIZES = ((3, 50), (50, 100), (100, 150), (150, 200), (200, 400)); tup = lambda g: tuple(tuple(int(c) for c in r) for r in g)  # noqa: E731
cells = lambda g: len(g) * len(g[0])  # noqa: E731


def one_ground(g): n = np.bincount(np.ravel(g), minlength=10); return (n == n.max()).sum() == 1 and n.max() < n.sum()


@functools.lru_cache(400000)
def do(i, g):
    """what operation i makes of g; None where the practice would not ask it: two commonest colours, undefined, nothing changed, more than 400 cells"""
    if not one_ground(g): return None
    z = bank.result(ops.View(np.asarray(g, np.int8)), L.OPS[i]); z = None if z is None else tup(z); return None if z == g else z


def line(l, g, most=200):
    out = [g]
    for i in l:
        if (z := do(i, out[-1])) is None or cells(z) > most: return None
        out.append(z)
    return None if out[-1] == g or len(set(out)) < len(out) or any(line_plain(l[:s] + l[s + 1:], g) == out[-1] for s in range(len(l)) if len(l) > 1) else out


def line_plain(l, g):
    for i in l:
        if g is None: return None
        g = do(i, g) or g
    return g


def places():
    new = json.loads((HERE / "tools/cache" / next(p.name for p in (HERE / "tools/cache").glob("grids-repro_rearc*"))).read_text()); base = json.loads((HERE / "tools/cache" / next(p.name for p in (HERE / "tools/cache").glob("grids-base*"))).read_text())
    own = {t: [tup(p["input"]) for p in ps] for t, ps in base["own"].items()}; met = {tup(p[k]) for s in (new, base) for ps in s["own"].values() for p in ps for k in ("input", "output")}
    out = {"evaluation": {f.stem: [tup(p["input"]) for p in json.loads(f.read_text())["train"]] for f in sorted((ARC / "evaluation").glob("*.json"))},
           "barc": {f.stem: [tup(p["input"]) for k in ("train", "test") for p in json.loads(f.read_text())[k]] for f in sorted((BARC / "evaluation").glob("*.json"))},
           "known new": {t: [g for p in ps if (g := tup(p["input"])) not in met] for t, ps in new["unseen"].items()}, "known own": own}
    return {p: {t: list(dict.fromkeys(g for g in gs if one_ground(g) and 4 <= cells(g) <= 400)) for t, gs in ts.items()} for p, ts in out.items()}


def alone(P):
    out = []
    for place, ts in P.items():
        for k in KINDS:
            flat = [(t, g) for t, gs in ts.items() if not place.startswith("known") or BP.never(k, t) for g in gs]; rng = random.Random(f"alone {place} {k}"); rng.shuffle(flat); used = collections.Counter()
            for low, high in SIZES:
                got = tried = 0
                for t, g in flat:
                    if not low < cells(g) <= high or used[t] >= 2: continue
                    if got == 10 or tried > 2500: break
                    tried += 1; mine = OF[k]
                    for i in rng.sample(mine, min(12, len(mine))):
                        if (y := do(i, g)) is None: continue
                        others = [o for kk in KINDS if GROUP(kk) == GROUP(k) for o in OF[kk]]; other = next((o for o in rng.sample(others, min(40, len(others))) if o != i and (z := do(o, g)) and z != y), None)
                        out.append({"place": place, "task": t, "kind": k, "op": i, "other": other, "x": g, "y": y, "size": f"{low + 1} to {high}"}); got += 1; used[t] += 1; break
    return out


def drawn(rng, steps):
    ks = rng.sample(LISTS, steps); return [rng.choice(OF[k]) for k in ks]


def row(P, many=150):
    out = []
    for place in ("evaluation", "barc", "known new"):
        flat = [(t, g) for t, gs in P[place].items() for g in gs if cells(g) <= 200]
        for steps in (2, 3):
            rng = random.Random(f"row {place} {steps}"); used = collections.Counter(); n = 0
            while n < many:
                t, g = rng.choice(flat); l = drawn(rng, steps)
                if used[t] >= 3 or not (z := line(l, g)): continue
                at = rng.randrange(steps); kk = L.KIND(L.OPS[l[at]]); others = [o for q in LISTS if GROUP(q) == GROUP(kk) for o in OF[q]]
                other = next((o for o in rng.sample(others, min(40, len(others))) if o != l[at] and (w := line_plain(l[:at] + [o] + l[at + 1:], g)) and w not in (z[-1], g)), None)
                if other is None: continue
                out.append({"place": place, "task": t, "ops": l, "line": z, "swap": [at, other]}); used[t] += 1; n += 1
    return out


def found_one(job):
    place, t, gs, steps, k = job; rng = random.Random(f"found {place} {t} {steps} {k}"); gs = rng.sample(gs, len(gs)); shown, asked = gs[:3], gs[3:6]
    for _ in range(3000):
        l = drawn(rng, steps); zs = []
        for g in shown + asked:
            if not (z := line(l, g)): break
            zs.append(z[-1])
        if len(zs) < len(shown + asked) or len(set(zs[:3])) < 2: continue
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "q.json"; f.write_text(json.dumps({"train": [{"input": x, "output": y} for x, y in zip(shown, zs)], "test": [{"input": x, "output": y} for x, y in zip(asked, zs[3:])]}))
            _, r = L.search((f, 3, None, False)); v = L.judged(L.answers(r, f, None), np.array([k == "practised" for k in L.KNOWN]), 3)
        if v is None or not v["commonest"] or min(n for n, ls in r["lists"].items() if len(ls)) != steps: continue
        return {"place": place, "task": t, "steps": steps, "ops": l, "shown": list(zip(shown, zs)), "asked": list(zip(asked, zs[3:])), "shortest lists": v["shortest lists"], "wrong of these": v["shortest lists wrong"]}
    return None


def found(P, pool, many):
    jobs = []
    for place, n in many.items():
        ts = [t for t, gs in P[place].items() if len([g for g in gs if cells(g) <= 200]) >= 4]; ts = random.Random(f"found {place}").sample(ts, len(ts))
        for j, t in enumerate(ts[:n]):
            for steps in (1, 2, 3): jobs.append((place, t, [g for g in P[place][t] if cells(g) <= 200][:6], steps, j))
    return [q for q in pool.imap_unordered(found_one, jobs) if q]


def real_one(job):
    t, lists = job; f = BARC / "evaluation" / f"{t}.json"; d = json.loads(f.read_text())
    if any(cells(g) > 400 for p in d["train"] + d["test"] for g in p.values()): return None
    r = {"lists": lists}; v = L.judged(L.answers(r, f, None), np.array([k == "practised" for k in L.KNOWN]), 3)
    if v is None: return None
    good = v["right lists"]; return {"task": t, "commonest": bool(v["commonest"]), "steps": min(n for n, ls in lists.items() if len(ls)), "ops": [int(i) for i in (good[0] if good is not None else [])], "shortest lists": v["shortest lists"],
                                     "shown": [(tup(p["input"]), tup(p["output"])) for p in d["train"]], "asked": [(tup(p["input"]), tup(p["output"])) for p in d["test"]]}


def real(pool, many=70):
    d = pickle.loads(FOUND.read_bytes()); assert d["operations"] == L.OPS; known = set(KNOWN); jobs = []
    for t, r in d["tasks"].items():
        ls = {n: np.array([l for l in v.tolist() if set(l) <= known], np.int16).reshape(-1, n) for n, v in r["lists"].items()}
        if any(map(len, ls.values())): jobs.append((t, ls))
    got = [q for q in pool.imap_unordered(real_one, jobs, chunksize=4) if q]; say = {"BARC tasks searched": len(d["tasks"]), "with a list": len(jobs), "within 400 cells": len(got), "commonest shortest list right on all eight others": sum(q["commonest"] for q in got),
           "of these by length": dict(sorted(collections.Counter(q["steps"] for q in got if q["commonest"]).items()))}
    out = []
    for n in (1, 2, 3):                                                         # the kinds of the lists take turns, so that no single operation fills the part
        by = collections.defaultdict(list)
        for q in sorted((q for q in got if q["commonest"] and q["steps"] == n), key=lambda q: random.Random(q["task"]).random()): by[tuple(sorted(str(L.KIND(L.OPS[i])) for i in q["ops"]))].append(q)
        turn = [q for part in itertools.zip_longest(*(by[k] for k in sorted(by))) for q in part if q]; out += [{**q, "place": "barc"} for q in turn[:many]]
    return out, say


if __name__ == "__main__":
    t0 = time.time(); P = places(); print({p: (len(ts), sum(map(len, ts.values()))) for p, ts in P.items()}, "tasks, grids", round(time.time() - t0), "s", flush=True)
    paper = {"alone": alone(P)}; print(len(paper["alone"]), "alone", round(time.time() - t0), "s", flush=True); paper["row"] = row(P); print(len(paper["row"]), "row", round(time.time() - t0), "s", flush=True)
    with multiprocessing.get_context("fork").Pool(12) as pool:
        paper["found"] = sorted(found(P, pool, {"evaluation": 90, "barc": 60}), key=lambda q: (q["place"], q["steps"], q["task"])); print("found", dict(collections.Counter((q["place"], q["steps"]) for q in paper["found"])), round(time.time() - t0), "s", flush=True)
        paper["real"], paper["real, counted"] = real(pool); print("real", paper["real, counted"], dict(collections.Counter(q["steps"] for q in paper["real"])), round(time.time() - t0), "s", flush=True)
    paper["operations"] = [list(o) for o in L.OPS]; OUT.mkdir(parents=True, exist_ok=True); (OUT / "paper.json").write_text(json.dumps(paper)); print("written", (OUT / "paper.json").stat().st_size >> 10, "KB")
