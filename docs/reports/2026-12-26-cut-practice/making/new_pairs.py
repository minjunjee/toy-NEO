"""Six further sets of 16 pairs for each of the 400 training tasks, for the exams 1 to 6: from RE-ARC's generators, checked by its programs, none that the runs were trained on or that exam 0 has. -> new_pairs.pkl (36 MB, two minutes)"""
from places import *
import json, multiprocessing, pickle, random, time
sys.path.insert(0, str(REPO / "scripts/arc")); import mdl_edit_list as M  # noqa: E402
SETS, MANY = 6, 16; tup = lambda g: tuple(map(tuple, g))  # noqa: E731
def fresh(a):
    task, known, e = a; gen, ver = M.imported("generators", "verifiers"); known, out = set(known), []; random.seed(f"cut exam {e} of {task}")
    for _ in range(6000):
        if len(out) == MANY: break
        try: p = getattr(gen, "generate_" + task)(0, 1); x, y = p["input"], p["output"]; good = M.is_grid(x) and M.is_grid(y) and x != y and M.tokens(x) + M.tokens(y) <= 900 and getattr(ver, "verify_" + task)(x) == y
        except Exception: continue
        if good and (h := hash(tup(x))) not in known: known.add(h); out.append((tup(x), tup(y)))
    return task, e, out
if __name__ == "__main__":
    t0 = time.time(); trained, un = json.load(open(SRC.parent / "assets/rearc_challenges.json")), json.load(open(UNSEEN))["unseen"]
    known = {t: [hash(tup(p["input"])) for p in v["train"] + un.get(t, [])] for t, v in trained.items()}; del trained
    with multiprocessing.Pool(80) as p: R = p.map(fresh, [(t, known[t], e) for t in sorted(known) for e in range(1, SETS + 1)], chunksize=1)
    pickle.dump({(t, e): o for t, e, o in R}, open("new_pairs.pkl", "wb")); print(sum(len(o) for *_, o in R), "new pairs; sets with fewer than", MANY, ":", [(t, e, len(o)) for t, e, o in R if len(o) < MANY], round(time.time() - t0), "s")
