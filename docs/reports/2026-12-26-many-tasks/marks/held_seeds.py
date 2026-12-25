"""run.sh <run> <GPU> held_seeds.py     Tasks of 16 seeds that were kept out of MANY and FEW altogether (held_seeds.json): four demonstrations, the fifth pair asked. Right in %, every seed the same weight, and split by how near the nearest task of MANY is.
A check beside the marks, without a limit. A rise only among near tasks shows more rules met; a rise among far ones too is a hint, no proof, that rules are read. Writes out/held-<run>.json"""
import trained
trained.grids = lambda assets: {"own": {}, "unseen": {}}
from trained import *
H = Path(__file__).resolve().parent; P = Path("/data/minjun_dev/toy-NEO/arc/barc/packed"); L = json.load(open(H / "held_seeds.json")); t0 = time.time(); e = Run(sys.argv[1], 36000, .08)
load = lambda n: np.load(P / f"{n}.npy", mmap_mode="r"); cells, start, shape, ps = load("cells"), load("grid_start"), load("grid_shape"), load("pair_start"); at = {t: i for i, t in enumerate(load("ids").tolist())}  # noqa: E731
grid = lambda g: cells[start[g]:start[g + 1]].reshape(shape[g]).tolist()  # noqa: E731
def five(t): return [{"input": grid(2 * p), "output": grid(2 * p + 1)} for p in range(ps[at[t]], ps[at[t]] + 5)]
right = {}
for q, ok, _ in e.answers([e.question(f[:4], f[4]["input"], f[4]["output"], key=t) for t in L for f in [five(t)]]): right[q["key"]] = bool(ok)
def share(ts): return [round(100 * float(np.mean([right[t] for t in ts])), 1), len(ts)] if ts else None
seeds = sorted({v[0] for v in L.values()}); by = {s: share([t for t, v in L.items() if v[0] == s]) for s in seeds}
cut = ((0, .30), (.30, .40), (.40, 1)); near = {f"likeness {a:.2f} to {b:.2f}": {k: share([t for t, v in L.items() if a <= v[1] < b and v[2] == o]) for k, o in (("one plain operation", True), ("others", False))} for a, b in cut}
out = dict(run=e.tag, all=share(list(L)), mean_of_seeds=round(float(np.mean([v[0] for v in by.values()])), 1), near=near, by_seed=by, seconds=round(time.time() - t0)); (H / f"out/held-{e.tag}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
