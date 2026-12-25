"""Are the counting grids new to the runs? Own canonical form: the smallest over 8 turns of the pair with colours numbered as they come up. No network."""
import json, multiprocessing as mp
from pathlib import Path
import numpy as np
SP = Path("/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad"); W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work")
def canon(*gs):
    best = None
    for k in range(8):
        name, out = {}, []
        for g in gs:
            a = np.rot90(np.array(g), k % 4); a = a.T if k > 3 else a; out.append(bytes([a.shape[0], a.shape[1]]) + bytes(name.setdefault(int(c), len(name)) for c in a.ravel()))
        out = b"|".join(out); best = out if best is None or out < best else best
    return best
def of(job): t, ps = job; return t, [canon(p["input"], p["output"]) if "output" in p else None for p in ps], [canon(p["input"]) for p in ps]
def report(name, files, grids, tasks=None):
    pairs, inputs = {}, {}
    with mp.Pool(40) as pool:
        for t, a, b in pool.imap_unordered(of, [(t, v["train"][i:i + 100] + (v.get("test", []) if i == 0 else [])) for f in files for t, v in json.loads(Path(f).read_text()).items() for i in range(0, len(v["train"]), 100)], 2):
            for x in a: x and pairs.setdefault(x, set()).add(t)
            for x in b: inputs.setdefault(x, set()).add(t)
        mine = pool.map(of, [(t, ps) for t, ps in grids.items() if tasks is None or t in tasks], 2)
    bad = [(t, i) for t, a, _ in mine for i, x in enumerate(a) if x in pairs]; inp = [(t, i) for t, _, b in mine for i, x in enumerate(b) if x in inputs]
    print(name, "| training pairs (forms)", len(pairs), "| asked grids", sum(len(a) for _, a, _ in mine), "of", len(mine), "tasks | pair is a view of a training pair", len(bad), bad[:12], "| input is a view of a training input", len(inp), "in", len({t for t, _ in inp}), "tasks", "| pairs twice in a task", sum(len(a) - len(set(a)) for _, a, _ in mine), flush=True)
if __name__ == "__main__":
    base = json.loads((SP / "chain/lists/cache/grids-base-5e1ca03e.json").read_text())["unseen"]; new = next(Path("/home/minjun_dev/toy-NEO/scripts/arc/lists/cache").glob("grids-base-*.json")); print(new.name, "same as the checked file:", json.loads(new.read_text())["unseen"] == base)
    b = W / "neo_on_arc_base_spliced_off_bank_all6_s42/assets/challenges.json"; report("base run, 16 grids of 400 tasks", [b], base)
    r = W / "neo_on_arc_rearc_all6_s42/assets"; report("best setting, the colleague's 16 grids", [r / "challenges.json", r / "rearc_challenges.json"], json.loads((SP / "lists_best/own/data/grids.json").read_text())["unseen"])
