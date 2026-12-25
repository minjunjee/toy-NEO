"""The ceiling with hand-written operations, again: one step of the whole bank searched by my own loop, the colleague's longer lists applied again; the gain on the vote of this run and of the best-setting runs. No network."""
import collections, json, multiprocessing as mp, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import numpy as np, ops, bank as BK
S = Path("/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/lists_best/score/out"); A = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation"); W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work")
arc = {f.stem: json.loads(f.read_text()) for f in sorted(A.glob("*.json"))}; O = list(BK._OPS); H = {k: json.loads((S / f"byhand-evaluation-{k}.json").read_text()) for k in ("bank-2", "practised-3")}
def do(g, l):
    g = np.asarray(g, np.int8)
    for o in l:
        g = BK.result(ops.View(g), tuple(o))
        if g is None: return None
    return g.tolist()
def one(t):
    ps = sorted(arc[t]["train"], key=lambda p: len(p["input"]) * len(p["input"][0])); vs = [ops.View(np.asarray(p["input"], np.int8)) for p in ps]
    return t, [o for o in O if all((z := BK.result(v, o)) is not None and z.tolist() == p["output"] for v, p in zip(vs, ps))]
if __name__ == "__main__":
    with mp.Pool(48) as pool: mine = dict(pool.imap_unordered(one, arc))
    his = {t for t, v in H["bank-2"].items() if v.get("1")}; print("operations", len(O), "| one step fits: mine", sum(map(bool, mine.values())), "his", len(his), "same tasks", his == {t for t, v in mine.items() if v})
    subs = {r: json.loads(next((W / r).glob("runs/*/evals/final/submission.json")).read_text()) for r in ("neo_on_arc_base_spliced_off_bank_all6_s42", "neo_on_arc_base_spliced_off_vectors_s42", "neo_on_arc_rearc_s42", "neo_on_arc_rearc_all6_s42", "repro_base", "repro_rearc")}
    for k, h in H.items():
        fit = {}
        for t, v in h.items():
            n = min((int(a) for a, l in v.items() if a != "late" and l), default=0)
            if not n: continue
            ls = v[str(n)]; assert all(do(p["input"], l) == p["output"] for l in ls[:20] for p in arc[t]["train"]); fit[t] = [(c := collections.Counter(json.dumps(z) for l in ls if (z := do(p["input"], l)))) and json.loads(c.most_common(1)[0][0]) for p in arc[t]["test"]]
        right = {t for t in fit if fit[t] == [p["output"] for p in arc[t]["test"]]}; print(k, len(fit), "tasks fit, lists' answer right in", len(right))
        for r, s in subs.items():
            d = {}
            for t in arc:
                old = [(a["attempt_1"], a["attempt_2"]) for a in s[t]]; y = [p["output"] for p in arc[t]["test"]]; new = [(a, z) if z and z != a else (a, b) for (a, b), z in zip(old, fit.get(t, [None] * len(y)))]; d[t] = (np.mean([g in a for g, a in zip(y, old)]), np.mean([g in a for g, a in zip(y, new)]))
            print("   ", r.replace("neo_on_arc_", ""), "score", round(100 * np.mean([a for a, _ in d.values()]), 2), "->", round(100 * np.mean([b for _, b in d.values()]), 2), "gained", sorted(t for t, (a, b) in d.items() if b > a), "lost", sum(b < a for a, b in d.values()))
