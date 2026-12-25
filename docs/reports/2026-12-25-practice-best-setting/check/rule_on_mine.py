"""RULE.md on the grids that the other decoder wrote, evaluation tasks; and where the two decoders differ. No network."""
import collections, json
from pathlib import Path
import numpy as np
S = Path("/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/lists_best/score/out"); A = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation"); W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_s42")
rows = [r for r in json.load(open("out/lists_again.json")) if r[0] == "evaluation"]; F = json.loads((S / "found-evaluation.json").read_text()); sub = json.loads(next(W.glob("runs/*/evals/final/submission.json")).read_text()); fam = json.loads((S / "acts.json").read_text())["families"]
M = collections.defaultdict(dict); [M[t].__setitem__((l, w, k, i), z) for _, t, l, w, k, i, z in rows]; g = lost = 0
for t in sorted(M):
    a = json.loads((A / f"{t}.json").read_text()); size = lambda x: len(x) * (len(x[0]) + 1); shown = sorted(a["train"], key=lambda p: size(p["input"]) + size(p["output"])); seen = {c for p in a["train"] for r in p["input"] for c in r}
    ls = [(l, x, [w for w in range(8) if all(M[t][l, w, "shown", i] == p["output"] for i, p in enumerate(shown))]) for l, x in enumerate(F[t]["lists"])]; ls = [x for x in ls if len(x[2]) >= 5]
    if not ls: continue
    odd = lambda x: x["acts"][0][0] != "alone" and fam[x["acts"][0][0]]["either"] and len(x["acts"][0][1]) == 2 and not set(x["acts"][0][1]) <= seen
    ls = [x for x in ls if not odd(x[1])] or ls; n = min(len(x["acts"]) for _, x, _ in ls)
    for i, p in enumerate(a["test"]):
        c = collections.Counter(json.dumps(M[t][l, w, "asked", i]) for l, x, good in ls if len(x["acts"]) == n for w in good if M[t][l, w, "asked", i]); z = json.loads(c.most_common(1)[0][0]) if c else None; v = sub[t][i]; old = [v["attempt_1"], v["attempt_2"]]; new = [v["attempt_1"], z] if z and z != v["attempt_1"] else old
        g += p["output"] in new and p["output"] not in old; lost += p["output"] in old and p["output"] not in new; print(t, [len(x[2]) for x in ls], "list right", z == p["output"], "vote first right", old[0] == p["output"], "new second" if new[1] != old[1] and z != old[0] else "")
print("tasks", len({t for t in M}), "gained", g, "lost", lost)
