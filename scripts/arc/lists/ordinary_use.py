"""How many ordinary training tasks does ONE program of the unnamed library explain when it is run, and does the task's own reading write that program? On RE-ARC grids never trained on.
run.sh <run> <GPU> ordinary_use.py [library | library_bank] [--out folder]     needs <library>-<run>.json in that folder (library.py, library_bank.py). Writes ordinary_use-<run>.json: task -> program, hits of 6, own reading's hits, readings that write exactly it."""
from trained import *
a = arguments(__doc__, name=("library", "which library")); e = Run(a.run, 20000); L = library(e.tag, a.out, a.name); Q = {}
for t in sorted(e.unseen):
    v = [q for q in e.unseen[t] if len(q["input"]) * len(q["input"][0]) <= 250 and len(q["output"]) * len(q["output"][0]) <= 250 and q["input"] != q["output"]]
    if len(v) >= 6: Q[t] = v[:6]
alive = {(t, k) for t in Q for k in range(len(L))}; hits = collections.Counter()
for js in ((0, 1), (2, 3, 4, 5)):                             # two pairs for all programs, four more for those right on at least one
    ask = [(t, k, j) for t, k in sorted(alive) for j in js]
    for (t, k, j), ok in zip(ask, e.check([(Q[t][j]["input"], Q[t][j]["output"], L[k]) for t, k, j in ask])[0]): hits[t, k] += bool(ok)
    alive = {x for x in alive if hits[x] >= 1}
wrote = collections.defaultdict(list); straight = collections.Counter()
for q, ok, w in e.answers([e.question([Q[t][(j + 1) % 6]], Q[t][j]["input"], Q[t][j]["output"], key=t) for t in Q for j in range(6)]): straight[q["key"]] += bool(ok); wrote[q["key"]].append(tuple(w["chosen"][0].tolist()))
best = {t: max(range(len(L)), key=lambda k: hits[t, k]) for t in Q}; good = {t: [L[best[t]], hits[t, best[t]], straight[t], sum(w == L[best[t]] for w in wrote[t])] for t in Q if hits[t, best[t]] >= 4}
print(e.tag, "| library", len(L), "| tasks asked", len(Q), "| explained by one library program on 4 of 6 new pairs:", len(good), "| of them the task's own reading right on 4 of 6:", sum(s >= 4 for _, _, s, _ in good.values()))
print("tasks whose own reading is right on 4 of 6:", sum(straight[t] >= 4 for t in Q), "| share of a good task's readings that write exactly that library program:", round(100 * sum(v[3] for v in good.values()) / max(6 * len(good), 1), 1), "%")
for t, (_, h, s, w) in good.items(): print("  ", t, "library program", h, "own reading", s, "of 6 | readings that write exactly it", w)
print("GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1)); (a.out / f"ordinary_use{a.name[7:]}-{e.tag}.json").write_text(json.dumps({"good": good, "asked": len(Q)}))
