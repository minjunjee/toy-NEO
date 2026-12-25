"""The answers of a run on new grids of the 400 training tasks, really written: one upright view, own colours, all own pairs shown.   decode.py <grids a task>"""
import time
from net import *
t0 = time.time(); L = json.loads(LISTS.read_text()); keys, qs = [], []
for t in sorted(L["own"]):
    for n, p in enumerate(L["unseen"][t][:int(sys.argv[1])]):
        q = encode(L["own"][t], p["input"], p["output"]); q["room"] = max(len(g) * (len(g[0]) + 1) for g in (p["output"], p["input"])) + 40; keys.append((t, n)); qs.append(q)
got = write(qs); ok = right(qs); same = [g == L["unseen"][t][n]["output"] for (t, n), g in zip(keys, got)]
with gzip.open(HERE / f"answers-{RUN}.json.gz", "wt") as f: json.dump([[t, n, g, r] for (t, n), g, r in zip(keys, got, ok)], f)
print(RUN, "answers", len(qs), "| written right %", round(100 * np.mean(same), 1), "| most likely tokens right %", round(100 * np.mean(ok), 1), "| the two agree %", round(100 * np.mean([a == b for a, b in zip(same, ok)]), 2),
      "| no grid", sum(g is None for g in got), "| all pairs shown %", round(100 * np.mean([q["pairs"] == len(L["own"][t]) for q, (t, _) in zip(qs, keys)]), 1), "| seconds", round(time.time() - t0), "GiB", round(torch.cuda.max_memory_reserved() / 2**30, 1), flush=True)
