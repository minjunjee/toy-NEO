"""How often does a library program 'give' a demonstration of a task, and how often a new grid of the same task? A fit on demonstrations is only evidence if the two are alike. go.sh <base run> knows_task.py"""
import sys; RUN = sys.argv[1]
from own import *
H = Path(__file__).resolve().parent; LIB = json.loads((Path("/home/minjun_dev/toy-NEO/docs/reports/neo-on-arc") / f"library_bank-{RUN}.json").read_text()); ARC = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training")
n = Net(RUN, 60000); t0 = time.time(); size = lambda p: M.tokens(p["input"]) + M.tokens(p["output"]); items, keys = [], []
for t in sorted(G["unseen"]):
    own = [p for p in json.loads((ARC / f"{t}.json").read_text())["train"] if size(p) <= 300 and p["input"] != p["output"]]; new = [p for p in G["unseen"][t] if size(p) <= 300]
    if not own or not new: continue
    d = min(own, key=size); u = min(new, key=lambda p: abs(size(p) - size(d)))
    for w, p in (("demonstration", d), ("new", u)):
        for k, c in enumerate(LIB): items.append((T(p["input"]), T(p["output"]), c)); keys.append((t, w, k))
print(len({k[0] for k in keys}), "tasks,", len(items), "checks", flush=True); ok = {}
for a in range(0, len(items), 30000): ok |= dict(zip(keys[a:], [o for o, _ in n.forced(items[a:a + 30000])])); print(a, round(time.time() - t0), "s", flush=True)
json.dump([[*k, bool(v)] for k, v in ok.items() if v], open(H / "out/knows_task.json", "w"))
ts = sorted({k[0] for k in keys}); m = lambda w: np.array([sum(ok[t, w, k] for k in range(len(LIB))) for t in ts]); a, b = m("demonstration"), m("new")
print("programs of", len(LIB), "that give the answer, mean a task: demonstration", a.mean(), "new grid", b.mean(), "| tasks where at least one does", (a > 0).sum(), (b > 0).sum(), "of", len(ts), "| ten or more", (a >= 10).sum(), (b >= 10).sum())
both = sum(ok[t, "demonstration", k] and ok[t, "new", k] for t in ts for k in range(len(LIB))); print("task and program pairs right on the demonstration", a.sum(), "of these right on the new grid", both, "| right on the new grid", b.sum(), "of these right on the demonstration", both)
