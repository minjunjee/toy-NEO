"""The colleague's lists, written again by the other decoder (own.py). go.sh neo_on_arc_base_spliced_off_bank_all6_s42 lists_again.py"""
import sys; RUN = sys.argv[1]
from own import *
SP = Path("/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad"); S, H = SP / "lists_best/score/out", Path(__file__).resolve().parent
LIB = json.loads((Path("/home/minjun_dev/toy-NEO/docs/reports/neo-on-arc") / f"library_bank-{RUN}.json").read_text()); ARC = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data")
def there(g, t, m): g = T(M.TURNS[t](g)); return g if m is None else T([[m[c] for c in r] for r in g])
def back(g, t, m): g = g if m is None else T([[m.index(c) for c in r] for r in g]); return T(M.TURNS[{1: 3, 3: 1}.get(t, t)](g))
n = Net(RUN, 60000); t0 = time.time(); r = random.Random(11); rows = []
def run(jobs):                                                     # [(grid, [(program, turn, colours)], guessed end)]
    at = [T(g) for g, *_ in jobs]
    for k in range(max(len(w) for _, w, _ in jobs)):
        todo = [i for i, (_, w, _) in enumerate(jobs) if len(w) > k and at[i]]
        it = [(there(at[i], *jobs[i][1][k][1:]), LIB[jobs[i][1][k][0]]) for i in todo]; gs = [there(jobs[i][2], *jobs[i][1][k][1:]) if len(jobs[i][1]) == k + 1 and jobs[i][2] else x for i, (x, _) in zip(todo, it)]
        for i, z in zip(todo, n.written(it, gs)): at[i] = z and back(z, *jobs[i][1][k][1:])
    return at
for split in ("evaluation", "training"):
    F = json.loads((S / f"found-{split}.json").read_text()); jobs, keys = [], []
    for t, v in sorted(F.items()):
        if not v["lists"]: continue
        a = json.loads((ARC / split / f"{t}.json").read_text()); shown = sorted(a["train"], key=lambda p: M.tokens(p["input"]) + M.tokens(p["output"]))
        asked = [p["input"] for p in (a["test"] if split == "evaluation" else G["unseen"][t][:4])]
        for l, x in enumerate(v["lists"][:3] if split == "training" else v["lists"]):
            for w, ws in enumerate(x["ways"][:3] if split == "training" else x["ways"]):
                for i, g in enumerate(asked): jobs.append((g, ws, x["answers"][w][i])); keys.append((split, t, l, w, "asked", i, x["answers"][w][i]))
                for i, p in enumerate(shown): jobs.append((p["input"], ws, p["output"])); keys.append((split, t, l, w, "shown", i, (p["output"], x["shown"][w][i])))
    zs = run(jobs); same = collections.Counter(); tot = collections.Counter()
    for (s, t, l, w, k, i, old), z in zip(keys, zs):
        tot[k] += 1; same[k] += ((z and [list(c) for c in z]) == old) if k == "asked" else ((z == T(old[0])) == old[1]); rows.append((s, t, l, w, k, i, z))
    print(split, len(F), "tasks,", len({k[1] for k in keys}), "with lists | the same answer on asked grids", same["asked"], "of", tot["asked"], "| the same verdict on demonstrations", same["shown"], "of", tot["shown"], round(time.time() - t0), "s", flush=True)
json.dump(rows, open(H / "out/lists_again.json", "w")); print("GiB", round(torch.cuda.max_memory_reserved() / 2**30, 1))
