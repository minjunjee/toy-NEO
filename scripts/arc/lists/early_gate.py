"""Does a run carry an operation at all? One practised operation, its codes (the commonest at each place) read on grids of the other half of the tasks, asked on unseen grids. Quick, for a checkpoint in the middle of training:
CKPT=tiny.epoch100.pt run.sh <run> <GPU> early_gate.py [--out folder]     a minute. Writes early_gate-<run>-<checkpoint>.json. measure_operations.py asks the same with whole programs, which is the fairer test of a run
that reads all codes at once: it has several spellings of one operation."""
from trained import *
a = arguments(__doc__); e = Run(a.run, 20000); r = random.Random(3); ask, by = [], collections.defaultdict(list)
for t in e.tasks:
    y = e.unseen[t][0]["output"]
    if len(y) * len(y[0]) > 200: continue
    for kind in GROUPS:
        good = [o for o in OPERATIONS if group(o) == kind and e.do(o, y) != y and e.practised(o, t) is not None]
        for o in r.sample(good, min(3 if kind == "exchange" else 2, len(good))):
            other = r.choice([p for p in good if e.do(p, y) != e.do(o, y)] or [None])
            ask.append((kind, "own codes", y, o, e.practised(o, t)))
            if other: ask.append((kind, "another operation's codes", y, o, e.practised(other, t)))
for (kind, how, *_), ok in zip(ask, e.check([(y, e.do(o, y), d) for _, _, y, o, d in ask])[0]): by[f"{kind} | {how}"].append(bool(ok))
res = {"run": e.tag, "epoch": e.trained["epoch"], **{k: [round(100 * float(np.mean(v)), 1), len(v)] for k, v in sorted(by.items())}}
print(json.dumps(res, indent=1), "GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1), flush=True); (a.out / f"early_gate-{e.tag}.json").write_text(json.dumps(res, indent=1))
