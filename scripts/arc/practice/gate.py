"""The gate of the plan: has each turn a program of its own yet, and does it do that turn?      gate.py <run> <checkpoint of that run>
A turn is shown ONCE, alone, on a small grid of a known task and asked on an unseen RE-ARC grid of another task, whole answers, true tokens fed in. Only grids where no other turn or exchange gives the same answer.
Beside it: the commonest whole program of each turn over 40 other pairs, and how many of the seven differ. About 2 GiB and one minute. Reads only; names of operations are used for measuring only."""
import os, sys, json, random, collections; sys.dont_write_bytecode = True
from pathlib import Path
run, ck = sys.argv[1:3]; W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / run; os.environ.update(json.loads((W / f"specs/neo/{run}.environment.json").read_text())); sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
import torch, mdl_model; torch.cuda.set_per_process_memory_fraction(0.1); torch.set_num_threads(4)
common, model, saved = mdl_model.load(W / "src", ck); import spliced_programs as Z, output_rules as R
C = json.loads((W / "assets/challenges.json").read_text()); C |= json.loads(f.read_text()) if (f := W / "assets/rearc_challenges.json").exists() else {}; RE = Path("/data/minjun_dev/toy-NEO/arc/re-arc/re_arc/tasks"); cells = lambda g: len(g) * len(g[0]); names = [t.stem for t in sorted(RE.glob("*.json")) if t.stem in C]
pool = [(t, [g for p in C[t]["train"] for g in (p["input"], p["output"]) if cells(g) <= Z.CELLS]) for t in names]; pool = [(t, g) for t, g in pool if g]; r = random.Random("gate"); fresh = {}
NEW = json.loads(Path("/data/minjun_dev/toy-NEO/runs_mdlarc/lists/lists-new.json").read_text())["unseen"] if "rearc" in run else {t: json.loads((RE / f"{t}.json").read_text())[:20] for t in names}      # the best setting was trained on the RE-ARC files
for t in r.sample(names, 150):
    own = [g for p in C[t]["train"] for g in (p["input"], p["output"])]; fresh[t] = [g for p in NEW[t] for g in (p["input"], p["output"]) if cells(g) <= Z.CELLS and g not in own]
fresh = {t: g for t, g in fresh.items() if g}; ask, look = [], []; now = {}
seq = lambda pair, x, y, k: mdl_model.sequence(common, [pair], dict(input=x, output=y), 10 ** 6, turn=k)
for k in range(1, 8):
    n = 0
    while n < 60:
        t = r.choice(sorted(fresh)); g = r.choice(fresh[t]); y = R.carried_out(("turn", k), g)
        if y == g or len(R.alike([g], [y])) != 1: continue
        op = Z.shown_alone(("turn", k), pool, r, 1, t)
        if op: ask.append(seq(op[0], g, y, k)); n += 1
    look += [seq(p, p["input"], p["output"], k) for _ in range(5) for p in Z.shown_alone(("turn", k), pool, r, 8, "")]
def counts(logits, targets, valid, sequence_ids=None, num_sequences=None):
    s = sequence_ids[valid]; now["ok"] = (torch.zeros(num_sequences, device=s.device).index_add(0, s, (logits[valid].argmax(-1) != targets[valid]).float()) == 0).tolist(); return torch.zeros(6, device=s.device)
model._compute_training_metric_counts = counts; ok, book = collections.defaultdict(list), collections.defaultdict(collections.Counter)
for b in mdl_model.batches(ask, 20000): mdl_model.forward(model, b, compute_training_metrics=True); [ok[q["turn"]].append(o) for q, o in zip(b, now["ok"])]
for b in mdl_model.batches(look, 20000):
    o = mdl_model.forward(model, b)["code_chosen"].tolist(); [book[q["turn"]].update([tuple(c)]) for q, c in zip(b, o)]
pc = lambda ks: round(100 * sum(sum(ok[k]) for k in ks) / sum(len(ok[k]) for k in ks), 1); top = {k: c.most_common(1)[0] for k, c in book.items()}; alone = [k for k in top if sum(top[k][0] == v[0] for v in top.values()) == 1]
print(json.dumps({"run": run, "epoch": saved.get("epoch"), "four turns 1 3 6 7, right alone %": pc((1, 3, 6, 7)), "turns 2 4 5, right alone %": pc((2, 4, 5)), "by turn": {k: pc((k,)) for k in range(1, 8)}, "turns whose commonest program no other turn has": alone,
    "mean share of that program %": round(100 * sum(n / sum(book[k].values()) for k, (_, n) in top.items()) / 7), "programs": {k: list(v[0]) for k, v in top.items()}}))
