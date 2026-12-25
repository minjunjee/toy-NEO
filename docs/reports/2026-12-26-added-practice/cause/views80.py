"""run.sh <run> <GPU> views80.py <epoch>    80 fresh views of the 419 evaluation questions (numbers 16 to 95 of the scheme of lists.py; other colours, other omitted demonstrations than the 16 and than the evaluation's own 80; no enlarged views).
How many of them are right? For describing only: how much of the lost score belongs to the views that were drawn."""
import json, sys, time
from pathlib import Path
import numpy as np
C = Path(__file__).resolve().parent; sys.path[:0] = ["/home/minjun_dev/toy-NEO/scripts/arc"]
import mdl_model, torch
torch.cuda.set_per_process_memory_fraction(0.075); run, e = sys.argv[1], sys.argv[2]; t0 = time.time()
W, R = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"), Path("/data/minjun_dev/toy-NEO/runs_mdlarc"); folder = R / {"neo_once_rearc": "neo-once-rearc-rearc-d384-e330"}.get(run, f"{run.replace('_', '-')}-d384-e330") / "pretrain"
common, model, saved = mdl_model.load(W / run / "src", folder / ("tiny.pt" if e == "330" else f"tiny.epoch{int(e):03d}.pt")); assert saved["epoch"] == int(e)
from pair_identity import schedule_seed, leave_one_out
A = W / "neo_on_arc_rearc_s42/assets"; ch, sol = (json.loads((A / f"{n}.json").read_text()) for n in ("challenges", "solutions")); of = lambda g: {c for r in g for c in r}
def per(logits, targets, valid, sequence_ids=None, num_sequences=None):
    s = sequence_ids[valid]; got[0] = torch.zeros(num_sequences, device=s.device).index_add(0, s, (logits[valid].argmax(-1) != targets[valid]).float()).cpu().numpy() == 0; return torch.zeros(6, device=s.device, dtype=torch.long)
got = [None]; model._compute_training_metric_counts = per; qs = []; names = []
for t in sorted(sol):
    d = ch[t]["train"]; everything = set().union(*(of(p["input"]) | of(p["output"]) for p in d))
    for n, (p, y) in enumerate(zip(ch[t]["test"], sol[t])):
        names.append((t, n))
        for v in range(16, 96):
            shown = [d[i] for i in leave_one_out(range(len(d)), visit=v, seed=schedule_seed(42, t, n))]; seen = of(p["input"]).union(*(of(q["input"]) | of(q["output"]) for q in shown)); legal = [c for c in range(10) if c not in everything - seen]
            m = common.random_color_mapping(legal, schedule_seed(7, "test", t, n, v), destination_colors=legal)
            qs.append(mdl_model.sequence(common, shown, {"input": p["input"], "output": y}, model.config.max_seq_len, v % 8, m, at=(len(names) - 1, v - 16)))
out = np.zeros((len(names), 80), bool)
for b in mdl_model.batches(qs, 40000):
    mdl_model.forward(model, b, compute_training_metrics=True)
    for z, r in zip(b, got[0]): out[z["at"]] = r
np.save(C / f"out/views80-{run}-e{e}.npy", out); print(run, e, f"right share {100 * out.mean():.2f}", {f"{a}-{b - 1}": int(((out.sum(1) >= a) & (out.sum(1) < b)).sum()) for a, b in ((0, 1), (1, 4), (4, 8), (8, 16), (16, 32), (32, 81))}, f"{time.time() - t0:.0f} s, {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB")
