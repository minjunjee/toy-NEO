"""The ordinary right share of a trained run on the SAME questions for every run: whole answers, one view (upright, the task's own colours), every token the most likely one given the true ones before it.
  new        16 new grids of each of the 400 training tasks (lists-new.json, 0 of 6,400 in the training file), all of the task's own pairs shown, the programs written by the run itself
  known      the first 16 RE-ARC pairs of the training file for each of these tasks, asked in the same way: training held them
  one code   the new grids with one fixed program of six codes handed over by a pair of single cells: the program of the own pair that agrees most with the others (programs.py)
  evaluation the test questions of the 400 evaluation tasks, their own pairs shown (these pairs, not the answers, were in the training file). For describing only.
run.sh <run> <GPU> own.py"""
import collections, json, sys, time
from pathlib import Path
import numpy as np
M = Path(__file__).resolve().parent; sys.path[:0] = ["/home/minjun_dev/toy-NEO/scripts/arc", "/home/minjun_dev/toy-NEO/scripts/arc/colour_codes"]
import mdl_primitives as P, mdl_model
from acts import medoid, OWN, NEW, TASKS, CELL
import torch
torch.cuda.set_per_process_memory_fraction(0.07); t0 = time.time(); run = sys.argv[1]
W, R = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"), Path("/data/minjun_dev/toy-NEO/runs_mdlarc")
common, model, saved = mdl_model.load(W / run / "src", R / f"{run.replace('_', '-')}-d384-e330/pretrain/tiny.pt"); assert saved.get("epoch") == 330
net = P.Network(common, model, 20000, True); A = W / run / "assets"
ch, rearc, sol = (json.loads((A / f"{n}.json").read_text()) for n in ("challenges", "rearc_challenges", "solutions"))
q = lambda pairs, x, y, **k: net.question(pairs, x, y, **k)
asked = [q(OWN[t], p["input"], p["output"], key=("new", t, n), had=len(OWN[t])) for t in TASKS for n, p in enumerate(NEW[t])]
asked += [q(OWN[t], p["input"], p["output"], key=("known", t, n), had=len(OWN[t])) for t in TASKS for n, p in enumerate(rearc[t]["train"][:16])]
ev = sorted(sol); asked += [q(ch[t]["train"], p["input"], y, key=("evaluation", t, n), had=len(ch[t]["train"])) for t in ev for n, (p, y) in enumerate(zip(ch[t]["test"], sol[t]))]
out, short = collections.defaultdict(lambda: collections.defaultdict(dict)), collections.Counter()
for z, ok, _ in net.answers(asked): k, t, n = z["key"]; out[k][t][n] = int(ok); short[k] += z["pairs"] < z["had"]
print(run, "asked with all pairs", round(time.time() - t0), "s; questions that lost pairs to the length limit", dict(short), flush=True)
by = collections.defaultdict(list); flat = [(t, p) for t in TASKS for p in OWN[t]]; got = [None] * len(flat)
for z, _, w in net.answers([net.question([p], [[0]], [[0]], key=i) for i, (_, p) in enumerate(flat)]): got[z["key"]] = w["chosen"][0]
for (t, _), c in zip(flat, got): by[t].append(c)
prog = {t: [int(c) for c in medoid(np.stack(v))] for t, v in by.items()}
for z, ok, _ in net.answers([q(CELL, p["input"], p["output"], key=("one code", t, n), program=net.reads(net.codes[prog[t]][None])) for t in TASKS for n, p in enumerate(NEW[t])]): k, t, n = z["key"]; out[k][t][n] = int(ok)
res = {k: {t: [v[t][n] for n in sorted(v[t])] for t in sorted(v)} for k, v in out.items()}
for k, v in res.items(): print(f"{run:46} {k:11} questions {sum(map(len, v.values())):5} tasks {len(v)} right by question {100 * np.mean(sum(v.values(), [])):.2f} by task {100 * np.mean([np.mean(x) for x in v.values()]):.2f}", flush=True)
json.dump({"run": run, "epoch": saved["epoch"], "switches": {k: v for k, v in __import__("os").environ.items() if k.startswith("MDLARC")}, "checked twice": net.asked_twice, "program": prog, "right": res}, open(M / f"out/own-{run}.json", "w"))
print("GiB at most", round(torch.cuda.max_memory_reserved() / 2 ** 30, 1), "seconds", round(time.time() - t0), "end", time.strftime("%H:%M:%S UTC", time.gmtime()))
