"""The run's own evaluation (80 views, two answers, its own code and settings) on other questions, and the right views counted one by one.
run.sh <run> <GPU> views.py check <set> ..      set: evaluation, or new0 .. new3 = one new grid of each of the 400 training tasks, its own pairs shown. Which of the 80 views would be written right (every token the most likely one)?
run.sh <run> <GPU> views.py decode <set> [low high]   the answers written and voted as in the evaluation, only the questions with low..high right views (0 and 80 without them). At most 8 GiB."""
import argparse, collections, json, os, sys, time
from pathlib import Path
M = Path(__file__).resolve().parent; run, mode, *more = sys.argv[1:]; W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / run
sys.path[:0] = [str(W / "src"), str(W)]; os.chdir(M / "views")                                      # what the evaluation writes goes to views/runs/
import torch; torch.cuda.set_per_process_memory_fraction(0.075); t0 = time.time()
import launch_run as L; L.load_runtime_modules(); ev = L.evaluate
spec = W / f"specs/neo/{run}.json"; plan = L.build_plan(L.load_spec(spec), spec); ck = Path("/data/minjun_dev/toy-NEO/runs_mdlarc") / f"{run.replace('_', '-')}-d384-e330/pretrain/tiny.pt"; assert ck.exists()
L.resolve_checkpoint_ref = lambda ref, plan: ck                                                      # the finished runs' checkpoints were moved there
plan["run_dir"] = M / "views"; got = {}
def files(s): return (plan["assets"]["evaluation_data_path"], plan["assets"]["solutions_path"]) if s == "evaluation" else (M / f"sets/{s}.json", M / f"sets/{s}-solutions.json")
if mode == "check":
    build, count = ev._build_accuracy_batches, ev.run_split_accuracy; kept = {}
    def batches(*a, **k): kept["b"] = build(*a, **k); return kept["b"]
    def counted(model, *a, **k):
        right, inner = [], model._compute_training_metric_counts
        def per(logits, targets, valid, sequence_ids=None, num_sequences=None):
            wrong = torch.zeros(num_sequences, device=logits.device).index_add(0, sequence_ids[valid], (logits[valid].argmax(-1) != targets[valid]).float()); right.append((wrong == 0).tolist())
            return inner(logits, targets, valid, sequence_ids, num_sequences)
        model._compute_training_metric_counts = per; s = count(model, *a, **k); model._compute_training_metric_counts = inner
        assert [len(b) for b in kept["b"]] == [len(r) for r in right] and sum(map(sum, right)) == s["exact_output_correct"], s
        out = collections.defaultdict(list)
        for b, r in zip(kept["b"], right): [out[f"{x.inference.task_id} {x.inference.pair_index}"].append([x.inference.dihedral_index, int(ok)]) for x, ok in zip(b, r)]
        got["views"] = out; return s
    ev._build_accuracy_batches, ev.run_split_accuracy = batches, counted
    for s in more:
        d, sol = files(s); cfg = dict(plan["evals"]["final"], mode="accuracy-only", data_path=d, solutions_path=sol, prefill_token_budget=30000, run_name=f"{run}-check-{s}")
        L.run_eval_stage(plan, "final", cfg); v = got["views"]; json.dump(v, open(M / f"views/check-{s}-{run}.json", "w"))
        n = [sum(x[1] for x in r) for r in v.values()]; print(f"RESULT {run} {s} questions {len(n)} views {sum(map(len, v.values()))} right share of the views {100 * sum(n) / sum(map(len, v.values())):.2f} no view right {sum(x == 0 for x in n)}, 1 to 7 {sum(0 < x < 8 for x in n)}, 8 to 31 {sum(7 < x < 32 for x in n)}, 32 or more {sum(x > 31 for x in n)} | seconds {time.time() - t0:.0f} GiB {torch.cuda.max_memory_reserved() / 2 ** 30:.1f}", flush=True)
else:
    s, lo, hi = more[0], *(map(int, more[1:3]) if len(more) > 2 else (0, 80)); d, sol = files(s)
    if (lo, hi) != (0, 80):
        n = {k.split()[0]: sum(x[1] for x in v) for k, v in json.load(open(M / f"views/check-{s}-{run}.json")).items()}; keep = {t for t, x in n.items() if lo <= x <= hi}
        for f, to in ((d, "ask"), (sol, "sol")): json.dump({t: v for t, v in json.load(open(f)).items() if t in keep}, open(M / f"sets/{s}-{run}-{to}.json", "w"))
        d, sol = (M / f"sets/{s}-{run}-{to}.json" for to in ("ask", "sol")); print("questions to decode", len(keep), flush=True)
    cfg = dict(plan["evals"]["final"], data_path=d, solutions_path=sol, batch_size=24, prefill_token_budget=60000, run_name=f"{run}-decode-{s}"); L.run_eval_stage(dict(plan, score_results=True), "final", cfg)
    print(f"RESULT {run} {s} decoded, seconds {time.time() - t0:.0f} GiB {torch.cuda.max_memory_reserved() / 2 ** 30:.1f}", flush=True)
