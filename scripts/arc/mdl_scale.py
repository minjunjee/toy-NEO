#!/usr/bin/env python3
"""How much a Looped mdlARC model solves of tasks it never trained on, by reading their demonstrations with frozen weights, as the
number of tasks it knows grows.

The pretraining set of configs/arc_mdl/twostage_base.json (ARC-AGI-1 training tasks, ConceptARC, the ARC-AGI-2 tasks that do not
overlap ARC-AGI-1; no evaluation task) is cut to nested random subsets: np.random.default_rng(--seed).permutation of the sorted task
names, the first --fraction of them. For each fraction a model is pretrained from scratch with the base spec (same epochs, so a
smaller set means fewer updates; the last epoch's exact accuracy on the training sequences is recorded to show whether the model fit
its set), then the 400 evaluation tasks are decoded with frozen weights, --views views, plain votes. The whole set at the same
evaluation is stage 0 of scripts/arc/mdl_stack.py.

    python scripts/arc/mdl_scale.py --gpu 1 --fractions 0.125 0.25 0.5
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdl_stack import EXT, REPO, RUNS, launch, slim_copy, solved_tasks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--fractions", type=float, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=330)
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--assets", type=Path, default=EXT / "mdl_work/twostage_base/assets")
    parser.add_argument("--base-spec", type=Path, default=REPO / "specs/data_squeeze/arc1_d384x6.json")
    parser.add_argument("--tag", default="scale")
    parser.add_argument("--train-batch", type=int, help="sequences in a batch; the base spec's when not given")
    parser.add_argument("--accumulate", type=int, help="batches an update is accumulated over; the base spec's when not given")
    args = parser.parse_args()
    if not 0 <= args.gpu <= 3:
        raise SystemExit("GPUs 0 to 3 only (user rule from 2026-12-21)")
    known = json.loads((args.assets / "challenges.json").read_text())
    tasks = json.loads((args.assets / "priv_challenges.json").read_text())
    solutions = json.loads((args.assets / "solutions.json").read_text())
    if len(tasks) != 400 or set(tasks) != set(solutions) or set(known) & set(tasks):
        raise SystemExit("expected 400 evaluation tasks with solutions and a pretraining set without them")
    names = sorted(known)
    order = np.random.default_rng(args.seed).permutation(len(names))
    base = json.loads(args.base_spec.read_text())
    dataset = dict(base["dataset"], style="finetune")
    defaults = dict(base["defaults"], kept_checkpoint_every=0, rolling_checkpoint_every=0, epochs=args.epochs)
    if args.train_batch:
        defaults["batch_size"] = args.train_batch
    if args.accumulate:
        defaults["gradient_accumulation_steps"] = args.accumulate
    work = EXT / "mdl_work" / args.tag
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for fraction in args.fractions:
        started = time.time()
        n = max(1, round(fraction * len(names)))
        members = sorted(names[i] for i in order[:n])
        label = f"{args.tag}-n{n}-s{args.seed}"
        copy = work / label
        slim_copy(copy)
        (copy / "assets/challenges.json").write_text(json.dumps({t: known[t] for t in members}))
        shutil.copy(args.assets / "priv_challenges.json", copy / "assets/priv_challenges.json")
        shutil.copy(args.assets / "solutions.json", copy / "assets/solutions.json")
        spec = {"run_name": label, "skip_data_build": True, "validate_cuda": False, "score_results": True, "visualize": False, "dataset": dataset,
                "enable_finetune": False, "defaults": defaults, "pretrain": {"epochs": args.epochs, "checkpoint_epochs": []},
                "eval_defaults": dict(base["eval_defaults"], max_augments=args.views, inference_rescore=False),
                "evals": {"read_only": {"checkpoint": "pretrain.final", "mode": "full-decode"}}}
        log = work / f"{label}.log"
        launch(copy, spec, args.gpu, log)
        keep = work / f"{label}_eval"
        if keep.exists():
            shutil.rmtree(keep)
        shutil.copytree(copy / "runs" / label / "evals" / "read_only", keep)
        shutil.rmtree(copy)
        metrics = json.loads((keep / "oracle_score.json").read_text())["metrics"]
        solved = solved_tasks(keep, solutions)
        fits = re.findall(r"exact_output_accuracy=([0-9.]+)%", log.read_text())
        rows.append({"known tasks": n, "of": len(names), "epochs": args.epochs, "views": args.views,
                     "training sequences exact in the last epoch %": float(fits[-1]) if fits else None,
                     "read only, top-2 %": round(metrics["top2"]["percentage"], 2), "answer among the candidates %": round(metrics["oracle"]["percentage"], 2),
                     "read only, every output right %": round(100 * float(np.mean([solved.get(t, False) for t in tasks])), 2),
                     "checkpoint": str(RUNS / label / "pretrain" / "tiny.pt"), "seconds": round(time.time() - started)})
        print(json.dumps(rows[-1]), flush=True)
        (work / f"summary_s{args.seed}.json").write_text(json.dumps({"seed": args.seed, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
