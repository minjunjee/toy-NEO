#!/usr/bin/env python3
"""A Looped mdlARC that is trained to say only which cells of a grid change, on the ARC tasks whose grids keep their size.

Every output is replaced by the grid of the changed cells: 1 where the output differs from the input, 0 elsewhere. The network, the
training and the decoding are the author's (specs/data_squeeze/arc1_d384x6.json). The question is whether a model that has nothing else to
do finds the cells of a new task more often than the cells that change in the answers of a model that writes whole outputs
(scripts/arc/mdl_mask.py on that model's saved answers).

  read_only   trained on the known tasks alone, the evaluation tasks are read from their demonstrations with frozen weights
  joint       the demonstrations of the evaluation tasks are trained on too, as in the author's setting
Known tasks are those of the RE-ARC-free setting (ARC-AGI-1 training tasks, ConceptARC, ARC-AGI-2 tasks that do not overlap ARC-AGI-1). With
--rearc (joint only) it is the author's best setting: the ARC-AGI-1 training tasks are seen through RE-ARC's 1,000 generated examples each,
ten an epoch, and grids are scaled at random; the decoding stays plain votes over the turned and recoloured views, since the guards and the
ranking by likelihood were made for whole outputs. The outputs of the evaluation tests are used to score and nowhere else.

    python scripts/arc/mdl_cells.py --mode read_only --gpu 2
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdl_mask import ASSETS, keeps_size  # noqa: E402
from mdl_stack import EXT, REPO, launch, slim_copy  # noqa: E402


def cells(x, y) -> list:
    """1 where the grids differ; all 0 when their sizes do."""
    x, y = np.array(x), np.array(y)
    return (x != y).astype(int).tolist() if x.shape == y.shape else np.zeros_like(x).tolist()


def recast(task: dict) -> dict:
    return {part: [{**p, "output": cells(p["input"], p["output"])} if "output" in p else dict(p) for p in pairs] for part, pairs in task.items()}


def scored(folder: Path, solutions: dict, tasks: dict) -> dict:
    """task -> (the cells of every test input among the two most voted grids, among all)."""
    with gzip.open(folder / "candidates.json.gz", "rt") as f:
        pairs = json.load(f)["pairs"]
    got = {}
    for pair in pairs:
        name, at = str(pair["task_id"]), int(pair["pair_index"])
        ranked = [c["grid"] for c in sorted(pair["candidates"], key=lambda c: -c["count"])]
        truth = solutions[name][at]
        got.setdefault(name, []).append((truth in ranked[:2], truth in ranked))
    return {t: tuple(all(r[k] for r in rows) for k in range(2)) for t, rows in got.items() if t in tasks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("read_only", "joint"), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=330)
    parser.add_argument("--views", type=int, help="16 for read_only and 80 for joint when not given, as the runs they are set against")
    parser.add_argument("--train-batch", type=int, default=32)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="cells")
    parser.add_argument("--rearc", action="store_true", help="the author's best setting")
    parser.add_argument("--dry", action="store_true", help="only build the assets and say what they hold")
    args = parser.parse_args()
    if not 0 <= args.gpu <= 3:
        raise SystemExit("GPUs 0 to 3 only")
    if args.rearc and args.mode != "joint":
        raise SystemExit("--rearc goes with --mode joint")
    known, tasks, solutions = (json.loads((ASSETS / f"{n}.json").read_text()) for n in ("challenges", "priv_challenges", "solutions"))
    if len(tasks) != 400 or set(known) & set(tasks):
        raise SystemExit("expected 400 evaluation tasks and known tasks without them")
    asked = {t: recast(d) for t, d in tasks.items() if keeps_size(d)}
    truth = {t: [cells(p["input"], y) for p, y in zip(tasks[t]["test"], solutions[t])] for t in asked}
    learned = {t: recast(d) for t, d in known.items() if keeps_size(d)}
    base = json.loads((REPO / "specs/data_squeeze/arc1_d384x6.json").read_text())
    if args.rearc:                                                       # the tasks of the best run, their outputs recast in the same way
        best = EXT / "mdl_work/repro_rearc"
        base = json.loads((best / "specs/neo/repro_rearc_b16.json").read_text())
        others, generated = (json.loads((best / "assets" / f).read_text()) for f in ("challenges.json", "rearc_challenges.json"))
        if set(tasks) - set(others) or any("output" in p for t in tasks for p in others[t]["test"]):
            raise SystemExit("expected the evaluation tasks in the best run's file, without a test output")
        learned = {t: recast(d) for t, d in others.items() if t not in tasks and keeps_size(d)}
        generated = {t: recast(d) for t, d in generated.items() if keeps_size(d)}
    views = args.views or (16 if args.mode == "read_only" else 80)
    label = f"{args.tag}-{args.mode.replace('_', '-')}{'-rearc' if args.rearc else ''}-s{args.seed}"
    copy = EXT / "mdl_work" / args.tag / label
    copy.parent.mkdir(parents=True, exist_ok=True)
    slim_copy(copy)
    if args.mode == "read_only":
        (copy / "assets/challenges.json").write_text(json.dumps(learned))
        (copy / "assets/priv_challenges.json").write_text(json.dumps(asked))
    else:
        (copy / "assets/challenges.json").write_text(json.dumps({**learned, **asked}))
    if args.rearc:
        (copy / "assets/rearc_challenges.json").write_text(json.dumps(generated))
        print(json.dumps({"tasks seen through generated examples": len(generated), "examples each, least and most": [min(len(d["train"]) for d in generated.values()), max(len(d["train"]) for d in generated.values())]}), flush=True)
    (copy / "assets/solutions.json").write_text(json.dumps(truth))
    print(json.dumps({"known tasks that keep the size": len(learned), "evaluation tasks": len(asked), "pairs learned": sum(len(d["train"]) for d in learned.values()) + (sum(len(d["train"]) for d in asked.values()) if args.mode == "joint" else 0),
                      "median share of changed cells": round(float(np.median([np.mean(p["output"]) for d in learned.values() for p in d["train"]])), 3)}), flush=True)
    if args.dry:
        return
    spec = {"run_name": label, "skip_data_build": True, "validate_cuda": False, "score_results": True, "visualize": False, "dataset": dict(base["dataset"], style="finetune" if args.mode == "read_only" else "pretrain"),
            "enable_finetune": False, "defaults": dict(base["defaults"], kept_checkpoint_every=0, rolling_checkpoint_every=0, epochs=args.epochs, batch_size=args.train_batch, gradient_accumulation_steps=args.accumulate, seed=args.seed),
            "pretrain": {"epochs": args.epochs, "checkpoint_epochs": []}, "eval_defaults": dict(base["eval_defaults"], max_augments=views, inference_rescore=False, **({"batch_size": 96} if args.rearc else {})),
            "evals": {"final": {"checkpoint": "pretrain.final", "mode": "full-decode"}}}
    if args.rearc:
        spec["defaults"].update(inference_symbolic_guards=False, inference_scale_views=False, inference_rescore=False)
    started, log = time.time(), copy.parent / f"{label}.log"
    launch(copy, spec, args.gpu, log)
    keep = copy.parent / f"{label}_eval"
    shutil.rmtree(keep, ignore_errors=True)
    shutil.copytree(copy / "runs" / label / "evals" / "final", keep)
    got = scored(keep, truth, asked)
    out = {"mode": args.mode, "known tasks": len(learned), "evaluation tasks": len(asked), "epochs": args.epochs, "views": views, "seed": args.seed,
           "cells right, two attempts %": round(100 * float(np.mean([got.get(t, (False, False))[0] for t in asked])), 2), "cells among all candidates %": round(100 * float(np.mean([got.get(t, (False, False))[1] for t in asked])), 2),
           "seconds": round(time.time() - started), "per task": {t: list(got.get(t, (False, False))) for t in asked}}
    (copy.parent / f"{label}.json").write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "per task"}), flush=True)


if __name__ == "__main__":
    main()
