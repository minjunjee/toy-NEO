#!/usr/bin/env python3
"""One sleep of a Looped mdlARC checkpoint on the evaluation tasks' demonstrations, then a frozen-weight evaluation of all 400 tasks.

    --replay none    the sleep sees the demonstrations of the 400 evaluation tasks alone (the authors' test-time fine-tuning)
    --replay train   the sleep also sees every task of the pretraining set again (--train-assets/challenges.json), so old tasks are
                     replayed beside the new demonstrations
    --epochs 0       no sleep: only the evaluation of --start

The sleep recipe is the authors' (NorMuon 0.0008, AdamW 0.00014, every weight), unless --normuon-lr / --adamw-lr say otherwise. The
evaluation is the base spec's (80 views, one demonstration left out, likelihood ranking of the 20 most voted) or, with --views and
--no-rescore, a cheaper plain-vote decode. The test outputs are read only by the scoring.

    python scripts/arc/mdl_sleep.py --name joint_then_sleep --gpu 1 --start /data/minjun_dev/toy-NEO/runs_mdlarc/loopL-d384-exit-mid6-e330/pretrain/tiny.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdl_stack import EXT, REPO, RUNS, launch, slim_copy, solved_tasks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--replay", choices=("none", "train"), default="none")
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--normuon-lr", type=float, default=0.0008)
    parser.add_argument("--adamw-lr", type=float, default=0.00014)
    parser.add_argument("--train-batch", type=int, default=32)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--views", type=int, default=80)
    parser.add_argument("--no-rescore", action="store_true")
    parser.add_argument("--eval-batch", type=int, help="decode batch size; the base spec's when not given (lower it when the decode runs out of memory)")
    parser.add_argument("--assets", type=Path, default=EXT / "mdl_work/twostage_base/assets", help="priv_challenges.json and solutions.json of the 400 tasks")
    parser.add_argument("--train-assets", type=Path, default=EXT / "mdl_work/twostage_base/assets", help="challenges.json of the pretraining set, for --replay train")
    parser.add_argument("--base-spec", type=Path, default=REPO / "specs/data_squeeze/arc1_d384x6.json")
    args = parser.parse_args()
    if not 0 <= args.gpu <= 3:
        raise SystemExit("GPUs 0 to 3 only (user rule from 2026-12-21)")
    work = EXT / "mdl_work" / args.name
    work.mkdir(parents=True, exist_ok=True)
    tasks = json.loads((args.assets / "priv_challenges.json").read_text())
    solutions = json.loads((args.assets / "solutions.json").read_text())
    if len(tasks) != 400 or set(tasks) != set(solutions):
        raise SystemExit("expected the 400 evaluation tasks with their solutions")
    for t in tasks.values():                                            # the tasks to sleep on never carry a test output
        assert all(set(p) == {"input"} for p in t["test"]), "a test output is in the challenges file"
    base = json.loads(args.base_spec.read_text())
    dataset = dict(base["dataset"], style="finetune")
    defaults = dict(base["defaults"], kept_checkpoint_every=0, rolling_checkpoint_every=0)
    started = time.time()
    checkpoint = args.start
    if args.epochs > 0:
        sleep_tasks = dict(tasks)
        if args.replay == "train":
            old = json.loads((args.train_assets / "challenges.json").read_text())
            if set(old) & set(tasks):
                raise SystemExit("the pretraining set holds evaluation tasks")
            sleep_tasks.update(old)
        copy = work / "sleep"
        slim_copy(copy)
        (copy / "assets/priv_challenges.json").write_text(json.dumps(sleep_tasks))
        run_name = f"{args.name}-sleep"
        spec = {"run_name": run_name, "finetune_only": True, "checkpoint": str(checkpoint), "skip_data_build": True, "skip_evals": True,
                "validate_cuda": False, "score_results": False, "visualize": False, "dataset": dataset, "enable_finetune": True, "defaults": defaults,
                "finetune_defaults": {"epochs": args.epochs, "normuon_lr": args.normuon_lr, "adamw_lr": args.adamw_lr, "batch_size": args.train_batch,
                                      "gradient_accumulation_steps": args.accumulate},
                "finetunes": {"sleep": {}}}
        launch(copy, spec, args.gpu, work / "sleep.log")
        checkpoint = RUNS / run_name / "finetunes" / "sleep" / "tiny.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"no checkpoint after the sleep: {checkpoint}")
        shutil.rmtree(copy)
    copy = work / "eval"
    slim_copy(copy)
    shutil.copy(args.assets / "priv_challenges.json", copy / "assets/priv_challenges.json")
    shutil.copy(args.assets / "solutions.json", copy / "assets/solutions.json")
    run_name = f"{args.name}-eval"
    eval_defaults = dict(base["eval_defaults"], max_augments=args.views)
    if args.no_rescore:
        eval_defaults["inference_rescore"] = False
    if args.eval_batch:
        eval_defaults["batch_size"] = args.eval_batch
    spec = {"run_name": run_name, "eval_only": True, "checkpoint": str(checkpoint), "skip_data_build": True, "validate_cuda": False,
            "score_results": True, "visualize": False, "dataset": dataset, "enable_finetune": False, "defaults": defaults,
            "eval_defaults": eval_defaults, "evals": {"all": {"checkpoint": "checkpoint", "mode": "full-decode"}}}
    launch(copy, spec, args.gpu, work / "eval.log")
    keep = work / "eval_all"
    if keep.exists():
        shutil.rmtree(keep)
    shutil.copytree(copy / "runs" / run_name / "evals" / "all", keep)
    metrics = json.loads((keep / "oracle_score.json").read_text())["metrics"]
    solved = solved_tasks(keep, solutions)
    out = {"name": args.name, "start": str(args.start), "replay": args.replay, "epochs": args.epochs, "views": args.views, "rescore": not args.no_rescore,
           "checkpoint": str(checkpoint), "top-2 %": round(metrics["top2"]["percentage"], 2),
           "plain votes %": round(metrics["top2_votes"]["percentage"], 2) if "top2_votes" in metrics else None,
           "answer among the candidates %": round(metrics["oracle"]["percentage"], 2),
           "tasks with every output right by plain votes, input copies dropped %": round(100 * float(np.mean([solved.get(t, False) for t in tasks])), 2),
           "seconds": round(time.time() - started)}
    (work / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
