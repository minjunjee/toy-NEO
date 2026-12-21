#!/usr/bin/env python3
"""Stack the ARC-AGI-1 evaluation tasks into a Looped mdlARC model batch by batch, each batch by a sleep on its demonstrations.

The start is a model pretrained without any evaluation task (configs/arc_mdl/twostage_base.json, its pretrain stage). The 400
evaluation tasks are cut into --batches batches (np.random.default_rng(--split-seed).permutation of the sorted task names). Stage k
  sleeps      fine-tunes every weight on the demonstration pairs of
                new         batch k alone
                cumulative  batches 1 to k (the demonstrations of earlier batches are kept and replayed)
              with the authors' test-time fine-tuning recipe (NorMuon 0.0008, AdamW 0.00014, --epochs epochs), from stage k-1's weights
  evaluates   decodes all 400 tasks with frozen weights, --views augmented views with one demonstration left out, plain votes
The test outputs are read only by the scoring of an evaluation. Reported after every stage, per batch: the share of tasks whose every
test output is among the two most voted candidates. A batch is "slept" once its stage has run and "only read" before that; whether
the only-read batches rise as more batches are slept is the question.

Every launch runs the mdlARC launcher in a slim copy of the repository with its own assets (the launcher reads the tasks to sleep on
and the tasks to evaluate from the same file, so the two need different copies).

    python scripts/arc/mdl_stack.py --name stack_new --variant new --gpu 1 \
        --start /data/minjun_dev/toy-NEO/runs_mdlarc/neo-twostage-base-d384-e330-ft180/pretrain/tiny.pt
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EXT = Path("/data/minjun_dev/toy-NEO/arc/external")
REPO = EXT / "mdlARC"
PYTHON = EXT / "venv_mdl211/bin/python"
RUNS = Path("/data/minjun_dev/toy-NEO/runs_mdlarc")
UUID = ("GPU-c861f2ac-33da-9aee-cb8c-422d510234b8", "GPU-50776127-27b1-9aa1-3419-85b292da4f04", "GPU-37da427c-e23c-7d0f-9283-075083ce9ac9",
        "GPU-a7b392fa-70f7-934d-38c5-898360e57d31", "GPU-6c3df329-6760-6320-4613-e6a25973be69", "GPU-446f0d79-347a-62cb-f394-be4a9f8b410e",
        "GPU-23d6f53a-13cb-5e0e-0db3-e9eeb686e419")                     # GPUs 0 to 6; GPU 7 is never used
SKIP = ("assets", "assets_tmp", "runs", ".git", "docs", "kaggle_submissions", "data_generation", "visualiser", "tests")


def slim_copy(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns(*SKIP))
    (dst / "assets").mkdir()


def launch(copy: Path, spec: dict, gpu: int, log: Path) -> None:
    spec_path = copy / "specs" / "neo_stage.json"
    spec_path.write_text(json.dumps(spec, indent=2))
    env = dict(os.environ, MDLARC_RUNS_DIR=str(RUNS), CUDA_VISIBLE_DEVICES=UUID[gpu])
    with log.open("w") as f:
        subprocess.run([str(PYTHON), "launch_run.py", "--config", str(spec_path)], cwd=copy, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def solved_tasks(eval_dir: Path, solutions: dict) -> dict:
    """task -> every test output is among the two most voted candidates (input copies dropped, ties in the file's order)."""
    with gzip.open(eval_dir / "candidates.json.gz", "rt") as f:
        dump = json.load(f)
    hit = {}
    for pair in dump["pairs"]:
        cands = sorted((c for c in pair["candidates"] if not c.get("input_copy")), key=lambda c: -c["count"])[:2]
        truth = solutions[str(pair["task_id"])][int(pair["pair_index"])]
        hit.setdefault(str(pair["task_id"]), []).append(any(c["grid"] == truth for c in cands))
    return {t: all(v) for t, v in hit.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--variant", choices=("new", "cumulative"), required=True)
    parser.add_argument("--start", type=Path, required=True, help="checkpoint pretrained without the evaluation tasks")
    parser.add_argument("--assets", type=Path, default=EXT / "mdl_work/twostage_base/assets", help="priv_challenges.json and solutions.json of the 400 tasks")
    parser.add_argument("--base-spec", type=Path, default=REPO / "specs/data_squeeze/arc1_d384x6.json")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--train-batch", type=int, default=32)
    parser.add_argument("--accumulate", type=int, default=1, help="batches a sleep update is accumulated over")
    parser.add_argument("--eval-batch", type=int, help="decode batch size; the base spec's when not given")
    args = parser.parse_args()
    if not 0 <= args.gpu <= 3:
        raise SystemExit("GPUs 0 to 3 only (user rule from 2026-12-21)")
    work = EXT / "mdl_work" / args.name
    work.mkdir(parents=True, exist_ok=True)
    tasks_all = json.loads((args.assets / "priv_challenges.json").read_text())
    solutions = json.loads((args.assets / "solutions.json").read_text())
    names = sorted(tasks_all)
    if len(names) != 400 or set(names) != set(solutions):
        raise SystemExit("expected the 400 evaluation tasks with their solutions")
    for t in tasks_all.values():                                        # the tasks to sleep on never carry a test output
        assert all(set(p) == {"input"} for p in t["test"]), "a test output is in the challenges file"
    order = np.random.default_rng(args.split_seed).permutation(len(names))
    batches = [sorted(names[i] for i in part) for part in np.array_split(order, args.batches)]
    base = json.loads(args.base_spec.read_text())
    dataset = dict(base["dataset"], style="finetune")
    defaults = dict(base["defaults"], kept_checkpoint_every=0, rolling_checkpoint_every=0)

    def evaluate(stage: int, checkpoint: Path) -> dict:
        copy = work / "eval"
        slim_copy(copy)
        shutil.copy(args.assets / "priv_challenges.json", copy / "assets/priv_challenges.json")
        shutil.copy(args.assets / "solutions.json", copy / "assets/solutions.json")
        run_name = f"{args.name}-eval{stage}"
        spec = {"run_name": run_name, "eval_only": True, "checkpoint": str(checkpoint), "skip_data_build": True, "validate_cuda": False,
                "score_results": True, "visualize": False, "dataset": dataset, "enable_finetune": False, "defaults": defaults,
                "eval_defaults": dict(base["eval_defaults"], max_augments=args.views, inference_rescore=False, **({"batch_size": args.eval_batch} if args.eval_batch else {})),
                "evals": {"all": {"checkpoint": "checkpoint", "mode": "full-decode"}}}
        launch(copy, spec, args.gpu, work / f"eval{stage}.log")
        keep = work / f"eval{stage}"
        if keep.exists():
            shutil.rmtree(keep)
        shutil.copytree(copy / "runs" / run_name / "evals" / "all", keep)
        solved = solved_tasks(keep, solutions)
        row = {"stage": stage, "all": round(100 * float(np.mean([solved.get(t, False) for t in names])), 2)}
        for b, members in enumerate(batches, start=1):
            row[f"batch {b}, {'slept' if b <= stage else 'only read'}"] = round(100 * float(np.mean([solved.get(t, False) for t in members])), 2)
        return row

    started = time.time()
    rows = []
    summary = work / "summary.json"
    checkpoint = args.start
    rows.append(evaluate(0, checkpoint))
    print(json.dumps(rows[-1]), flush=True)
    for k in range(1, args.batches + 1):
        members = batches[k - 1] if args.variant == "new" else [t for b in batches[:k] for t in b]
        copy = work / f"sleep{k}"
        slim_copy(copy)
        (copy / "assets/priv_challenges.json").write_text(json.dumps({t: tasks_all[t] for t in members}))
        run_name = f"{args.name}-sleep{k}"
        spec = {"run_name": run_name, "finetune_only": True, "checkpoint": str(checkpoint), "skip_data_build": True, "skip_evals": True,
                "validate_cuda": False, "score_results": False, "visualize": False, "dataset": dataset, "enable_finetune": True, "defaults": defaults,
                "finetune_defaults": {"epochs": args.epochs, "normuon_lr": 0.0008, "adamw_lr": 0.00014, "batch_size": args.train_batch,
                                      "gradient_accumulation_steps": args.accumulate},
                "finetunes": {"sleep": {}}}
        launch(copy, spec, args.gpu, work / f"sleep{k}.log")
        checkpoint = RUNS / run_name / "finetunes" / "sleep" / "tiny.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"no checkpoint after sleep {k}: {checkpoint}")
        shutil.rmtree(copy)
        rows.append(evaluate(k, checkpoint))
        print(json.dumps(rows[-1]), flush=True)
        summary.write_text(json.dumps({"name": args.name, "variant": args.variant, "start": str(args.start), "epochs": args.epochs, "views": args.views,
                                       "batches": batches, "rows": rows, "seconds": round(time.time() - started)}, indent=1))
    print(json.dumps({"written": str(summary), "seconds": round(time.time() - started)}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
