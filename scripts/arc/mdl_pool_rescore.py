#!/usr/bin/env python3
"""Pick the two answers of every test output from the pooled candidates of several Looped mdlARC models by the models' summed
likelihood.

The rule, fixed before any score of it was looked at, is the authors' single-model rule carried over to several models:
    1. pool   a candidate's votes are summed over the models after dropping, per model, input copies and guard-rejected candidates
              (scripts/arc/mdl_pool.py); the --top-k candidates with the most pooled votes go on
    2. score  every model scores every such candidate: the log-likelihood of the candidate as the test output, summed over that
              model's decode views (the mdlARC launcher's "rescore" evaluation mode on the pooled candidate file)
    3. pick   the two candidates with the highest log-likelihood summed over the models are the two attempts
The test outputs are read only by the scoring at the end.

    python scripts/arc/mdl_pool_rescore.py --gpu 1 --members repro_rearc rearc_s43 rearc_s44 rearc_s45
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdl_pool import load, score  # noqa: E402
from mdl_stack import EXT, launch, slim_copy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--members", nargs="+", required=True, help="work copies under mdl_work, each with one run that has evals/final and a spec in specs/neo")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--eval-batch", type=int, default=96)
    parser.add_argument("--name", default="pool_rescore")
    args = parser.parse_args()
    if not 0 <= args.gpu <= 3:
        raise SystemExit("GPUs 0 to 3 only (user rule from 2026-12-21)")
    work = EXT / "mdl_work" / args.name
    work.mkdir(parents=True, exist_ok=True)
    members = []
    for m in args.members:
        copy = EXT / "mdl_work" / m
        evals = sorted(copy.glob("runs/*/evals/final"))
        specs = sorted((copy / "specs/neo").glob("*_b16.json"))
        if len(evals) != 1 or len(specs) != 1:
            raise SystemExit(f"{m}: expected one evals/final and one spec, found {len(evals)} and {len(specs)}")
        spec = json.loads(specs[0].read_text())
        checkpoint = Path("/data/minjun_dev/toy-NEO/runs_mdlarc") / spec["run_name"] / "pretrain" / "tiny.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"{m}: no checkpoint {checkpoint}")
        members.append({"name": m, "copy": copy, "eval": evals[0], "spec": spec, "checkpoint": checkpoint})
    solutions = json.loads((members[0]["copy"] / "assets/solutions.json").read_text())

    # 1. pool
    votes, seen = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
    for m in members:
        for key, cands in load(m["eval"]).items():
            for grid, count, _ in cands:
                votes[key][grid] += count; seen[key][grid] += 1
    pooled = {key: sorted(votes[key], key=lambda g: (-votes[key][g], -seen[key][g]))[: args.top_k] for key in votes}
    pool_path = work / "pooled_candidates.json.gz"
    with gzip.open(pool_path, "wt") as f:
        json.dump({"format": 1, "pairs": [{"task_id": t, "pair_index": i,
                                           "candidates": [{"grid": [list(r) for r in g], "count": votes[(t, i)][g], "input_copy": False} for g in pooled[(t, i)]]}
                                          for (t, i) in sorted(pooled)]}, f)
    by_votes, full_votes = score({k: v[:2] for k, v in pooled.items()}, solutions)

    # 2. every model scores the pooled candidates
    total = {key: [0.0] * len(pooled[key]) for key in pooled}
    started = time.time()
    for m in members:
        copy = work / f"copy_{m['name']}"
        slim_copy(copy)
        (copy / "assets").rmdir()
        (copy / "assets").symlink_to(m["copy"] / "assets")            # the member's own data, read only: the prompts its decode used
        run_name = f"{args.name}-{m['name']}"
        spec = dict(m["spec"], run_name=run_name, eval_only=True, checkpoint=str(m["checkpoint"]), skip_data_build=True, validate_cuda=False,
                    enable_finetune=False, score_results=False, visualize=False)
        spec.pop("pretrain", None)
        spec["eval_defaults"] = dict(m["spec"]["eval_defaults"], batch_size=args.eval_batch)
        spec["evals"] = {"pool": {"checkpoint": "checkpoint", "mode": "rescore", "candidates_path": str(pool_path), "rescore_top_k": args.top_k}}
        launch(copy, spec, args.gpu, work / f"{m['name']}.log")
        report = json.loads((copy / "runs" / run_name / "evals" / "pool" / "rescore.json").read_text())
        shutil.copy(copy / "runs" / run_name / "evals" / "pool" / "rescore.json", work / f"rescore_{m['name']}.json")
        for pair in report["pairs"]:
            key = (str(pair["task_id"]), int(pair["pair_index"]))
            if len(pair["candidates"]) != len(pooled[key]) or any(c["count"] != votes[key][g] for c, g in zip(pair["candidates"], pooled[key])):
                raise SystemExit(f"{m['name']}: the scored candidates of {key} are not the pooled ones in the pooled order")
            for j, c in enumerate(pair["candidates"]):
                ll = c["log_likelihood"]
                total[key][j] += float("-inf") if ll is None else float(ll)
        m["likelihood rule on the pooled candidates %"] = report["rules"]["likelihood"].get("percentage")
        (copy / "assets").unlink()
        shutil.rmtree(copy)
        print(json.dumps({"scored by": m["name"], "its own likelihood on the pooled candidates %": m["likelihood rule on the pooled candidates %"], "seconds": round(time.time() - started)}), flush=True)

    # 3. pick
    picks = {key: [pooled[key][j] for j in sorted(range(len(pooled[key])), key=lambda j: -total[key][j])[:2]] for key in pooled}
    by_ll, full_ll = score(picks, solutions)
    among, full_among = score(pooled, solutions)
    n = len(solutions)
    out = {"members": [m["name"] for m in members], "top k": args.top_k,
           "pooled votes, top-2 %": round(100 * by_votes / n, 2), "pooled votes, tasks fully solved": full_votes,
           "pooled likelihood, top-2 %": round(100 * by_ll / n, 2), "pooled likelihood, tasks fully solved": full_ll,
           "answer among the pooled top k %": round(100 * among / n, 2),
           "each member's own likelihood on the pooled candidates %": {m["name"]: m["likelihood rule on the pooled candidates %"] for m in members},
           "seconds": round(time.time() - started)}
    (work / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
