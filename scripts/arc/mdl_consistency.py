#!/usr/bin/env python3
"""Re-rank the pooled candidates of several Looped mdlARC models by how well each candidate, taken as one more demonstration,
explains the task's real demonstrations.

For a test input x with candidate answers y_1 .. y_K (the K candidates with the most pooled votes, scripts/arc/mdl_pool.py filters):
    for every real demonstration j of the task, a pseudo-task is built whose demonstrations are the other real demonstrations plus
    the pair (x, y_c), and whose test input is demonstration j's input; the scoring model gives the log-likelihood of demonstration
    j's real output (the mdlARC launcher's "rescore" evaluation mode, summed over its views);
    the consistency of y_c is the sum of those log-likelihoods over j.
A right answer is a pair that obeys the task's rule, so adding it should not make the real demonstrations harder to predict; a wrong
answer contradicts them. No test output is read before the scoring at the end.

The two rules, fixed before any score of them was looked at:
    A  the two candidates with the highest consistency are the two attempts (ties to the candidate with more pooled votes)
    B  attempt 1 is the candidate with the most pooled votes; attempt 2 is the most consistent of the other candidates
Compared with the pooled-vote top 2 on the same candidates.

    python scripts/arc/mdl_consistency.py --gpu 2 --scorer rearc_s44 --members repro_rearc rearc_s43 rearc_s44 rearc_s45 rearc_s46 rearc_s47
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

RUNS = Path("/data/minjun_dev/toy-NEO/runs_mdlarc")


def member(name: str) -> dict:
    copy = EXT / "mdl_work" / name
    evals = sorted(copy.glob("runs/*/evals/final"))
    specs = sorted((copy / "specs/neo").glob("*_b16.json"))
    if len(evals) != 1 or len(specs) != 1:
        raise SystemExit(f"{name}: expected one evals/final and one spec, found {len(evals)} and {len(specs)}")
    spec = json.loads(specs[0].read_text())
    checkpoint = RUNS / spec["run_name"] / "pretrain" / "tiny.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"{name}: no checkpoint {checkpoint}")
    return {"name": name, "copy": copy, "eval": evals[0], "spec": spec, "checkpoint": checkpoint}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--members", nargs="+", required=True, help="work copies under mdl_work whose candidates are pooled")
    parser.add_argument("--scorer", required=True, help="work copy whose model scores the pseudo-tasks")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=96)
    parser.add_argument("--name", default="consistency")
    parser.add_argument("--limit", type=int, help="only the first N tasks in sorted order, for a timing run")
    parser.add_argument("--dry-run", action="store_true", help="build the pseudo-tasks and stop before the scoring")
    args = parser.parse_args()
    if not 0 <= args.gpu <= 3:
        raise SystemExit("GPUs 0 to 3 only (user rule from 2026-12-21)")
    work = EXT / "mdl_work" / args.name
    work.mkdir(parents=True, exist_ok=True)
    members = [member(m) for m in args.members]
    scorer = member(args.scorer)
    solutions = json.loads((scorer["copy"] / "assets/solutions.json").read_text())
    challenges = json.loads((scorer["copy"] / "assets/challenges.json").read_text())
    names = sorted(solutions)[: args.limit] if args.limit else sorted(solutions)
    for t in names:                                                     # the evaluation tasks carry no test output in the scorer's data
        assert all("output" not in p for p in challenges[t]["test"]), f"{t}: a test output is in the challenges file"

    # 1. pooled candidates, as in mdl_pool_rescore.py
    votes, seen = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
    for m in members:
        for key, cands in load(m["eval"]).items():
            for grid, count, _ in cands:
                votes[key][grid] += count; seen[key][grid] += 1
    keys = sorted(k for k in votes if k[0] in set(names))
    pooled = {key: sorted(votes[key], key=lambda g: (-votes[key][g], -seen[key][g]))[: args.top_k] for key in keys}

    # 2. pseudo-tasks: one a (test output, candidate, held-out demonstration)
    pseudo, answers, cand_file, index = {}, {}, [], {}
    for (t, i) in keys:
        demos = challenges[t]["train"]
        x = challenges[t]["test"][i]["input"]
        for c, grid in enumerate(pooled[(t, i)]):
            extra = {"input": x, "output": [list(r) for r in grid]}
            for j, held in enumerate(demos):
                pid = f"{t}x{i}c{c}j{j}"
                pseudo[pid] = {"train": [d for k, d in enumerate(demos) if k != j] + [extra], "test": [{"input": held["input"]}]}
                answers[pid] = [held["output"]]
                cand_file.append({"task_id": pid, "pair_index": 0, "candidates": [{"grid": held["output"], "count": 1, "input_copy": False}]})
                index[pid] = ((t, i), c)
    print(json.dumps({"tasks": len(names), "test outputs": len(keys), "pseudo-tasks": len(pseudo), "top k": args.top_k, "views": args.views}), flush=True)

    # 3. the scoring model's log-likelihood of every held-out demonstration output
    copy = work / "copy"
    slim_copy(copy)
    (copy / "assets/challenges.json").write_text(json.dumps(pseudo))
    (copy / "assets/solutions.json").write_text(json.dumps(answers))
    cand_path = work / "pseudo_candidates.json.gz"
    with gzip.open(cand_path, "wt") as f:
        json.dump({"format": 1, "pairs": cand_file}, f)
    run_name = f"{args.name}-{args.scorer}"
    spec = dict(scorer["spec"], run_name=run_name, eval_only=True, checkpoint=str(scorer["checkpoint"]), skip_data_build=True, validate_cuda=False,
                enable_finetune=False, score_results=False, visualize=False)
    spec.pop("pretrain", None)
    spec["dataset"] = dict(scorer["spec"]["dataset"], add_rearc=None)       # the evaluation reads challenges.json alone
    spec["eval_defaults"] = dict(scorer["spec"]["eval_defaults"], batch_size=args.eval_batch, max_augments=args.views)
    spec["evals"] = {"consistency": {"checkpoint": "checkpoint", "mode": "rescore", "candidates_path": str(cand_path), "rescore_top_k": 1}}
    if args.dry_run:
        print(json.dumps({"dry run": str(copy), "spec evals": spec["evals"], "eval defaults": spec["eval_defaults"]}))
        return
    started = time.time()
    launch(copy, spec, args.gpu, work / f"{args.scorer}.log")
    report = json.loads((copy / "runs" / run_name / "evals" / "consistency" / "rescore.json").read_text())
    shutil.copy(copy / "runs" / run_name / "evals" / "consistency" / "rescore.json", work / f"rescore_{args.scorer}.json")
    shutil.rmtree(copy)

    # 4. consistency of every candidate and the two rules
    total = {key: [0.0] * len(pooled[key]) for key in keys}
    counted = {key: [0] * len(pooled[key]) for key in keys}
    for pair in report["pairs"]:
        key, c = index[str(pair["task_id"])]
        ll = pair["candidates"][0]["log_likelihood"]
        total[key][c] += float("-inf") if ll is None else float(ll)
        counted[key][c] += 1
    for (t, i) in keys:
        assert all(n == len(challenges[t]["train"]) for n in counted[(t, i)]), f"{t}: a pseudo-task of a candidate was not scored"
    rule_a = {key: [pooled[key][c] for c in sorted(range(len(pooled[key])), key=lambda c: (-total[key][c], c))[:2]] for key in keys}
    rule_b = {}
    for key in keys:
        rest = sorted(range(1, len(pooled[key])), key=lambda c: (-total[key][c], c))
        rule_b[key] = [pooled[key][0]] + [pooled[key][c] for c in rest[:1]]
    part = {t: solutions[t] for t in names}
    out = {"members": args.members, "scorer": args.scorer, "tasks": len(names), "top k": args.top_k, "views": args.views, "pseudo-tasks": len(pseudo)}
    for label, picks in (("pooled votes", {k: v[:2] for k, v in pooled.items()}), ("rule A, the two most consistent", rule_a),
                         ("rule B, vote winner then the most consistent of the rest", rule_b), ("answer among the top k", pooled)):
        points, full = score(picks, part)
        out[label + ", top-2 %"] = round(100 * points / len(names), 2)
        out[label + ", tasks fully solved"] = full
    out["seconds"] = round(time.time() - started)
    (work / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
