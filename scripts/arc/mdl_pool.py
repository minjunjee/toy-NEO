#!/usr/bin/env python3
"""Pool the saved candidates of several Looped mdlARC decodes and score the pooled top-2 on the evaluation answers.

A full decode of the mdlARC code writes candidates.json.gz: for every test output, every distinct candidate grid (mapped back to the
original frame) with the number of views that produced it, a flag when it equals the test input, and, when the decode ran them, the
symbolic guard that rejects it and its summed log-likelihood (src/utils.py, write_candidate_dump).

The pooled rule, fixed before any pooled score was looked at:
    a candidate's votes are summed over the models, after dropping, per model, input copies and guard-rejected candidates;
    the two candidates with the most pooled votes are the two attempts; ties go to the candidate more models produced, then to the
    higher mean log-likelihood where models scored it, then to the first one met.
Scoring is the benchmark's: the share of a task's test outputs that either attempt matches, summed over tasks.

Also printed, for reading only: each model's own plain-vote top-2 under the same filters, and the share of test outputs whose answer is
among the pooled candidates at all.

    python scripts/arc/mdl_pool.py --solutions <work copy>/assets/solutions.json --runs runs_mdlarc/A/evals/final runs_mdlarc/B/evals/final
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> dict:
    """{(task, pair index): [(grid as tuple, votes, log-likelihood or None)]} with input copies and guard-rejected candidates dropped."""
    with gzip.open(path / "candidates.json.gz", "rt") as f:
        dump = json.load(f)
    if dump.get("format") != 1:
        raise ValueError(f"{path}: unknown candidate format {dump.get('format')}")
    out = {}
    for pair in dump["pairs"]:
        kept = []
        for c in pair["candidates"]:
            if c.get("input_copy") or c.get("guard"):
                continue
            kept.append((tuple(tuple(int(v) for v in row) for row in c["grid"]), int(c["count"]), c.get("log_likelihood")))
        out[(str(pair["task_id"]), int(pair["pair_index"]))] = kept
    return out


def top2(cands: dict) -> list:
    """cands: grid -> (votes, models, mean log-likelihood or -inf); the two attempts."""
    order = sorted(cands.items(), key=lambda kv: (-kv[1][0], -kv[1][1], -kv[1][2]))
    return [g for g, _ in order[:2]]


def score(picks: dict, solutions: dict) -> tuple:
    """(score, tasks fully solved): mean over a task's test outputs of 'either attempt is right', summed over tasks."""
    total, full = 0.0, 0
    for task, outputs in solutions.items():
        hits = [any(g == tuple(tuple(r) for r in truth) for g in picks.get((task, i), [])) for i, truth in enumerate(outputs)]
        if hits:
            total += sum(hits) / len(hits)
            full += all(hits)
    return total, full


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="evaluation folders that hold candidates.json.gz")
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    solutions = json.loads(args.solutions.read_text())
    n = len(solutions)
    models = [load(r) for r in args.runs]
    report = {"tasks": n, "models": [str(r) for r in args.runs], "each model, plain votes after its filters": []}
    for run, m in zip(args.runs, models):
        picks = {k: top2({g: (v, 1, ll if ll is not None else float("-inf")) for g, v, ll in c}) for k, c in m.items()}
        s, full = score(picks, solutions)
        report["each model, plain votes after its filters"].append({"run": str(run), "top-2 %": round(100 * s / n, 2), "tasks fully solved": full})
    pooled, oracle = {}, {}
    keys = set().union(*[set(m) for m in models])
    for k in keys:
        votes, seen, lls = defaultdict(int), defaultdict(int), defaultdict(list)
        for m in models:
            for g, v, ll in m.get(k, []):
                votes[g] += v; seen[g] += 1
                if ll is not None:
                    lls[g].append(ll)
        pooled[k] = top2({g: (votes[g], seen[g], sum(lls[g]) / len(lls[g]) if lls[g] else float("-inf")) for g in votes})
        oracle[k] = list(votes)
    s, full = score(pooled, solutions)
    so, fullo = score(oracle, solutions)
    report["pooled votes"] = {"top-2 %": round(100 * s / n, 2), "tasks fully solved": full}
    report["answer among the pooled candidates"] = {"%": round(100 * so / n, 2), "tasks": fullo}
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
