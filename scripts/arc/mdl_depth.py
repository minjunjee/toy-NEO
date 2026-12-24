#!/usr/bin/env python3
"""Is it with deep tasks that a model has the right answer among its candidates and does not choose it?

The evaluation tasks have no published programs, the 400 ARC-AGI-1 training tasks do (RE-ARC's verifiers.py, read and never run, as in
scripts/arc/program_growth.py). A Looped mdlARC of scripts/arc/mdl_scale.py that knows 454 of the 907 tasks has not seen about half of those
400. It reads their demonstrations with frozen weights and answers their tests, --views views, plain votes. The depth of a task is the
number of calls in its program. The tasks are cut into thirds by depth, and each third says how often the answer is among the candidates
and how often it is one of the two most voted when it is.

    python scripts/arc/mdl_depth.py --gpu 3 --seeds 0 1 2 --out docs/reports/2026-12-23-choice-by-depth.json
"""
from __future__ import annotations

import argparse
import ast
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import program_growth  # noqa: E402
from mdl_combine import votes  # noqa: E402
from mdl_mask import ASSETS  # noqa: E402
from mdl_stack import EXT, REPO, RUNS, launch, slim_copy  # noqa: E402

ARC = Path("/data/minjun_dev/toy-NEO/arc")


def depths() -> dict:
    """task -> calls in its published program."""
    functions = [f for f in ast.parse((ARC / "re-arc/verifiers.py").read_text()).body if isinstance(f, ast.FunctionDef) and f.name.startswith("verify_")]
    return {f.name[7:]: len(program_growth.nodes_of(program_growth.tree_of(f))) for f in functions}


def answered(folder: Path, solutions: dict) -> dict:
    """task -> (every test output among the candidates, every one among the two most voted, most candidates of a test)."""
    got, said = {}, votes(folder)
    for t, outputs in solutions.items():
        rows = []
        for i, y in enumerate(outputs):
            ranked = [g.tolist() for g, _ in said.get((t, i), [])]
            rows.append((y in ranked, y in ranked[:2], len(ranked)))
        got[t] = (all(r[0] for r in rows), all(r[1] for r in rows), max(r[2] for r in rows))
    return got


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--known", type=int, default=454)
    parser.add_argument("--views", type=int, default=80)
    parser.add_argument("--eval-batch", type=int, default=96)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.gpu <= 3:
        raise SystemExit("GPUs 0 to 3 only")
    names, depth = sorted(json.loads((ASSETS / "challenges.json").read_text())), depths()
    base = json.loads((REPO / "specs/data_squeeze/arc1_d384x6.json").read_text())
    work, rows = EXT / "mdl_work/depth", []
    work.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        order = np.random.default_rng(seed).permutation(len(names))
        seen = {names[i] for i in order[: args.known]}
        new = [t for t in depth if t not in seen and t in names]
        raw = {t: json.loads((ARC / f"ARC-AGI/data/training/{t}.json").read_text()) for t in new}
        solutions = {t: [p["output"] for p in d["test"]] for t, d in raw.items()}
        label, keep = f"depth-n{args.known}-s{seed}", work / f"depth-n{args.known}-s{seed}_eval"
        if not (keep / "candidates.json.gz").exists():
            copy = work / label
            slim_copy(copy)
            (copy / "assets/priv_challenges.json").write_text(json.dumps({t: {"train": d["train"], "test": [{"input": p["input"]} for p in d["test"]]} for t, d in raw.items()}))
            (copy / "assets/solutions.json").write_text(json.dumps(solutions))
            spec = {"run_name": label, "eval_only": True, "checkpoint": str(RUNS / f"scale-n{args.known}-s{seed}" / "pretrain" / "tiny.pt"), "skip_data_build": True, "validate_cuda": False, "score_results": True,
                    "visualize": False, "dataset": dict(base["dataset"], style="finetune"), "enable_finetune": False, "defaults": dict(base["defaults"], kept_checkpoint_every=0, rolling_checkpoint_every=0),
                    "eval_defaults": dict(base["eval_defaults"], max_augments=args.views, inference_rescore=False, batch_size=args.eval_batch), "evals": {"all": {"checkpoint": "checkpoint", "mode": "full-decode"}}}
            launch(copy, spec, args.gpu, work / f"{label}.log")
            shutil.copytree(copy / "runs" / label / "evals" / "all", keep)
            shutil.rmtree(copy)
        got = answered(keep, solutions)
        rows += [{"task": t, "seed": seed, "depth": depth[t], "among": got[t][0], "chosen": got[t][1], "candidates": got[t][2]} for t in new]
        print(json.dumps({"seed": seed, "new tasks": len(new), "among the candidates %": round(100 * float(np.mean([got[t][0] for t in new])), 1), "chosen %": round(100 * float(np.mean([got[t][1] for t in new])), 1)}), flush=True)
    d, among, chosen, many = (np.array([r[k] for r in rows], float) for k in ("depth", "among", "chosen", "candidates"))
    table = []
    for lo, hi in zip((0, *np.percentile(d, [100 / 3, 200 / 3])), (*np.percentile(d, [100 / 3, 200 / 3]), np.inf)):
        i = (d > lo) & (d <= hi)
        table.append({"calls in the program": [int(d[i].min()), int(d[i].max())], "tasks": int(i.sum()), "answer among the candidates %": round(100 * among[i].mean(), 1), "given in two %": round(100 * chosen[i].mean(), 1),
                      "chosen when it is there %": round(100 * chosen[i].sum() / among[i].sum(), 1), "candidates, median": float(np.median(many[i]))})
        print(json.dumps(table[-1]), flush=True)
    args.out.write_text(json.dumps({"known tasks": args.known, "views": args.views, "seeds": args.seeds, "thirds": table, "rows": rows}))


if __name__ == "__main__":
    main()
