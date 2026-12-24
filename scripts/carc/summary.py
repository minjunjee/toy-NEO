#!/usr/bin/env python3
"""The Compositional-ARC results of the runs under runs/, gathered into one file for the report and the results page.

Reads runs/<run>/eval/*.json written by scripts/carc/eval_systematicity.py. The numbers of other models are the paper's
(Mondorf et al., ICLR 2026, arXiv 2504.01445v3: Table 1 for split 1860, Table 2 for the mean of four splits).

    python scripts/carc/summary.py --out docs/reports/2026-12-14-carc/summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PAPER = {"GPT-4o": 0.99, "Gemini 2.0 Flash": 2.66, "o3-mini (low)": 0.53, "Llama-3.2-3B-ReARC, test-time training": 73.70,
         "Mistral-NeMO-Minitron-8B, test-time training": 78.20, "MLC transformer, 5.7M": 78.26}
SPLITS = {1860: "carc10_neo_em_k16_s0", 1870: "carc10_x1870_neo_em_k16_s0", 1880: "carc10_x1880_neo_em_k16_s0", 1890: "carc10_x1890_neo_em_k16_s0"}


def read(run: str, name: str):
    path = REPO / "runs" / run / "eval" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def score(run: str, name: str = "test_merge_pool12"):
    d = read(run, name)
    return None if d is None else round(100 * d["queries right"], 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    splits = {str(s): {"whole theory": score(run), "prior": score(run, "test_prior"), "episodes": (read(run, "test_merge_pool12") or {}).get("episodes")} for s, run in SPLITS.items()}
    def mean(key):
        values = [v[key] for v in splits.values() if v[key] is not None]
        return {"mean": round(float(np.mean(values)), 2), "sd": round(float(np.std(values, ddof=1)), 2), "splits": len(values)} if len(values) > 1 else None
    seeds = lambda runs, name="test_merge_pool12": [score(r, name) for r in runs]  # noqa: E731
    left = {"prior": read("carc10_neo_em_k16_s0", "test_left_out_prior"), "whole theory": read("carc10_neo_em_k16_s0", "test_left_out_whole")}
    out = {"paper, split 1860": PAPER, "paper, mean of four splits, MLC transformer": 86.73, "splits, codebook 16": splits,
           "mean of four splits": {"whole theory": mean("whole theory"), "prior": mean("prior")},
           "split 1860": {"codebook 16, seeds 0 1 2": seeds(["carc10_neo_em_k16_s0", "carc10_neo_em_k16_s1", "carc10_neo_em_k16_s2"]),
                          "codebook 16, seeds 0 1, prior": seeds(["carc10_neo_em_k16_s0", "carc10_neo_em_k16_s1"], "test_prior"),
                          "codebook 32, seeds 0 1 2": seeds(["carc10_neo_em_s0", "carc10_neo_em_s1", "carc10_neo_em_s2"]),
                          "codebook 64": score("carc10_neo_em_k64_s0"), "3.45M model": score("carc10_neo_em_small_s0"), "3.45M model, prior": score("carc10_neo_em_small_s0", "test_prior"),
                          "one-transformation pairs only": score("carc10_neo_em_steps_s0"), "one-transformation pairs only, prior": score("carc10_neo_em_steps_s0", "test_prior"),
                          "whole grids, no attention": score("carc10_neo_em_k16_whole_s0"),
                          "no pair marked as one transformation, seeds 0 1 2": seeds(["carc10_neo_em_k16_mixed_s0", "carc10_neo_em_k16_mixed_s1", "carc10_neo_em_k16_mixed_s2"])},
           "study pairs left out, split 1860": {k: None if v is None else {"one transformation": round(100 * v["pairs that show one transformation, right"], 1), "codes run": round(v["codes run on them, mean"], 2),
                                                                           "two transformations": round(100 * v["pairs that show two transformations, right"], 1), "codes run on two": round(v["codes run on those, mean"], 2)}
                                                for k, v in left.items()}}
    # what came after: the second debt, the selector, the phases, COGITAO
    def scores(runs, name):
        return [score(r, name) for r in runs]
    out["no pair marked, codes chosen by the episode"] = {
        "6,000 steps, validation": scores([f"carc10_theory_k16_s{k}" for k in range(3)], "val_merge_pool12"), "6,000 steps, test": scores([f"carc10_theory_k16_s{k}" for k in range(3)], "test_merge_pool12"),
        "24,000 steps, validation": scores([f"carc10_theory24_k16_s{k}" for k in range(3)], "val_merge_pool12"), "24,000 steps, test": scores([f"carc10_theory24_k16_s{k}" for k in range(3)], "test_merge_pool12")}
    out["selector on whole grids"] = {"whole grids, no selector": {"validation": score("carc10_neo_em_k16_whole_s0", "val_merge_pool12"), "test": score("carc10_neo_em_k16_whole_s0", "test_merge_pool12")},
                                      **{label: {"validation": score(f"carc10_masked_{tag}_s0", "val_selector"), "test": score(f"carc10_masked_{tag}_s0", "test_selector")}
                                         for tag, label in (("a", "cost 0.02 on selected cells"), ("d", "cost 0.005"), ("g", "cost 0.02, undecided weights cost 0.2 from step 8,000"), ("h", "cost 0.01, the same"))}}
    phases = {}
    for branch in ("replay", "none"):
        rows = []
        for k in (1, 2, 3, 4):
            run = "cont1860_p1_s0" if k == 1 else f"cont1860_{branch}_p{k}_s0"
            r, t = read(run, "retention"), read(run, "test3000")
            rows.append(None if r is None or t is None else {"has a code for": {kind: round(100 * v) for kind, v in r["by kind"].items()}, "test": round(100 * t["queries right"], 1),
                                                           "by kinds": {kind: round(100 * v, 1) for kind, v in t["by the kinds of the three transformations"].items()}})
        phases[branch] = rows
    out["met in phases, split 1860, 3,000 test episodes"] = phases
    cog = {}
    for kind, label in (("cog_cur", "a step sees only its own grid, 8,000 steps"), ("cog_named", "the first input visible at every step, 24,000 steps")):
        for setting in (1, 2, 3):
            rows = {}
            for e in range(1, 6):
                d = read(f"{kind}_s{setting}e{e}_s0", "named")
                if d:
                    rows[str(e)] = {"in distribution": round(100 * d[f"s{setting}e{e}_test"]["exact"], 1), "unseen": round(100 * d[f"s{setting}e{e}_test_ood"]["exact"], 1), "unseen rows": d[f"s{setting}e{e}_test_ood"]["rows"]}
            if rows:
                cog[f"{label}, setting {setting}"] = {"experiments": rows, "mean in distribution": round(float(np.mean([r["in distribution"] for r in rows.values()])), 1),
                                                      "mean unseen": round(float(np.mean([r["unseen"] for r in rows.values()])), 1)}
    out["COGITAO"] = cog
    out["COGITAO, paper (arXiv 2509.05249 Table 1), unseen"] = {"setting 1": "0.0 to 0.1", "setting 2": "0.0 to 0.1", "setting 3": "4.0 to 8.3", "setting 1 in distribution": "16.5 to 81.0"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
