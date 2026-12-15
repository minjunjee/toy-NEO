#!/usr/bin/env python3
"""From the solution-program counts of scripts/arc/trace_memory.py (its --out JSON), how many of the 400 tasks could be put
together from what the other tasks teach, for a state with a fixed number of registers, a cap on program length, and frequent
neighbouring operations merged into one macro.

A task counts when its program fits the registers (values alive between steps, beside the task's input, at most `grids`, `selections`,
`small`), has at most `--max-steps` steps after merging, and every operation and macro in it also occurs in another task. Merging is
byte-pair encoding over the statement order of all programs: the neighbouring pair met in the most tasks (at least two) becomes one
operation, `merges` times. Merging cannot add live values, so the register counts of the unmerged program are kept: an upper bound
on what a merged program needs, so the counts here are lower bounds. Constants stay inside operations, as trace_memory without
--load-constants.

    python scripts/arc/register_count.py --counts runs/queue/trace_memory.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

FORMS = ["grid", "grid and selections", "grid, selections and small values", "grid, selections and small values, a map over objects run step by step"]
BUDGETS = [(1, 0, 0), (1, 1, 0), (2, 2, 0), (2, 2, 2), (2, 2, 4), (9, 9, 9)]


def merge(seqs: dict, times: int) -> dict:
    seqs = {k: list(v) for k, v in seqs.items()}
    for _ in range(times):
        pairs = Counter()
        for v in seqs.values():
            pairs.update(set(zip(v, v[1:])))
        if not pairs:
            break
        (a, b), tasks = pairs.most_common(1)[0]
        if tasks < 2:
            break
        joined = a + " ; " + b
        for k, v in seqs.items():
            out, i = [], 0
            while i < len(v):
                if i + 1 < len(v) and v[i] == a and v[i + 1] == b:
                    out.append(joined); i += 2
                else:
                    out.append(v[i]); i += 1
            seqs[k] = out
    return seqs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, nargs="+", default=[8, 12])
    parser.add_argument("--merges", type=int, nargs="+", default=[0, 100, 300])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.counts.read_text())
    n = len(rows)
    table = []
    for form in FORMS:
        base = {k: r[form]["operations"] for k, r in rows.items()}
        for times in args.merges:
            seqs = merge(base, times)
            tasks_with = Counter(op for v in seqs.values() for op in set(v))
            composable = {k: all(tasks_with[op] > 1 for op in v) for k, v in seqs.items()}
            for cap in args.max_steps:
                for g, s, m in BUDGETS:
                    fits = [k for k, r in rows.items() if r[form]["grids"] <= g and r[form]["selections"] <= s and r[form]["small"] <= m and len(seqs[k]) <= cap and composable[k]]
                    table.append({"form": form, "merges": times, "max steps": cap, "grids": g, "selections": s, "small": m, "tasks": len(fits), "share": round(100 * len(fits) / n, 1)})
        print(f"\n[{form}]")
        for times in args.merges:
            for cap in args.max_steps:
                cells = [t for t in table if t["form"] == form and t["merges"] == times and t["max steps"] == cap]
                print(f"  merges {times:>3}, steps <= {cap:>2}: " + "  ".join(f"G{t['grids']}M{t['selections']}V{t['small']} {t['share']:>4}%" for t in cells))
    if args.out:
        args.out.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
