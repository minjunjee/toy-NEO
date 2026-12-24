#!/usr/bin/env python3
"""Combine the per-task lines of stage-3 searches split over shards and stopped runs (scripts/arc/typed_think.py search logs).

For each run: the tasks searched (one line per task, the last line kept when a task was searched twice), programs found, test right.
With several runs, the ensemble answer of a task is the shortest program any run found (ties: the run listed first), and the two
shortest programs give a two-attempt score as the ARC rules allow.

    python scripts/arc/typed_combine_eval.py --logs 'runs/think_ei_r1/eval210_w128_karg2_half_p*.log' 'runs/think_exh_round/eval210_w128_karg2_half_p*.log'
"""
from __future__ import annotations

import argparse
import glob
import json


def read(pattern: str) -> dict:
    rows = {}
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            if line.startswith('{"task"'):
                r = json.loads(line)
                rows[r["task"]] = r
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs", nargs="+", required=True, help="one glob per run")
    p.add_argument("--out")
    args = p.parse_args()
    runs = [read(g) for g in args.logs]
    out = {"runs": []}
    for g, rows in zip(args.logs, runs):
        out["runs"].append({"logs": g, "tasks": len(rows), "found": sum(r["found"] for r in rows.values()),
                            "test right": sum(bool(r["test right"]) for r in rows.values()),
                            "solved": sorted(t for t, r in rows.items() if r["test right"])})
    if len(runs) > 1:
        tasks = set().union(*runs)
        one = two = found = 0
        for t in tasks:
            c = [(r[t]["length"], i, bool(r[t]["test right"])) for i, r in enumerate(runs) if t in r and r[t]["found"]]
            c.sort()
            found += bool(c)
            one += bool(c) and c[0][2]
            two += any(x[2] for x in c[:2])
        out["ensemble"] = {"tasks": len(tasks), "every run searched": sum(all(t in r for r in runs) for t in tasks), "found": found,
                           "test right, shortest program": one, "test right, two shortest programs": two}
    print(json.dumps(out, indent=1))
    if args.out:
        open(args.out, "w").write(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
