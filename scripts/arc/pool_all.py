#!/usr/bin/env python3
"""One vote over results of both evaluation tools on the 400 ARC evaluation tasks: 30-cell per-task-training results
(scripts/arc/sleep_per_task.py; a member may be several files joined by +) and 16-cell results (scripts/arc/task_adapt.py, given
after --small; they cover the tasks that fit 16 cells and vote only there). Every member's ballots of a test are scaled to sum to 1,
then added. Tasks are matched by name.

    python scripts/arc/pool_all.py $(cat runs/queue/pool13.txt) more.json --small runs/x/eval/member_s100.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def main() -> None:
    args = sys.argv[1:]
    cut = args.index("--small") if "--small" in args else len(args)
    big = [{t["name"]: t["ballots"] for part in item.split("+") for t in json.loads(Path(part).read_text())["per_task"]} for item in args[:cut]]
    small = []
    for item in args[cut + 1:]:
        small.append({t["name"]: [[[b[3], b[1], b[2]] for b in test] for test in t["ballots"]] for t in json.loads(Path(item).read_text())["per_task"]})
    names = sorted(set.intersection(*(set(m) for m in big)))
    one, two, where = [], [], []
    for name in names:
        r1, r2 = [], []
        tests = len(big[0][name])
        for test in range(tests):
            box, right = Counter(), set()
            for m in big + [s for s in small if name in s and len(s[name]) == tests]:
                rows = m[name][test]
                total = sum(r[1] for r in rows) or 1.0
                for digest, count, is_answer in rows:
                    box[digest] += count / total
                    if is_answer:
                        right.add(digest)
            top = [d for d, _ in box.most_common(2)]
            r1.append(bool(top[:1]) and top[0] in right); r2.append(any(d in right for d in top)); where.append(bool(right))
        one.append(np.mean(r1)); two.append(np.mean(r2))
    print(f"{len(big)} 30-cell members, {len(small)} 16-cell members, {len(names)} tasks: vote1 {100 * np.mean(one):.1f}  vote2 {100 * np.mean(two):.1f}  "
          f"(the answer is among some member's five best guesses for {100 * np.mean(where):.1f}% of tests)")


if __name__ == "__main__":
    main()
