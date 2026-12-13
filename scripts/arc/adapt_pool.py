#!/usr/bin/env python3
"""Vote several benchmark-protocol results (scripts/arc/task_adapt.py) together: the ballots of all members are added per test.
A member may be given as several files joined by + (parts of the tasks). Only tasks every member has are used.

    python scripts/arc/adapt_pool.py runs/a/eval/x_eval0.json+runs/a/eval/x_eval1.json runs/b/eval/x_evalall.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def main() -> None:
    members = [{t["task"]: t for part in item.split("+") for t in json.loads(Path(part).read_text())["per_task"]} for item in sys.argv[1:]]
    shared = sorted(set.intersection(*(set(m) for m in members)))
    for item, m in zip(sys.argv[1:], members):
        print(f"{Path(item.split('+')[0]).parts[1]:32s} vote1 {100 * np.mean([m[k]['vote1'] for k in shared]):5.1f}  vote2 {100 * np.mean([m[k]['vote2'] for k in shared]):5.1f}")
    one, two = [], []
    for k in shared:
        r1, r2 = [], []
        for test in range(len(members[0][k]["ballots"])):
            box, right = Counter(), set()
            for m in members:
                total = sum(b[1] for b in m[k]["ballots"][test]) or 1.0
                for digest, count, is_answer in (b[:3] for b in m[k]["ballots"][test]):
                    box[digest] += count / total
                    if is_answer:
                        right.add(digest)
            top = [d for d, _ in box.most_common(2)]
            r1.append(bool(top[:1]) and top[0] in right); r2.append(any(d in right for d in top))
        one.append(np.mean(r1)); two.append(np.mean(r2))
    print(f"together, {len(members)} members on {len(shared)} tasks: vote1 {100 * np.mean(one):.1f}  vote2 {100 * np.mean(two):.1f}")


if __name__ == "__main__":
    main()
