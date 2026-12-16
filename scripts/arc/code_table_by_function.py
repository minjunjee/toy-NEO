#!/usr/bin/env python3
"""The one-step reproduction of code tables (scripts/arc/code_table.py --out) split by the function a step calls, side by side.

    python scripts/arc/code_table_by_function.py runs/a/eval/code_table_8000.json runs/b/eval/code_table_8000.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    tables = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    primitives = [str(p) for p in np.load(REPO / "data/arc/tsteps16.npz", allow_pickle=True)["primitives"]]
    heads = np.array(tables[0]["heads"])
    key = "executed_right" if "executed_right" in tables[0] and tables[0]["executed_right"] else "named_right"
    print("reproduced by", "the executed code" if key == "executed_right" else "the named code", "| columns:", " | ".join(f"{t['run']}@{t['step']}" for t in tables))
    rows = []
    for h in np.unique(heads):
        m = heads == h
        rows.append((int(m.sum()), primitives[h], [100 * np.array(t[key] if t.get(key) else t["named_right"])[m].mean() for t in tables]))
    rows.sort(reverse=True)
    for n, name, values in rows:
        if n >= 6:
            print(f"{name:12s} {n:3d}  " + "  ".join(f"{v:5.0f}" for v in values))
    print(f"{'all':12s} {len(heads):3d}  " + "  ".join(f"{100 * np.mean(t[key] if t.get(key) else t['named_right']):5.1f}" for t in tables))


if __name__ == "__main__":
    main()
