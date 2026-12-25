"""The one table of RESULT.md: arms by question, mean and every seed. python code/result_table.py"""
from pathlib import Path

import numpy as np

from verdict import EXPECTED, load, seed_row

SHORT = {"A": "A, one whole code", "A_told": "A_told, one whole code, told", "B": "B, act + attribute", "C": "**C, act + attribute, told**", "C_plain": "C_plain, C without the colour wire", "C_valueonly": "C_valueonly, told the values only",
         "B_plain": "B_plain, B without the wire", "D": "D, searches its partners", "E": "**E, attributes shared with the selection, told**", "E0": "E0, E with separate keys", "E_alone": "E_alone, E, nothing told"}
runs = Path(__file__).resolve().parent.parent / "runs"


def cell(rows, get):
    v = [get(r) for r in rows]
    if all(x != x for x in v):
        return "-"
    return f"**{np.mean([x for x in v if x == x]):.0f}** ({', '.join('-' if x != x else f'{x:.0f}' for x in v)})"


print("| arm | known rules | directions: FIND | PUT TOGETHER | in views | colours: FIND | PUT TOGETHER | in views | swaps of known pairs, directions |\n|" + "---|" * 9)
for split, title in (("acts", "Claim 1: value known from another act (8 directions, 4 colours a seed)"), ("selections", "Claim 2: value known from a selection only (7 directions, 4 colours a seed)"), ("thin", "Thin table: left and down known from one act each (12 directions, 4 colours a seed; no mark)")):
    print(f"| *{title}* | | | | | | | | |")
    for name in EXPECTED[split]:
        arm, _, tail = name.partition("_")
        rows = [seed_row(*(lambda x: (x[0], s, x[1]))(load(f))) for s in range(3) if ((f := runs / f"{arm}_{split}_s{s}{'_' + tail if tail else ''}") / "probe.json").exists()]
        if rows:
            print(f"| {SHORT[name]} | {cell(rows, lambda r: r['known rules'])} | " + " | ".join(cell(rows, lambda r, k=k, q=q: r[k][q]) for k in ("directions", "colours") for q in ("find", "put", "views")) + f" | {cell(rows, lambda r: r['directions']['swap'])} |")
