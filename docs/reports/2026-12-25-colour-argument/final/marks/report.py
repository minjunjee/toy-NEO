"""All marks of one run beside those of its control and of today's runs, with the limits written on 25 December 2026 before any run with a colour beside its codes.

    python3 report.py <run A, carried> [<run B, whole sequences recoloured>]          reads out/marks-*.json, parts-*.json, whole-*.json; the scores through scripts/arc/mdl_paired.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
import mdl_paired
import numpy as np
OUT, TODAY = Path(__file__).resolve().parent / "out", ["neo_on_arc_rearc_s42", "neo_on_arc_rearc_all6_s42", "neo_once_rearc"]
read = lambda kind, run: json.loads(p.read_text()) if (p := OUT / f"{kind}-{run}.json").exists() else {}  # noqa: E731
VALUES = [  # number, what, file, key, pass from, fail under
    ("1", "rules naming two or more colours, right", "marks", "right, names two or more", 47, 39),
    ("2", "rules naming none, right", "marks", "right, names none", 75, 75),
    ("3", "read in one colouring, asked in another, as % of one colouring; rules naming one", "marks", "the second as a share of the first, names one", 90, 70),
    ("4", "two painted colours exchanged by hand", "marks", "two painted colours exchanged by hand", 70, 40),
    ("5a", "rules naming none, every place set to none", "marks", "names none, every place set to none", 97, 90),
    ("5b", "rules naming none, another rule's colours", "marks", "names none, another rule's colours", 90, 70),
    ("6", "codes that stay when only the painted colour changes, copies as one", "marks", "the same, copies count as one", 92, 75),
    ("7", "tasks written in parts of two tasks with other rules, no new colour painted", "parts", "mark 7: the others", 20, 13),
    ("8", "A's program does A's rule on B's grids, pairs with the same first codes", "whole", "the same first codes: A's rule, pairs with half or more", 30, 10)]


def score(run):
    try: path = mdl_paired.submission_of(run)
    except SystemExit: return None
    return mdl_paired.by_task(json.loads(path.read_text()), json.loads(mdl_paired.SOLUTIONS.read_text()))


runs = sys.argv[1:3] + [r for r in TODAY if r not in sys.argv[1:3]]
number = lambda v: v["%"] if isinstance(v, dict) and "%" in v else v if isinstance(v, (int, float)) else None  # noqa: E731
print("| mark | " + " | ".join(runs) + " | pass | fail | verdict on the first |\n|" + "---|" * (len(runs) + 4))
got = {}
for n, what, kind, key, enough, under in VALUES:
    cells = []
    for r in runs:
        v = read(kind, r).get(key); got[n, r] = number(v); cells.append("not measured" if number(v) is None else f"{number(v)}" + (f" {v['95%']} ({v['n']} on {v['tasks']} tasks)" if isinstance(v, dict) and "95%" in v else ""))
    a = got[n, runs[0]]; print(f"| {n}. {what} | " + " | ".join(cells) + f" | {enough} | under {under} | " + ("-" if a is None else "pass" if a >= enough else "fail" if a < under else "between") + " |")
NAMED = json.loads((OUT.parent / "named.json").read_text())
for r in runs[1:]:                                          # the same grids, task by task
    a, b = (read("marks", x).get("answers", {}) for x in (runs[0], r))
    for what, group in (("two or more colours", lambda n: n > 1), ("one colour", lambda n: n == 1), ("no colour", lambda n: n == 0)):
        ts = [t for t in a if t in b and group(len(NAMED[t]))]
        if ts: print(f"right, {what}: {runs[0]} less {r}, 95% over {len(ts)} tasks:", mdl_paired.difference(*(np.array([np.mean([int(v) for v in x[t]]) for t in ts]) for x in (a, b))))
if len(sys.argv) > 2 and None not in (gap := [got[n, r] for n in "36" for r in runs[:2]]):
    print(f"first less control: mark 3 {gap[0] - gap[1]:.1f}, mark 6 {gap[2] - gap[3]:.1f}; carrying is dropped only if both are under 20")
scores = {r: s for r in runs if (s := score(r)) is not None}
print("9. score, 400 evaluation tasks:", {r: round(100 * float(s.mean()), 2) for r, s in scores.items()}, "| under 64 is harm; a gain needs two seeds of each, 3 points and an interval above 0")
for r in list(scores)[1:]:
    if runs[0] in scores: print(f"   {runs[0]} less {r}, 95% over tasks:", mdl_paired.difference(scores[runs[0]], scores[r]))
