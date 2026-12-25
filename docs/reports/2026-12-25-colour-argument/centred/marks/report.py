"""All marks of one run beside the same run without a colour beside its codes, with the limits.

    python3 report.py <run> [<epoch>] [with <other run> ...]        reads out/marks-*.json, look-*.json, parts-*.json, whole-*.json; the scores through scripts/arc/mdl_paired.py

 Without an epoch: the finished run beside its control (the same name without the colour part, the same seed) and the two other finished runs in the same setting. These limits count.
 With an epoch: the run beside its control at the same epoch, grid by grid. The limits of the finished run are shown, but no verdict: 230 epochs of learning are still to come.
 The limits of marks 1 to 9 are those of 25 December 2026, written before any run with a colour beside its codes. New are 3b and 10 and the comparison at the same epoch, written before the long run.
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
import mdl_paired
import numpy as np
HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; given, others = (sys.argv[1:sys.argv.index("with")], sys.argv[sys.argv.index("with") + 1:]) if "with" in sys.argv else (sys.argv[1:], [])
run, epoch = given[0], int(given[1]) if len(given) > 1 else None; seed = re.search(r"_s(\d+)$", run); control = re.sub(r"_colour.*(?=_s\d+$)", "", run) if "_colour" in run else "neo_on_arc_rearc_s42"
at = "" if epoch is None else f"-epoch{epoch:03d}"
runs = [run + at] + [r + at for r in dict.fromkeys([control] + others) if r != run] + ([r for r in ("neo_on_arc_rearc_all6_s42", "neo_once_rearc") if r != run] if epoch is None else [])
read = lambda kind, r: json.loads(p.read_text()) if (p := OUT / f"{kind}-{r}.json").exists() else {}  # noqa: E731
number = lambda v: v["%"] if isinstance(v, dict) and "%" in v else v if isinstance(v, (int, float)) else None  # noqa: E731
VALUES = [  # number, what, file, key, pass from, fail under
    ("1", "rules naming two or more colours, right", "marks", "right, names two or more", 47, 39),
    ("2", "rules naming none, right", "marks", "right, names none", 75, 75),
    ("3", "read in one colouring, asked in another, as % of one colouring; rules naming one", "marks", "the second as a share of the first, names one", 90, 70),
    ("3b", "the same, right: a share alone is also high in a run that has forgotten these rules", "marks", "read in one and asked in another, names one", 68, 50),
    ("4", "two painted colours exchanged by hand", "marks", "two painted colours exchanged by hand", 70, 40),
    ("5a", "rules naming none, every place set to none", "marks", "names none, every place set to none", 97, 90),
    ("5b", "rules naming none, another rule's colours", "marks", "names none, another rule's colours", 90, 70),
    ("6", "codes that stay when only the painted colour changes, copies as one", "marks", "the same, copies count as one", 92, 75),
    ("7", "tasks written in parts of two tasks with other rules, no new colour painted", "parts", "mark 7: the others", 20, 13),
    ("8", "A's program does A's rule on B's grids, pairs with the same first codes", "whole", "the same first codes: A's rule, pairs with half or more", 30, 10),
    ("10", "names the colour that is new in the answer; rules naming one", "look", "named, unseen", 95, 90)]
REST = [("", "rules naming one colour, right", "marks", "right, names one"), ("", "all rules, right", "marks", "right, all"), ("", "one colouring; rules naming one", "marks", "one recolouring, names one"), ("", "names the colour where the pair's input shows it", "look", "named, seen"),
        ("", "two new colours: names both", "look", "both"), ("", "rules naming none: names a colour all the same", "look", "noise"), ("", "codes that stay between two different tasks", "marks", "the same between two different tasks")]
said = lambda v: "not measured" if number(v) is None else f"{number(v)}" + (f" {v['95%']}" if isinstance(v, dict) and "95%" in v else "")  # noqa: E731
print("| mark | " + " | ".join(runs) + " | pass from | fail under |" + (" verdict |" if epoch is None else "") + "\n|" + "---|" * (len(runs) + 3 + (epoch is None)))
for n, what, kind, key, *limits in VALUES + REST:
    values = [read(kind, r).get(key) for r in runs]; a, (enough, under) = number(values[0]), limits or ("", "")
    print(f"| {n + '. ' if n else ''}{what} | " + " | ".join(map(said, values)) + f" | {enough} | {under} |" + ((" " + ("" if not limits else "-" if a is None else "pass" if a >= enough else "FAIL" if a < under else "between") + " |") if epoch is None else ""))
print("codes in use:", {r: read("marks", r).get("codes in use") for r in runs}); print("codes that stay, by place:", {r: read("marks", r).get("by place") for r in runs}); print("names none, by place:", read("marks", runs[0]).get("places that name none, by place"), "\n")

NAMED = json.loads((HERE / "named.json").read_text())
for r in runs[1:]:                                          # the same 6,400 grids, task by task
    a, b = (read("marks", x).get("answers", {}) for x in (runs[0], r)); parts = []
    for what, group in (("no colour", lambda n: n == 0), ("one", lambda n: n == 1), ("two or more", lambda n: n > 1), ("all", lambda n: True)):
        ts = [t for t in a if t in b and group(len(NAMED[t]))]
        if ts: d = mdl_paired.difference(*(np.array([np.mean([int(v) for v in x[t]]) for t in ts]) for x in (a, b))); parts.append(f"{what} {d}")
    print(f"right on the same grids, {runs[0]} less {r}, points and 95% over tasks: " + ("; ".join(parts) if parts else "not measured, run marks.py on both"))
if epoch is None:
    def score(r):
        try: path = mdl_paired.submission_of(r)
        except SystemExit: return None
        return mdl_paired.by_task(json.loads(path.read_text()), json.loads(mdl_paired.SOLUTIONS.read_text()))
    scores = {r: s for r in runs if (s := score(r)) is not None}
    print("\n9. score, 400 evaluation tasks:", {r: round(100 * float(s.mean()), 2) for r, s in scores.items()}, "| under 64 is harm; a gain needs two seeds of each, 3 points and an interval above 0")
    solutions = json.loads(mdl_paired.SOLUTIONS.read_text()); of = lambda g: {c for row in g for c in row}  # noqa: E731
    pairs = [json.loads(Path(f"/data/minjun_dev/toy-NEO/data/external/ARC-AGI/data/evaluation/{t}.json").read_text())["train"] for t in sorted(solutions)]          # the demonstrations only, not the answers
    new = np.array([bool(set.intersection(*(of(p["output"]) for p in ps)) - set().union(*(of(p["input"]) for p in ps))) for ps in pairs])
    print(f"   of these the {new.sum()} tasks whose demonstrations all show an output colour that no input shows, where this place can help:", {r: round(100 * float(s[new].mean()), 1) for r, s in scores.items()})
    for r in list(scores)[1:]:
        if runs[0] in scores: print(f"   {runs[0]} less {r}, 95% over tasks: all", mdl_paired.difference(scores[runs[0]], scores[r]), "of which those tasks hold", mdl_paired.difference(scores[runs[0]] * new, scores[r] * new))
