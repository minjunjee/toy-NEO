"""Does the fixed program of a practised operation do its operation on the grids of the 400 evaluation tasks?       run.sh <run> <GPU> operations_on_new_tasks.py [questions a kind] [earlier run] --out <folder>
measure_operations.py with one change: the questions are asked on grids of the evaluation tasks' DEMONSTRATIONS, the right answers are made by our own operations. No test of an evaluation task is opened, not its input either.
For a run that never met these tasks this is the question "does the meaning hold on tasks it has never seen" with some 800 answers instead of eleven tasks. A finished run that did learn the demonstrations is the
reference. With an earlier run: its fixed programs and codes are handed over, as in measure_operations.py. By size as well: practice shows no grid above 150 cells, and five of the eleven named tasks have larger ones. Writes operations_on_new_tasks-<run>.json"""
import json, sys
from pathlib import Path
src = Path(__file__).with_name("measure_operations.py").read_text(); T = "/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation"
def change(a, b):
    global src
    assert src.count(a) == 1, a; src = src.replace(a, b)
change('unseen = [(t, g) for t in sorted(e.unseen) for q in e.unseen[t][:6] for g in (q["input"], q["output"]) if 4 <= len(g) * len(g[0]) <= 200]',
       f'unseen = [(f.stem, g) for f in sorted(Path("{T}").glob("*.json")) for q in json.loads(f.read_text())["train"] for g in (q["input"], q["output"]) if 4 <= len(g) * len(g[0]) <= 900]')
change('if name == "practised kinds" and not BP.never(k, t): continue', "")
change('if name.startswith("turns") and members and b.ops[members[0]][1] not in e.rules.kept_back(t): continue', "")
change('if name == "exchange" and not e.spliced.without_exchanges(t): continue', "")
change('qs.append(e.question(None, g, y, give(op, s), key=(t, n, name, k, "its own fixed program")))', 'qs.append(e.question(None, g, y, give(op, s), key=(t, n, name, k, "its own fixed program"))); size[t, k, n] = max(len(g) * len(g[0]), len(y) * len(y[0]))')
change("qs, fresh = [], []", "qs, fresh, size = [], [], {}")
change('handed = a.out / f"fixed_programs-', 'handed = a.out / f"fixed_programs_on_new_tasks-')
change('(a.out / f"operations-{e.tag}{', 'mine = res["practised kinds", "its own fixed program"]; out["practised kinds by cells of the larger grid"] = {f"{lo + 1} to {hi}": share(w) for lo, hi in ((0, 50), (50, 150), (150, 250), (250, 400), (400, 900)) if (w := {q: ok for q, ok in mine.items() if lo < size[q] <= hi})}; print(json.dumps(out["practised kinds by cells of the larger grid"]))\n(a.out / f"operations_on_new_tasks-{e.tag}{')
exec(compile(src, "measure_operations.py, changed", "exec"))
