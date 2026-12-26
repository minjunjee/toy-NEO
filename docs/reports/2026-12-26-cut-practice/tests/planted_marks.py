"""planted_marks.py [scratch folder]: made-up networks through count.py and marks.py, on the processor. Does a perfect one reach the ceiling, and do the marks refuse what must not pass?
perfect: every operation and every list is right.  one step: never writes a list of two steps.  own grids only: right on the tasks' own grids, no operation runs anywhere.  67%: operations right on two thirds of foreign grids, all lists written."""
import io, json, os, subprocess, sys, contextlib; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
P = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(P)); from count import D, LISTS, OPERATIONS, counts, mean  # noqa: E402
O = Path(sys.argv[1] if len(sys.argv) > 1 else "."); O.mkdir(parents=True, exist_ok=True); none = json.loads((P / "results/cut-no_practice_s42.json").read_text()) if (P / "results/cut-no_practice_s42.json").exists() else None
practised = lambda p: p in ("practised piece", "our kind, practised")  # noqa: E731
def made(name, operation, tasks):
    """operation(part, questions) -> right, None: as the run without practice; tasks(task, the most a perfect one gets) -> right of 16"""
    out = {"run": name, "steps": {}, "exams": []}
    for v, x in enumerate(D["exams"]):
        cl = []
        for i, q in enumerate([q for q in x["Q"] if q[0] != "task"]):
            k = operation(q[0], len(q[4])); k = (none["exams"][v]["classes"][i][2]["fixed"][0] if none else 0) if k is None else k; cl.append((q[0], str(q[1]), {"fixed": (k, len(q[4]))}))
        out["exams"].append({"classes": cl, "tasks": {t: tasks(t, sum(None not in gs and gs[-1] == y for gs, y in rows)) for t, rows in x["chain"].items()}})
    f = O / f"cut-planted_{name.replace(' ', '_')}.json"; f.write_text(json.dumps(out)); c = counts(out); print(f"{name}:", {k: mean(v) for k, v in c.items()}); return f
r = np.random.default_rng(4); all_ = lambda p, n: n if practised(p) else None  # noqa: E731
F = [made("perfect", all_, lambda t, n: n), made("one step", all_, lambda t, n: n if len(LISTS[t]) == 1 else 0), made("own grids only", lambda p, n: 0, lambda t, n: n), made("67%", lambda p, n: int(r.binomial(n, .67)) if practised(p) else None, lambda t, n: n)]
if none:
    (O / "planted.log").write_text("Official ARC style scoring: 277.0/400 (69.25%)\n")
    for f in F: print("=====", f.stem, flush=True); print(subprocess.run([sys.executable, "-B", str(P / "marks.py"), "after", "planted", str(f)], capture_output=True, text=True, env={**os.environ, "MDL_RUNS": str(O)}).stdout)
