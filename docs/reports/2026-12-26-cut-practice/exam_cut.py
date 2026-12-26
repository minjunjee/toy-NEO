"""exam_cut.py <run>      with [CKPT=tiny.epoch100.pt] NOTE=<name> scripts/arc/lists/run.sh <run> <GPU> <this file>      -> results/cut-<name>.json, which judge_run.py, shared_by_kind.py and marks.py read. About one and a half minutes, 2 GiB.
Seven exams (exam_cut.pkl.xz, made by making/prep_exam.py). In each: the practised operations, the kept-back pieces and our other kinds, 16 questions an operation on RE-ARC grids that no run was trained on, of tasks that never meet the
operation, with one fixed program an operation, read on foreign grids; and the tasks of the list, step by step, with programs read on other tasks' grids. A step that rightly changes nothing is asked like every other one: the network has to
write the grid again. EXAMS=1: only the first. In the first exam also with the program of another operation, and with three pairs in the place of a program. MDL_WORK, MDL_RUNS: other folders (tests/elsewhere.sh). OUT: another folder for the result."""
import collections, json, lzma, os, pickle, sys, time
from pathlib import Path
import numpy as np
from trained import *
PACK = Path(__file__).resolve().parent; OUT = Path(os.environ.get("OUT", PACK / "results")); NOTE = os.environ.get("NOTE", sys.argv[1]); t0 = time.time(); said = lambda *a: print(*a, round(time.time() - t0), "s", flush=True)  # noqa: E731
D = pickle.load(lzma.open(PACK / "exam_cut.pkl.xz")); X = D["exams"][: int(os.environ.get("EXAMS", 7))]; F = {t: f for t, f, _ in D["T"]}; g_ = lambda g: [list(r) for r in g]; e = Run(sys.argv[1], 40000); said("loaded")  # noqa: E731
prog, right = collections.defaultdict(list), collections.Counter(); reads = [((v, i), p) for v, x in enumerate(X) for i, q in enumerate(x["Q"]) for p in q[3]]
for (k, _), c in zip(reads, e.programs_of([{"input": g_(p[1]), "output": g_(p[2])} for _, p in reads])): prog[k].append(tuple(map(int, c)))
said("read", len(reads)); tried = [(k, c, p) for k, v in prog.items() for c in sorted(set(v)) for p in X[k[0]]["Q"][k[1]][3]]
for (k, c, _), ok in zip(tried, e.check([(g_(p[1]), g_(p[2]), c) for _, c, p in tried])[0]): right[k, c] += bool(ok)
best = {k: max(sorted(set(v)), key=lambda c: (right[k, c], v.count(c))) for k, v in prog.items()}; said("one fixed program each", len(tried))          # noqa: B023
ask, r = [], random.Random(0)
for v, x in enumerate(X):
    Q = x["Q"]; at = {q[1]: i for i, q in enumerate(Q) if q[0] == "task"}
    for i, q in enumerate(Q):
        if q[0] == "task" or (v, i) not in best: continue
        other = r.choice([j for j in range(len(Q)) if Q[j][0] == q[0] and j != i and (v, j) in best])
        for p in q[4]: ask += [(("fixed", v, i), g_(p[1]), g_(p[2]), best[v, i])] + ([(("other", v, i), g_(p[1]), g_(p[2]), best[v, other])] if v == 0 else [])
    for t, rows in x["chain"].items():
        for n, (gs, y) in enumerate(rows):
            gs = [*gs[:-1], y]
            for s in range(len(F[t])):
                if gs[s] is not None and gs[s + 1] is not None and (v, at[t, s]) in best: ask.append((("step", v, t, n, s), g_(gs[s]), g_(gs[s + 1]), best[v, at[t, s]]))
got = collections.defaultdict(list)
for (k, *_), ok in zip(ask, e.check([a[1:] for a in ask])[0]): got[k].append(bool(ok))
three = [((0, i), p) for i, q in enumerate(X[0]["Q"]) if q[0] != "task" for p in q[4]]
for q, ok, _ in e.answers([e.question([{"input": g_(z[1]), "output": g_(z[2])} for z in X[0]["Q"][k[1]][3][:3]], g_(p[1]), g_(p[2]), key=k) for k, p in three]): got["three pairs", *q["key"]].append(bool(ok))
said("asked", len(ask) + len(three)); out = {"run": sys.argv[1], "steps": {t: len(f) for t, f in F.items()}, "exams": []}
for v, x in enumerate(X):
    classes = [(q[0], str(q[1]), {h: (sum(got[h, v, i]), len(got[h, v, i])) for h in ("fixed", "other", "three pairs") if got.get((h, v, i))} or {"fixed": (0, len(q[4]))}) for i, q in enumerate(x["Q"]) if q[0] != "task"]
    out["exams"].append({"classes": classes, "tasks": {t: sum(all(got.get(("step", v, t, n, s)) == [True] for s in range(len(F[t]))) for n in range(len(rows))) for t, rows in x["chain"].items()}})
for k in dict.fromkeys(c[0] for c in out["exams"][0]["classes"]):
    m = {h: [round(100 * float(np.mean([c[2][h][0] / c[2][h][1] for c in x["classes"] if c[0] == k and h in c[2]])), 1) for x in out["exams"] if any(h in c[2] for c in x["classes"])] for h in ("fixed", "other", "three pairs")}; print(k, m)
(OUT / f"cut-{NOTE}.json").write_text(json.dumps(out)); print("GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1)); said("done")
