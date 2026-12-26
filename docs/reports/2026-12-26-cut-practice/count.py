"""What is counted from a result of exam_cut.py, for marks.py, judge_run.py and shared_by_kind.py. Every number is the mean over the seven exams.
A task counts as SHARED only when its list is right on 8 of its 16 unseen grids with programs read on grids of other tasks; when every operation of the list also runs ANYWHERE: its one fixed program is right on three quarters of the new
grids of tasks that never meet it (without this a rough program passes, because the task's own grid says which task it is); and when one of its operations is used by another such task."""
import ast, collections, json, lzma, pickle, sys; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
PACK = Path(__file__).resolve().parent; DATA = Path("/data/minjun_dev/toy-NEO"); SRC = DATA / "arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42/src"; sys.path[:0] = [str(PACK / "src"), str(SRC)]
import kinds  # noqa: E402
D = pickle.load(lzma.open(PACK / "exam_cut.pkl.xz")); LISTS, NEW = D["ch"], D["new"]; OPERATIONS = {g for l in LISTS.values() for g in l}
with np.load(PACK / "src/pieces.npz") as f: SOURCE = [str(s) for s in f["source"]]
JOINS = {("join", "flip along"): 0, ("join four", "mirrors"): 1}          # two kinds that the cut finds and that are practised as pieces 0 and 1
TWINS = json.loads((PACK.parent / "neo-on-arc/shared-pieces-list.json").read_text())["twins"]; TWIN = {t: i for i, g in enumerate(TWINS) for t in g}
LINES = lambda g: 0 if isinstance(g, tuple) else g.count("\n") + 1  # noqa: E731
OUT4 = {tuple(k) for k in D["not in mark 4"]}          # operations that are not practised but answered by a practised one in other colours or from another side: not asked in mark 4
OURS = (8, 10, 39)                                     # practised pieces that on most of their grids do what one of our practised kinds does


def of_kind(part, name): return int(name) if "piece" in part else kinds.general(ast.literal_eval(name))


def right(result, part, but=()):
    """[% right with one fixed program an operation, the mean over the operations, of every exam]; without the operations of `but`"""
    return [100 * float(np.mean([v["fixed"][0] / v["fixed"][1] for p, n, v in x["classes"] if p == part and of_kind(p, n) not in but])) for x in result["exams"]]


def many(result, part, but=()): return len({of_kind(p, n) for p, n, _ in result["exams"][0]["classes"] if p == part} - set(but))


BUT = {"kept-back piece": {int(n) for p, n in OUT4 if p == "kept-back piece"}, "our kind, never practised": {ast.literal_eval(n) for p, n in OUT4 if p != "kept-back piece"}}


def shared(exam):
    """the counts of one exam"""
    r = collections.defaultdict(lambda: [0, 0])
    for part, name, v in exam["classes"]:
        k = SOURCE[int(name)] if "piece" in part else ("hand", of_kind(part, name)); r[k][0] += v["fixed"][0]; r[k][1] += v["fixed"][1]
    for k, n in JOINS.items(): r["hand", k] = r[SOURCE[n]]
    anywhere = {g for g in OPERATIONS if r[g][1] and r[g][0] >= .75 * r[g][1]}; T = exam["tasks"]; ch = LISTS

    def count(tasks):
        use = collections.defaultdict(set)
        for t in tasks:
            for g in ch[t]: use[g].add(t)
        return use, {t for t in tasks if any(len(use[g]) > 1 for g in ch[t])}
    written, runs = {t for t in T if T[t] >= 8}, {t for t in T if all(g in anywhere for g in ch[t])}; a = written & runs; use, s = count(a); rules = {g: {frozenset(ch[t]) for t in ts} for g, ts in use.items()}; two = {g for g, v in rules.items() if len(v) > 1}
    return {"SHARED": len(s), "written": len(written), "written, every operation anywhere": len(a), "without the file's twins": sum(any(len({TWIN.get(x, x) for x in use[g]}) > 1 for g in ch[t]) for t in a),
            "SHARED with a task of another rule": sum(any(g in two for g in ch[t]) for t in a), "operations in two rules": len(two), "SHARED of two steps or more": sum(len(ch[t]) > 1 for t in s),
            "operations anywhere": len(anywhere), "SHARED if every list were written": len(count(runs)[1]), "SHARED if every operation ran anywhere": len(count(written)[1]),
            "SHARED, operations of at most 10 lines only": sum(all(LINES(g) <= 10 for g in ch[t]) for t in s), "SHARED, an operation of three users or more": sum(any(len(use[g]) > 2 for g in ch[t]) for t in s), "SHARED with a piece": sum(bool(NEW[t]) for t in s)}


def counts(result):
    """{name: [the count of every exam]}"""
    v = [shared(x) for x in result["exams"]]; return {k: [x[k] for x in v] for k in v[0]}


def mean(v): return round(float(np.mean(v)), 1)
