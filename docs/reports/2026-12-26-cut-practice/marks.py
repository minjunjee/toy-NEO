"""The rules of MARKS.md as a program. It only reads: the run's log and the results of exam_cut.py. Every number is the mean of the seven exams.
  marks.py look <50|100> <run> <result of the run at that epoch> <result of the finished run at that epoch>      every stop rule with "holds" or "STOP"; ends with 3 when one says STOP
  marks.py after <run> <result of the finished training>                                                       the marks 1 to 5 with "pass", "open" or "fail", and what has to be said beside mark 1
look.sh and after.sh start it. The lines are those of MARKS.md, part 1: the judge's of 26 December 2026, with the repairs made before the run (part 2 there). Do not change a number here after the start."""
import json, os, re, sys; sys.dont_write_bytecode = True
from pathlib import Path
from count import BUT, D, DATA, LISTS, OPERATIONS, OURS, PACK, counts, many, mean, of_kind, right
RUNS = Path(os.environ.get("MDL_RUNS", DATA / "runs_mdlarc")); LIKE = "neo_on_arc_rearc_bank_all6_s42"; PIECES, KINDS, BACK, LEFT = "practised piece", "our kind, practised", "kept-back piece", "our kind, never practised"
LOOK = {50: {"ordinary": 12.3, "codes": 300, "kinds": 25}, 100: {"ordinary": 21.6, "kinds": 45, "pieces": 10}}          # pieces: ten points above the finished run at the same epoch
HARD = {"1": 55, "2": 78}          # what the judge's 40 and 65 would be on this exam if it had to be as hard as the faulty first one (MARKS.md, part 2)
AFTER = {"1": (55, 38), "2": (78, 54), "3": (80, 65), "4a": (15, 8), "4b": (35, 28)}; ARC = (73.2, 65.2)
load = lambda f: json.loads(Path(f).read_text()); part = lambda r, p: mean(right(r, p, BUT.get(p, ())))  # noqa: E731


def log(run, epoch):
    """what the training's own log says of an epoch: (% of the ordinary answers wholly right, codes evenly used)"""
    t = (RUNS / f"{run}.log").read_text() if (RUNS / f"{run}.log").exists() else (DATA / f"runs_mdlarc/{run}.log").read_text()
    a, b = re.search(rf"^epoch={epoch} lr=.*exact_output_accuracy=([\d.]+)%", t, re.M), re.search(rf"^codebook epoch={epoch} .*? evenly=(\d+)", t, re.M)
    if not a or not b: raise SystemExit(f"{run}.log has no line of epoch {epoch} yet")
    return float(a[1]), int(b[1])


def look(epoch, run, new, old):
    epoch = int(epoch); new, old = load(new), load(old); here, there = log(run, epoch), log(LIKE, epoch); at = LOOK[epoch]; stop = 0; P = f"the {many(new, PIECES)} pieces, % right"
    rules = {"ordinary": ("ordinary answers wholly right, %", here[0], there[0]), "codes": ("codes evenly used", here[1], there[1]), "kinds": ("the 14 kinds, % right", part(new, KINDS), part(old, KINDS)), "pieces": (P, part(new, PIECES), part(old, PIECES))}
    print(f"look at epoch {epoch}: {run}; in brackets the finished run {LIKE} at the same epoch")
    for k, line in at.items(): name, v, before = rules[k]; line = round(before + line, 1) if k == "pieces" else line; bad = v < line; stop += bad; print(f"  {'STOP ' if bad else 'holds'}  {name}: {v} ({before}); stop under {line}")
    if epoch == 100: print("         (the 14 kinds: by an estimate a sound run stands at about 47 to 53 here, not at the finished run's value, since it has asked fewer questions about each of them by this epoch)")
    n, o = counts(new), counts(old); more = [rules[k] for k in rules if k not in at] + [(k, mean(n[k]), mean(o[k])) for k in ("SHARED", "written", "operations anywhere")]
    more += [(f"the {many(new, BACK, BUT[BACK])} kept-back pieces of mark 4a, % right", part(new, BACK), part(old, BACK)), (f"our {many(new, LEFT, BUT[LEFT])} kinds of mark 4b, % right", part(new, LEFT), part(old, LEFT))]
    for name, v, before in more: print(f"  only reported: {name}: {v} ({before})")
    if stop: print("STOP: one rule or more is broken.", "Only the ordinary share fails: the next try uses weight 0.25. Only the pieces fail: the next try uses only pieces of at most 10 lines. Each is a new run with new marks.")
    else: print("all rules hold: the run goes on")
    return 3 if stop else 0


def covered(p):
    """% of the questions of mark 4 that a practised operation answers in other colours or from another side: what a network reaches without any spread"""
    v = [k / n for (q, name), (k, _, n) in D["covered"].items() if q == p and (int(name) if p == BACK else of_kind(p, name)) not in BUT[p]]; return round(100 * sum(v) / len(v), 1)


def after(run, new):
    new = load(new); base = [load(PACK / f"results/cut-{n}.json") for n in ("finished_s42", "finished_s43", "no_practice_s42")]; c, B = counts(new), [counts(b) for b in base]; t = (RUNS / f"{run}.log").read_text() if (RUNS / f"{run}.log").exists() else ""
    arc = re.search(r"Official ARC style scoring: [\d.]+/400 \(([\d.]+)%\)", t); arc = float(arc[1]) if arc else None; m = lambda k: mean(c[k]); say = lambda v, up, low: "pass" if v >= up else "fail" if v < low else "open"  # noqa: E731
    rows = [("1", f"main: SHARED tasks, of {len(LISTS)}", m("SHARED"), [mean(b["SHARED"]) for b in B])] + [(k, name, part(new, p), [part(b, p) for b in base]) for k, name, p in (
        ("2", f"the {many(new, PIECES)} pieces, % right", PIECES), ("3", "the 14 kept kinds, % right", KINDS), ("4a", f"{many(new, BACK, BUT[BACK])} kept-back pieces, % right", BACK), ("4b", f"our {many(new, LEFT, BUT[LEFT])} other kinds, never practised, % right", LEFT))]
    print(f"marks of {run}, one seed, the mean of {len(new['exams'])} exams; in brackets the finished runs s42 / s43 | the run without practice"); how = {}
    for k, name, v, b in rows: how[k] = say(v, *AFTER[k]); print(f"  {how[k]:5} {k}: {name}: {v}   ({b[0]} / {b[1]} | {b[2]}; pass from {AFTER[k][0]}, fail under {AFTER[k][1]})")
    print("  mark 5, ARC: the score is not in the log yet" if arc is None else f"  {'up' if arc >= ARC[0] else 'down' if arc <= ARC[1] else 'kept'}   5: ARC, 400 evaluation tasks, two attempts, 80 views: {arc}   (finished: mean 69.2; no practice: mean 66.4; up from 73.2, down from 65.2, between them no claim)")
    print(f"  mark 1 in the seven exams: {c['SHARED']}; mark 2: {[round(x, 1) for x in right(new, PIECES)]}")
    print("to be said beside the marks (in brackets as above):"); show = lambda k, name=None: print(f"  {name or k}: {m(k)}   ({mean(B[0][k])} / {mean(B[1][k])} | {mean(B[2][k])})")  # noqa: E731
    for k in ("operations in two rules", "SHARED of two steps or more"): show(k)
    for k in ("operations anywhere", "without the file's twins", "SHARED with a task of another rule", "SHARED, operations of at most 10 lines only", "SHARED, an operation of three users or more", "SHARED with a piece", "written"): show(k, k + (f" of {len(OPERATIONS)}" if k == "operations anywhere" else ""))
    print(f"  mark 2 without the pieces {OURS}, which on most of their grids do what one of our practised kinds does: {mean(right(new, PIECES, OURS))}   ({mean(right(base[0], PIECES, OURS))} / {mean(right(base[1], PIECES, OURS))} | {mean(right(base[2], PIECES, OURS))})")
    print(f"  mark 4: a practised operation in other colours or from another side answers {covered(BACK)}% of 4a and {covered(LEFT)}% of 4b; only what lies clearly above that is spread")
    print("  The pieces come from hand-written solutions (Hodel's RE-ARC verifiers). Say so beside every number.")
    often = lambda k: sum(x > 0 for x in c[k]) > len(c[k]) / 2  # noqa: E731
    print("  ALLOWED: operations are shared between DIFFERENT rules." if often("operations in two rules") and often("SHARED of two steps or more") else f"  NOT ALLOWED to say that operations are shared between different rules. Only: {m('SHARED')} tasks are written with fixed programs that also write another task with the same rule.")
    if how["1"] == "pass" and (short := [w for k, w in (("SHARED with a task of another rule", "with tasks that have the same rule"), ("without the file's twins", "with twin tasks"), ("SHARED, operations of at most 10 lines only", "with pieces of more than 10 lines")) if m(k) < AFTER["1"][0]]): print("  SAY IN THE FIRST SENTENCE: mark 1 passes only", " and ".join(short))
    if below := [k for k, _, v, _ in rows if k in HARD and AFTER[k][0] <= v < HARD[k]]: print("  SAY ALSO: mark", " and mark ".join(below), "passes the line, but would not pass one as hard as the judge's number was on the faulty first exam:", " and ".join(f"{HARD[k]} in mark {k}" for k in below))
    if how["1"] == how["2"] == "pass": print("1 and 2 pass: a list chosen by a program can replace ours. Next is a second seed.")
    if how["2"] == "pass" and how["1"] == "fail":
        w, a = m("SHARED if every operation ran anywhere"), m("SHARED if every list were written"); print(f"2 passes, 1 fails. With the first condition alone (the lists are written on the tasks' own grids) {w} tasks would be SHARED, with the second alone (the operations run anywhere) {a}.")
        print("The operations exist, but they do not work on the tasks' own grids. Look at reading, not at practice." if w < a else "The lists are written, but too few operations are steady: they are not right on three quarters of the foreign grids. More practice, not reading.")
    if how["2"] == "fail" and how["3"] == "pass": print("2 fails, 3 passes: long rules do not become fixed programs with this practice. Go to smaller steps with a small context.")
    if how["3"] == "fail": print("3 fails: the list is too wide for the time.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("look", "after"): raise SystemExit(__doc__)
    raise SystemExit({"look": look, "after": after}[sys.argv[1]](*sys.argv[2:]))
