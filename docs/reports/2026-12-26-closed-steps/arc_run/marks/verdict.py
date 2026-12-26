"""verdict.py <run> [--control <MANY's run>]      processor, seconds. Every limit of DESIGN.md, section 5, for the run with two closed steps, from out/look-<run>-epoch<NNN>.json (look.sh), the two logs and the submissions.
The limits stand here and nowhere else in this folder. They were fixed on 26 December 2026, 11:30 KST, before the gate and the run were started; the one for epochs 202 to 205 was added on 26 December, 18:00 KST, before the run,
after a check had shown that a too strong gradient of the two steps spoils the ordinary training within one epoch. Compared are the exact shares (out/look-*.answers.json), printed are rounded ones.

  epochs 202 to 205   stop: today's loss more than 5% above MANY's, mean of these epochs
  epoch 220   go on: with nothing marked at most a third of the answers right that are right over the rule's marks, AND the unmarked twin left alone in 80% or more.   stop: either missed, or today's loss more than 5% above MANY's
  epoch 250   go on: marks right 40% or more AND at least 2 times those with the first code of another task.                                                         stop: under 31%, or under 1.5 times
  end         shared: one moved code gives the wanted answer in 10% or more of ALL squares and 5 or more above the wrong part, for which AND do (clear: 25 and 15).   fail: either at 5 or under
  end         score: MANY's own + 3.5 or more = up, - 3.5 or less = down; the score with lists as second attempts is the run's score, the one without stands beside it
Nothing here stops a training: the word STOP is for a person."""
import argparse, json, re, sys
from pathlib import Path
import numpy as np

TWIN, THIRD, WORSE, EARLY = 80, 1 / 3, 1.05, range(202, 206)                     # epoch 220, and the loss alone before it
MARKS, TIMES, MARKS_STOP, TIMES_STOP = 40, 2, 31, 1.5                            # epoch 250: 31 is what always marking the largest thing gives
MOVED, OVER, CLEAR, CLEAR_OVER, FAIL = 10, 5, 25, 15, 5                          # end, sharing
SCORE = 3.5                                                                      # end, score
LIMITED = ("marks right", "marks right, first code of other tasks", "over the rule's marks", "nothing marked", "twin itself left alone")
H = Path(__file__).resolve().parent; RUNS, WORK = Path("/data/minjun_dev/toy-NEO/runs_mdlarc"), Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"); MANY = "neo_on_arc_base_spliced_off_bank_all6_many_s42"


def log(run, runs):
    """{epoch: loss of the ordinary questions}, the same of the further ones; a run that was stopped and went on is read as it ended"""
    f = runs / f"{run}.log"; t = f.read_text(errors="replace") if f.exists() else ""
    read = lambda begin, key: {int(e): float(v) for e, v in re.findall(rf"^{begin}epoch=(\d+) (?!step=).*?\b{key}=([\d.]+)", t, re.M)}  # noqa: E731
    return dict(loss=read("", "loss"), right=read("", "exact_output_accuracy"), more=read("more ", "loss"), more_right=read("more ", "right"))


def at(curve, epoch, n=5):
    v = [curve[e] for e in range(epoch - n + 1, epoch + 1) if e in curve]; return float(np.mean(v)) if v else None


def least(a, b): return a >= b - 1e-6                                            # a reaches b; the last digits of a float are no difference


def exact(k, file):
    """The look with the shares of its limits unrounded: the answers one by one stand beside it. Without that file the rounded numbers are taken."""
    f = file.with_name(file.stem + ".answers.json")
    if f.exists():
        raw = json.loads(f.read_text()); share = lambda v: 100 * float(np.mean(v))  # noqa: E731
        k["held"].update({n: share(raw["held"][n]) for n in LIMITED if raw["held"].get(n)})
        for p in ("which", "do"): k["exchange"][p].update({"moved, all squares": share(raw["exchange"][p]["program donor"]), "wrong part": share(raw["exchange"][p]["program wrong"])})
    return k


def submission(run, evaluation, work):
    f = sorted((work / run).glob(f"runs/*/evals/{evaluation}/submission.json")); return f[0] if len(f) == 1 and (f[0].parent / "score.json").exists() else None


def score(path): return None if path is None else json.loads((path.parent / "score.json").read_text())["percentage"]


def early(mine, many):
    """the ordinary loss of the first epochs, {epoch: loss} of both runs"""
    e = [e for e in EARLY if e in mine and e in many]
    if not e: return "not in the logs yet", []
    r = float(np.mean([mine[x] for x in e]) / np.mean([many[x] for x in e])); return ("STOP" if r > WORSE else "GO ON" if len(e) == len(EARLY) else "OPEN"), [f"today's loss {100 * (r - 1):+.1f}% against MANY's, mean of epochs {e[0]} to {e[-1]}, at most {100 * (WORSE - 1):.0f} allowed"]


def epoch_220(k, ratio):
    """k: held block of the look, ratio: loss of the ordinary questions against MANY's -> (word, reasons)"""
    none, over, twin = k["nothing marked"], k["over the rule's marks"], k["twin itself left alone"]; a, b = over > 0 and least(THIRD * over, none), twin is not None and least(twin, TWIN); c = ratio is None or ratio <= WORSE
    why = [f"nothing marked {none:.1f} against {over:.1f} over the rule's marks, a third is {THIRD * over:.1f}: {'pass' if a else 'MISSED'}", f"twin left alone {'-' if twin is None else round(twin, 1)}, {TWIN} asked: {'pass' if b else 'MISSED'}",
           "today's loss: not in the logs yet, so this limit is OPEN" if ratio is None else f"today's loss {100 * (ratio - 1):+.1f}% against MANY's at the same epochs, at most {100 * (WORSE - 1):.0f} allowed: {'pass' if c else 'MISSED'}"]
    return ("STOP" if not (a and b and c) else "OPEN" if ratio is None else "GO ON"), why


def epoch_250(k):
    m, o = k["marks right"], k["marks right, first code of other tasks"]; t = m / o if o else float("inf"); w = f"marks right {m:.1f}, with another task's first code {o:.1f}, {t:.2f} times. Go on from {MARKS} and {TIMES} times, stop under {MARKS_STOP} or under {TIMES_STOP} times"
    return ("STOP" if not least(m, MARKS_STOP) or not least(t, TIMES_STOP) else "GO ON" if least(m, MARKS) and least(t, TIMES) else "BETWEEN"), [w]


def sharing(x):
    r, why = {}, []
    for p in ("which", "do"):
        a, b = x[p]["moved, all squares"], x[p]["wrong part"]; r[p] = "fail" if least(FAIL, a) else "clear" if least(a, CLEAR) and least(a - b, CLEAR_OVER) else "pass" if least(a, MOVED) and least(a - b, OVER) else "between"; alone = x[p]["marks alone" if p == "which" else "over marks drawn by us"]; moved, wrong, n = alone["donor's code there"], alone["wrong part there"], alone["squares with own code right"]
        why.append(f"{p}: {a:.1f}% of {x[p]['squares']} squares right with the moved code, {b:.1f}% with the wrong part (nothing moved {x[p]['nothing moved']}%): {r[p]}. {'Marks alone' if p == 'which' else 'Over marks drawn by us'}, where the own code is right ({n} squares): moved {moved}, wrong {wrong}")
    v = set(r.values()); return ("NOT SHARED" if "fail" in v else "SHARED, CLEARLY" if v == {"clear"} else "SHARED" if v <= {"clear", "pass"} else "BETWEEN"), why


def score_word(mine, many): return "UP" if least(mine - many, SCORE) else "DOWN" if least(many - mine, SCORE) else "LEVEL"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("run"); p.add_argument("--control", default=MANY); p.add_argument("--runs", type=Path, default=RUNS); p.add_argument("--work", type=Path, default=WORK); p.add_argument("--out", type=Path, default=H / "out"); a = p.parse_args()
    import os; a.runs, a.work = Path(os.environ.get("MDL_RUNS", a.runs)), Path(os.environ.get("MDL_WORK", a.work)); L, C = log(a.run, a.runs), log(a.control, RUNS); looks = {int(re.search(r"epoch(\d+)\.json$", f.name)[1]): exact(json.loads(f.read_text()), f) for f in sorted(a.out.glob(f"look-{a.run}-epoch[0-9][0-9][0-9].json"))}
    print(f"{a.run}\nbeside {a.control}\n\nepoch | marks right (first code of others) | two steps right | over the rule's marks / nothing marked | twin alone | 400 of the trial: marks, two steps | one code moved, right / wrong part: which, do | today's loss (MANY) | further questions (MANY)"); num = lambda v, d=4: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    for e, k in looks.items():
        h, u, x = k["held"], k["usual"], k["exchange"]; over = h["over the rule's marks"]; print(f"{e:5d} | {h['marks right']:.1f} ({h['marks right, first code of other tasks']:.1f}) | {h['two steps right']} | {over:.1f} / {h['nothing marked']:.1f} | {num(h['twin itself left alone'], 1)} | {u['marks right']}, {u['two steps right']} | "
                                                              + ", ".join(f"{x[q]['moved, all squares']:.1f} / {x[q]['wrong part']:.1f}" for q in ("which", "do")) + f" | {num(at(L['loss'], e))} ({num(at(C['loss'], e))}) | {num(at(L['more'], e))} ({num(at(C['more'], e))})")
    if looks:
        k = looks[max(looks)]; n = k["names"]; print(f"\nsame code in two hand-made tasks on other grids, epoch {max(looks)}, first / second code: " + "; ".join(f"{q}: {v['first']} / {v['second']}" for q, v in n.items()) + f"\ncodes in use on the 402 held tasks {k['held']['different codes']}, the commonest {k['held']['commonest code %']}%; step 1 marks nothing in {k['held']['marks nothing']}%")
        print(f"constant guesses on the 402: {k['chance']}")
    print()
    def tell(when, r): print(f"{when}: {r[0]}"); [print("   " + w) for w in r[1]]
    tell("EPOCHS 202 TO 205", early(L["loss"], C["loss"]))
    if 220 in looks: m, c = at(L["loss"], 220), at(C["loss"], 220); tell("EPOCH 220", epoch_220(looks[220]["held"], m / c if m and c else None))
    else: print("EPOCH 220: not measured")
    if 250 in looks: tell("EPOCH 250", epoch_250(looks[250]["held"]))
    else: print("EPOCH 250: not measured")
    if 330 in looks: tell("END, SHARING", sharing(looks[330]["exchange"]))
    else: print("END, SHARING: not measured")
    with_, plain, many = submission(a.run, "final_with_lists", a.work), submission(a.run, "final", a.work), submission(a.control, "final", WORK)
    if many is None or plain is None: print(f"END, SCORE: not there yet (this run {num(score(plain), 2)}, MANY {num(score(many), 2)})")
    else:
        sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc"); import mdl_paired as P
        s, m = {n: score(f) for n, f in (("with lists", with_), ("without lists", plain))}, score(many); main_ = "with lists" if s["with lists"] is not None else "without lists"; truth = json.loads(P.SOLUTIONS.read_text()); by = lambda f: P.by_task(json.loads(f.read_text()), truth)  # noqa: E731
        tell("END, SCORE", (score_word(s[main_], m), [f"{n} {v:.2f} against MANY's {m:.2f}: {v - m:+.2f}, {score_word(v, m)}; 95% over the tasks, not over seeds {P.difference(by(f), by(many))[1:]}" for n, v, f in (("with lists", s["with lists"], with_), ("without lists", s["without lists"], plain)) if v is not None] + ([] if with_ else ["the search for lists has left no score: this is the score without lists"])))
        if with_ is not None:
            j = json.loads((with_.parent / "lists.json").read_text()); d, w = by(with_), by(plain); print(f"   lists: {j['searched']} tasks searched, {len(j['second_attempts'])} second attempts are a list's ({sum(q['was_there_already'] for q in j['second_attempts'])} stood there already); they win {int((d > w).sum())} tasks and lose {int((d < w).sum())}")
        if 330 in looks:
            q, z = sharing(looks[330]["exchange"])[0], score_word(s[main_], m); shared = q.startswith("SHARED"); do = looks[330]["exchange"]["do"]; only = least(do["moved, all squares"], MOVED) and least(do["moved, all squares"] - do["wrong part"], OVER)
            print("NEXT (DESIGN.md): " + ("the controls, then two rounds for longer programs" if shared and z != "DOWN" else "the first aim is met; read the score again with lists off at test" if shared else "only the deed is shared: say exactly that; the choice goes back to the small world, no second seed" if only and q == "NOT SHARED" else "end this line" if q == "NOT SHARED" else "between the limits: open, no claim"))


if __name__ == "__main__": main()
