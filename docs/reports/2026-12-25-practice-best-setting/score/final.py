"""The evaluation tasks, once, by the rule of RULE.md.
final.py answers     applies the rule to out/found-evaluation.json and the run's own submission; writes out/answers.json; no answer of a task is opened
final.py score       opens the answers: the new score against the old one, paired by task; then the ceiling with hand-written operations (out/byhand-evaluation-*.json)"""
import collections, json, sys, time; sys.dont_write_bytecode = True
sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
from pathlib import Path
import numpy as np, ops, bank as BK
from nice import act
from pooled import *
from rule import *
RUN = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_s42"); OLD = json.loads(next(RUN.glob("runs/*/evals/final/submission.json")).read_text())
hand = lambda task: [[text(a["attempt_1"]), text(a["attempt_2"])] for a in OLD[task]]  # noqa: E731


def by_hand(g, l):
    g = np.asarray(g, np.int8)
    for o in l:
        g = BK.result(ops.View(g), tuple(o))
        if g is None: return None
    return text(g.tolist())


def paired(new, old, draws=10000):
    d = np.array([new[t] - old[t] for t in sorted(old)]); m = d[np.random.default_rng(0).integers(0, len(d), (draws, len(d)))].mean(1); return f"{100 * d.mean():+.2f} points ({100 * np.percentile(m, 2.5):+.2f} to {100 * np.percentile(m, 97.5):+.2f})"


if sys.argv[1] == "answers":
    F = load("found-evaluation"); res = {}
    for t in OLD:
        ls = believed("evaluation", t, F[t]); said = [lists_say({"lists": ls}, g, least=LEAST) for g in range(len(OLD[t]))] if ls else []
        res[t] = {"lists": [" > ".join(map(act, l["acts"])) for l in ls], "ways": [right_ways(l) for l in ls], "said": said, "two": [two(*a, s["answer"]) for a, s in zip(hand(t), said)] if ls else hand(t)}
    (OUT / "answers.json").write_text(json.dumps(res)); has = [t for t in res if res[t]["lists"]]
    print(time.strftime("%F %T UTC", time.gmtime()), len(has), "tasks with a list that counts;", sum(set(a) - {None} != set(b) - {None} for t in has for a, b in zip(res[t]["two"], hand(t))), "of", sum(len(res[t]["two"]) for t in has), "test grids get another second answer")
    for t in has: print(t, res[t]["lists"], res[t]["ways"], [("as the first" if s["answer"] == h[0] else "as the second" if s["answer"] == h[1] else "new" if s["answer"] else "nothing written", s["for"], s["of"]) for s, h in zip(res[t]["said"], hand(t))])
else:
    A, Y = load("answers"), {t: [text(g) for g in v] for t, v in json.loads((RUN / "assets/solutions.json").read_text()).items()}; score = lambda two: {t: np.mean([y in a for y, a in zip(Y[t], two[t])]) for t in Y}  # noqa: E731
    old, new = score({t: hand(t) for t in OLD}), score({t: v["two"] for t, v in A.items()}); print(f"old {100 * np.mean(list(old.values())):.2f}  new {100 * np.mean(list(new.values())):.2f}", paired(new, old))
    print("gained", [(t, A[t]["lists"]) for t in Y if new[t] > old[t]], "\nlost", [(t, A[t]["lists"]) for t in Y if new[t] < old[t]])
    for t in A:
        if A[t]["lists"]: print(t, A[t]["lists"], "the lists right", [s["answer"] == y for s, y in zip(A[t]["said"], Y[t])], "| vote first", [h[0] == y for h, y in zip(hand(t), Y[t])], "second", [h[1] == y for h, y in zip(hand(t), Y[t])])
    # the ceiling: every hand-written operation as a perfect program
    for name in ("practised-3", "bank-2"):
        H = load(f"byhand-evaluation-{name}"); X = json.loads((RUN / "assets/challenges.json").read_text()); best, some, rows = {t: hand(t) for t in OLD}, {t: hand(t) for t in OLD}, []
        for t in OLD:
            n = min((int(n) for n, l in H[t].items() if n != "late" and l), default=0)
            if not n: continue
            said = [collections.Counter(a for l in H[t][str(n)] if (a := by_hand(p["input"], l))) for p in X[t]["test"]]; top = [c.most_common(1)[0][0] if c else None for c in said]
            best[t] = [two(*h, a) for h, a in zip(hand(t), top)]; some[t] = [[*h, *c] for h, c in zip(hand(t), said)]; rows.append((t, n, len(H[t][str(n)]), "commonest right", [a == y for a, y in zip(top, Y[t])], "some list right", [y in c for c, y in zip(said, Y[t])], "vote", [y in h for h, y in zip(hand(t), Y[t])], H[t][str(n)][0]))
        b, s = score(best), score(some); print(f"\nby hand, {name}: {len(rows)} tasks with a list by length", collections.Counter(r[1] for r in rows), f"| the commonest answer in the second place {100 * np.mean(list(b.values())):.2f}", paired(b, old), f"gained {sum(b[t] > old[t] for t in Y)} lost {sum(b[t] < old[t] for t in Y)}", f"| if the right one of the lists could be told {100 * np.mean(list(s.values())):.2f}", paired(s, old), f"gained {sum(s[t] > old[t] for t in Y)}")
        for r in rows: print("  ", *r)
