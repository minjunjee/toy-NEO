from features import *
from things import turned_things, D1
from part3 import look
from votes import guarded, wins
import re
print("A. HOW MANY OF THE LOST QUESTIONS SHOW A PRACTISED OPERATION IN AN ANSWER THAT WAS HANDED IN")
V = {k: guarded(r) for k, r in BEST.items()}; W = {"right answer, turned or flipped", "right answer, two colours exchanged", "right answer, turned and two colours exchanged", "the input, turned or flipped", "the input, two colours exchanged", "a demonstration's output, turned or flipped", "a demonstration's output, two colours exchanged"}
def leaks(t, i, g):
    x, y = EV[t]["test"][i], EV[t]["out"][i]; s = look(t, i, g) & W
    if turned_things(x, g) - turned_things(x, y): s = s | {"a thing turned that should not be"}
    return s
Q = list(V["plain"])
for a, b, n in (("replaced", ("plain", "six"), "lost by replaced"), ("added", ("plain", "six"), "lost by added"), ("plain", ("replaced", "added"), "lost by plain, won by both practised"), ("six", ("replaced", "added"), "lost by all six, won by both practised"), ("plain", ("vector",), "lost by plain, won by the free vector")):
    qs = [q for q in Q if wins(*V[a][q][:2]) < 1 and all(wins(*V[r][q][:2]) == 1 for r in b)]; hit = {}
    for q in qs:
        s = set().union(*[leaks(*q, g) for n_, ok, g in V[a][q][3] if not ok][:2]) if any(not c[1] for c in V[a][q][3]) else set()
        if s: hit[q[0]] = sorted(s)
    print(f"  {n}: {len(qs)} questions, {len(hit)} with such an answer among the two handed in:", hit)
print("\nB. ALL SUCH ANSWERS TAKEN OUT (not counted at all) or COUNTED AS RIGHT (upper bound): two-answer score")
K = {k: {q: [(n, ok, bool(not ok and leaks(*q, g))) for n, ok, g in V[k][q][3]] for q in Q} for k in BEST}
out, up = {}, {}
for k in BEST:
    now = per_task(lambda t, i: wins(*V[k][t, i][:2])); out[k] = per_task(lambda t, i: wins(sum(n for n, ok, l in K[k][t, i] if ok), [n for n, ok, l in K[k][t, i] if not ok and not l])) - now; up[k] = per_task(lambda t, i: wins(sum(n for n, ok, l in K[k][t, i] if ok or l), [n for n, ok, l in K[k][t, i] if not ok and not l])) - now
    print(f"  {k:9} now {100*now.mean():.2f}, taken out +{100*out[k].mean():.2f}, counted as right +{100*up[k].mean():.2f}")
for n, v in (("taken out", out), ("counted as right", up)): print(f"  practised beyond plain, {n}:", show((v["replaced"] + v["added"] - v["plain"] - v["six"]) / 2, 2))
print("\nC. SIZE OF THE INPUT: the same mean of two less mean of two among six seeds of the model without NEO (best setting), 45 ways")
R6 = ["repro_rearc", "rearc_s43", "rearc_s44", "rearc_s45", "rearc_s46", "rearc_s47"]
def O(r): a = answers(r); return per_task(lambda t, i: sum(n for n, ok, *_ in a[t, i] if ok) / 80)
o = [O(r) for r in R6]; x = np.array([F[t][0]["cells of an input, mean"] for t in T]); corr = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]  # noqa: E731
c = [corr(x, o[a] + o[b] - o[p] - o[q]) for a, b, p, q in ((a, b, p, q) for a, b in itertools.combinations(range(6), 2) for p, q in itertools.combinations(range(6), 2) if not {a, b} & {p, q} and (a, b) < (p, q))]; print(f"  {len(c)} ways: |r| mean {np.mean(np.abs(c)):.3f}, largest {np.max(np.abs(c)):.3f}; practised less plain +0.198")
print("\nD. TRAINING FIT READ FROM THE LOGS: exact whole answers on training questions, % (plain and 'added' on the ordinary questions; 'replaced' counts its practice too)")
LOG = Path("/data/minjun_dev/toy-NEO/runs_mdlarc"); fit = {}
for r in ("neo_on_arc_rearc_s42", "neo_on_arc_rearc_s43", "neo_on_arc_rearc_all6_s42", "neo_on_arc_rearc_spliced_off_s42", "neo_on_arc_rearc_spliced_off_s43", "neo_on_arc_rearc_spliced_off_added_practice_s42", "neo_once_rearc"):
    fit[r] = {int(a): float(b) for a, b in re.findall(r"^epoch=(\d+) lr=.*?exact_output_accuracy=([\d.]+)%", (LOG / f"{r}.log").read_text(errors="replace"), re.M)}
    print(f"  {r:50}", " ".join(f"{e}: {np.mean([fit[r][x] for x in range(e-4, e+1) if x in fit[r]]):.1f}" for e in (30, 50, 100, 120, 200, 300, 330) if e in fit[r]), "| last epoch read", max(fit[r]), "(mean of five epochs up to the one named)")
e = [x for x in fit["neo_on_arc_rearc_spliced_off_s43"] if 20 < x and x in fit["neo_on_arc_rearc_spliced_off_s42"]]; print("  replaced, seed 42 less 43 over epochs 21 to", max(e), f": {np.mean([fit['neo_on_arc_rearc_spliced_off_s42'][x]-fit['neo_on_arc_rearc_spliced_off_s43'][x] for x in e]):+.2f}", f"| plain less replaced (seed 42) over the same {np.mean([fit['neo_on_arc_rearc_s42'][x]-fit['neo_on_arc_rearc_spliced_off_s42'][x] for x in e]):+.2f}", f"| plain less added {np.mean([fit['neo_on_arc_rearc_s42'][x]-fit['neo_on_arc_rearc_spliced_off_added_practice_s42'][x] for x in e]):+.2f}")
e = [x for x in fit["neo_on_arc_rearc_s43"] if 20 < x]; print("  plain, seed 42 less 43 over epochs 21 to", max(e, default=0), f": {np.mean([fit['neo_on_arc_rearc_s42'][x]-fit['neo_on_arc_rearc_s43'][x] for x in e]):+.2f}" if e else "")
