"""(1) marks 2 and 3 counted from the single answers; also with every task the same weight. (2) which tasks keep an operation back, from the run's own rule. (3) mark 4: the lists. (4) is the shared fall of LOO, and the small-input effect, only head room? (5) new grids: already trained on after turning and recolouring?"""
import collections, json, pickle, sys
from pathlib import Path
import numpy as np
J = Path(__file__).resolve().parent; A = J.parent; P = Path("/data/minjun_dev/toy-NEO/runs_mdlarc/programs"); rng = np.random.default_rng(5)
FOUR = {"turn 1", "turn 3", "turn 6", "turn 7"}
def f3(x, m): return f"{x:5.1f} [{np.percentile(m, 2.5):5.1f}, {np.percentile(m, 97.5):5.1f}]"
print("(1) right % | every task the same weight | questions, tasks, operations")
for name, f in (("no practice", A / "marks/prim/neo_on_arc_rearc_s42-primitives.json"), ("replaced", P / "neo_on_arc_rearc_spliced_off_s42-primitives.json"), ("added", P / "neo_on_arc_rearc_spliced_off_added_practice_s42-primitives.json")):
    d = json.load(open(f)); rows = d[next(k for k in d if k.startswith("rows, put in"))]
    for g, isin in (("exchanges", lambda o: o not in ("", None) and o.startswith("exchange")), ("four turns", lambda o: o in FOUR)):
        for prog in ("its codes beside", "another operation's codes beside"):
            t = collections.defaultdict(list); ops = collections.Counter()
            for task, grid, op, met, same, program, right in rows:
                if program == prog and op and isin(op) and met != "met" and not same: t[task].append(right); ops[op] += 1
            k, n = np.array([sum(x) for x in t.values()]), np.array([len(x) for x in t.values()]); i = rng.integers(0, len(n), (4000, len(n))); print(f"  {name:12} {g:11} {prog:34} {f3(100*k.sum()/n.sum(), 100*k[i].sum(1)/n[i].sum(1))} | {f3(100*(k/n).mean(), 100*(k/n)[i].mean(1))} | {n.sum()}, {len(n)}, {len(ops)}")
sys.path.insert(0, "/data/minjun_dev/toy-NEO/runs_mdlarc")
print("(3) mark 4, equal code numbers:"); F = {}
for r in ("neo_on_arc_rearc_s42", "neo_on_arc_rearc_spliced_off_s42", "neo_on_arc_rearc_spliced_off_added_practice_s42"): F[r] = set(json.load(open(A / f"marks/shared/out/final-{r}.json"))["strict"]); print("  ", r, len(F[r]))
a, b, c = F.values(); print("   in the lists of: no practice and added", len(a & c), ", replaced and added", len(b & c), ", no practice and replaced", len(a & b))
i = rng.integers(0, 400, (10000, 400)); z = lambda s: np.array([1.0] * len(s) + [0.0] * (400 - len(s)))
T = sorted(json.load(open("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes/rows.json"))); y = lambda s: np.array([t in s for t in T], float)
print("   added less no practice, paired over the 400 tasks:", f3(sum(y(c) - y(a)), (y(c) - y(a))[i].sum(1)), " added less replaced:", f3(sum(y(c) - y(b)), (y(c) - y(b))[i].sum(1)))
print("(4) head room"); C = A / "cause"; Q = pickle.load(open(C / "lists.pkl", "rb")); KEY = [q["key"] for q in Q]; m = np.array([n for n, k in enumerate(KEY) if k[0] == "loo"]); u, ti = np.unique([KEY[n][1] for n in m], return_inverse=True); nq = np.bincount(ti)
R = dict(plain="neo_on_arc_rearc_s42", six="neo_on_arc_rearc_all6_s42", replaced="neo_on_arc_rearc_spliced_off_s42", added="neo_on_arc_rearc_spliced_off_added_practice_s42", vector="neo_once_rearc", plain43="neo_on_arc_rearc_s43", replaced43="neo_on_arc_rearc_spliced_off_s43", bank="neo_on_arc_rearc_bank_all6_s42", six43="neo_on_arc_rearc_all6_s43")
v = lambda r, e: np.bincount(ti, (np.load(C / f"out/{R[r]}-e{e}.npz")["wrong"] == 0)[m]) / nq; L = {k: v(k, 330) for k in ("plain", "six", "replaced", "added", "vector")}
def rank(a): _, i, n = np.unique(a, return_inverse=True, return_counts=True); return (np.cumsum(n) - (n - 1) / 2)[i]
def part(a, b, zs):
    X = np.column_stack([np.ones(400)] + [rank(z) for z in zs]); q = lambda y: y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; return np.corrcoef(q(rank(a)), q(rank(b)))[0, 1]
size = np.bincount(ti, [len(Q[n]["x"]) * len(Q[n]["x"][0]) for n in m]) / nq; vv = L["vector"]; zs = [vv, vv ** 2]; hard = [vv, np.abs(rank(vv) - 200)]
for n, x, w in (("(replaced-plain) with (added-six)", L["replaced"] - L["plain"], L["added"] - L["six"]), ("(replaced-six) with (added-plain)", L["replaced"] - L["six"], L["added"] - L["plain"])):
    b = [part(x[d], w[d], [h[d] for h in hard]) for d in rng.integers(0, 400, (1000, 400))]; print(f"   LOO changes {n}: with how hard the task is for the free vector held fixed {part(x, w, hard):+.2f} [{np.percentile(b,2.5):+.2f}, {np.percentile(b,97.5):+.2f}]")
d = (L["replaced"] + L["added"] - L["plain"] - L["six"]) / 2; q = np.quantile(size, (1/3, 2/3)); g = (size <= q[0], (size > q[0]) & (size <= q[1]), size > q[1])
print("   LOO level of the thirds by input size:", {k: [round(100 * float(x[z].mean()), 1) for z in g] for k, x in L.items()}, "| six - plain by thirds", [round(100 * float((L['six'] - L['plain'])[z].mean()), 1) for z in g])
print(f"   change against size, hardness held fixed {part(d, size, hard):+.2f}; six - plain against size {part(L['six'] - L['plain'], size, hard):+.2f}")
for e in (50, 100): print(f"   epoch {e}, LOO by thirds: replaced43 - plain43", [round(100 * float((v('replaced43', e) - v('plain43', e))[z].mean()), 1) for z in g], " plain43 - plain", [round(100 * float((v('plain43', e) - v('plain', e))[z].mean()), 1) for z in g], " light practice - six", [round(100 * float((v('bank', e) - v('six', e))[z].mean()), 1) for z in g], " added - plain", [round(100 * float((v('added', e) - v('plain', e))[z].mean()), 1) for z in g])
