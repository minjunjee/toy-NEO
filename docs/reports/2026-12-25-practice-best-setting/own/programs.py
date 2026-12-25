"""Questions 1: the program every task writes for itself, whether it works at home, and whether it does its own rule on grids of other tasks (MARKS.md).  run.sh <run> programs.py     Writes out/programs-<run>.json"""
from trained import *
import pickle
H = Path(__file__).resolve().parent; a = arguments(__doc__); t0 = time.time(); e = Run(a.run); R = pickle.load(open(H / "data/rules.pkl", "rb")); T = sorted(e.own); same = R["same"]
tup = lambda g: tuple(map(tuple, g)); say = lambda *w: print(*w, "|", round(time.time() - t0), "s", flush=True); say(e.tag, e.trained)
# the candidates of every task, and its program
pairs = [(t, p) for t in T for p in e.own[t] + e.unseen[t][JUDGE]]; wrote = collections.defaultdict(collections.Counter)
for (t, _), c in zip(pairs, e.programs_of([p for _, p in pairs])): wrote[t][tuple(c.tolist())] += 1
ask = [(t, d, n, p) for t in T for d in wrote[t] for n, p in enumerate(e.unseen[t])]; hit = collections.Counter(); say(len(pairs), "pairs read,", len({d for w in wrote.values() for d in w}), "different programs,", len(ask), "checks")
for (t, d, n, _), ok in zip(ask, e.check([(p["input"], p["output"], d) for _, d, _, p in ask])[0]): hit[t, d, n < 8] += bool(ok)
prog = {t: max(sorted(w), key=lambda d: (hit[t, d, True], w[d])) for t, w in wrote.items()}; home = {t: hit[t, prog[t], False] for t in T}
say("works at home (4 of the 8 counting pairs):", sum(v >= 4 for v in home.values()), "tasks | right on the counting pairs", round(100 * sum(home.values()) / 8 / len(T), 1), "%")
# the questions on other tasks' grids
Q, r, at = {}, random.Random(3), collections.defaultdict(list)
for i, (t, *_ ) in enumerate(R["pool"]): at[t].append(i)
def fits(t, i): b, g, y = R["pool"][i]; z = R["table"][t][i]; return z not in (None, g, y) and len(z) * len(z[0]) > 1 and tokens(g) + tokens(z) <= 900
for t in T:
    others = [b for b in T if b not in same[t]]; r.shuffle(others)
    Q[t] = [i for b in others if (ok := [i for i in at[b] if fits(t, i)]) for i in [r.choice(ok)]][:24]
items, floor = [(t, d, i) for t in T if len(Q[t]) >= 10 for d in wrote[t] for i in Q[t]], []
for t in T:
    for i in Q[t] if len(Q[t]) >= 10 else []:
        o = r.choice([b for b in T if b not in same[t]])
        for _ in range(50):
            if R["table"][o][i] not in (None, R["table"][t][i]): break
            o = r.choice([b for b in T if b not in same[t]])
        floor.append((t, prog[o], i))
got = e.check([(R["pool"][i][1], R["table"][t][i], d) for t, d, i in items + floor])[0]; right = dict(zip(items, got)); low = collections.defaultdict(list)
for (t, _, _), ok in zip(floor, got[len(items):]): low[t].append(bool(ok))
out = {}
for t in T:
    out[t] = dict(program=prog[t], choose=hit[t, prog[t], True], home=home[t], pairs=[[list(d), n] for d, n in wrote[t].items()], asked=len(Q[t]))
    if t in low:
        mine = [bool(right[t, prog[t], i]) for i in Q[t]]; first, second = Q[t][::2], Q[t][1::2]; best = max(sorted(wrote[t]), key=lambda d: (sum(right[t, d, i] for i in first), d == prog[t]))
        out[t] |= dict(elsewhere=mine, floor=low[t], best=list(best), best_elsewhere=[bool(right[t, best, i]) for i in second], fixed=[i for i in Q[t]])
asked = [t for t in T if t in low]; far = lambda k, ts: [t for t in ts if np.mean(out[t][k]) >= .5]; works = [t for t in asked if home[t] >= 4]
def ci(v): b = np.random.default_rng(0); v = np.array(v, float); return round(100 * v.mean(), 1), np.percentile(100 * v[b.integers(0, len(v), (2000, len(v)))].mean(1), (2.5, 97.5)).round(1).tolist()
say("tasks asked elsewhere (10 or more grids of other tasks):", len(asked), "of them working at home", len(works))
for name, ts in (("all asked", asked), ("working at home", works)):
    for k in ("elsewhere", "best_elsewhere", "floor"): print(f"   {name:16} {k:15} right on a grid, mean over tasks {ci([np.mean(out[t][k]) for t in ts])} | right on half or more: {len(far(k, ts))} tasks", flush=True)
res = dict(run=e.tag, tasks=len(T), works=sum(v >= 4 for v in home.values()), asked=len(asked), carried=far("elsewhere", asked), carried_best=far("best_elsewhere", asked), carried_floor=far("floor", asked), per=out)
(H / f"out/programs-{e.tag}.json").write_text(json.dumps(res, default=int)); say("carried out elsewhere:", *res["carried"], "| GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
