"""Votes: the right answer against the wrong ones, before and after the filter by the demonstrations (symbolic guards of the evaluation, best setting only)."""
from core import *
sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo/src")
import common as ARC


def guarded(run, guard=True):
    """(task, i) -> (votes of the right answer, [votes of the wrong answers that count, most first], votes thrown away, [(votes, right, grid) that count])"""
    a = answers(run); out = {}
    for t in T:
        G = ARC.symbolic_guards(EV[t]["train"])
        for i in range(len(EV[t]["out"])):
            c = [x for x in a[t, i] if not x[2]]
            k = [x for x in c if not guard or ARC.symbolic_guard_rejection(G, x[3], EV[t]["test"][i]) is None] or c
            out[t, i] = (sum(n for n, ok, *_ in k if ok), [n for n, ok, *_ in k if not ok], 80 - sum(n for n, *_ in k), [(n, ok, g) for n, ok, _, g in k])
    return out


def wins(r, w):
    """1 if the right answer is one of the two most voted; ties share the places"""
    if not r: return 0.0
    up, tie = sum(n > r for n in w), sum(n == r for n in w)
    return 1.0 if up + tie < 2 else 0.0 if up >= 2 else (2 - up) / (tie + 1)


if __name__ == "__main__":
    V = {k: guarded(r) for k, r in BEST.items()}; N = {k: guarded(r, False) for k, r in BEST.items()}; S = {k: score(r) for k, r in BEST.items()}
    one = lambda V: per_task(lambda t, i: V[t, i][0] / 80)
    print("run        submitted   my count of votes: filtered   unfiltered   | right share: of all 80, of the answers that pass | wrong ones that pass, first and second, share of 80")
    for k in BEST:
        f = per_task(lambda t, i: wins(*V[k][t, i][:2])); u = per_task(lambda t, i: wins(*N[k][t, i][:2]))
        w1 = per_task(lambda t, i: (V[k][t, i][1] + [0])[0] / 80); w2 = per_task(lambda t, i: (V[k][t, i][1] + [0, 0])[1] / 80); pas = per_task(lambda t, i: V[k][t, i][0] / (80 - V[k][t, i][2]))
        dist = per_task(lambda t, i: len(N[k][t, i][3])); w = per_task(lambda t, i: len(N[k][t, i][1])); top = per_task(lambda t, i: max(n for n, *_ in N[k][t, i][3]) / 80 if N[k][t, i][3] else 0)
        print(f"{k:9} {100*S[k].mean():6.2f}  {100*f.mean():6.2f}  {100*u.mean():6.2f} | {100*one(V[k]).mean():.2f} {100*pas.mean():.2f} | {100*w1.mean():.2f} {100*w2.mean():.2f} | different answers of 80: {dist.mean():.1f}, share of the most voted {100*top.mean():.1f}")
    print("\nWHAT CHANGES THE SCORE: votes of the right answer from one run, votes of the wrong ones from another (filtered)")
    for a in ("plain", "six", "replaced", "added"):
        print(f"  right from {a:9}", "  ".join(f"wrong from {b}: {100*per_task(lambda t, i: wins(V[a][t, i][0], V[b][t, i][1])).mean():.2f}" for b in ("plain", "six", "replaced", "added")))
    print("\nWIN BY SHARE OF RIGHT VIEWS (questions, 419 a run): share of the 80 that is right -> questions, of them won %")
    edges = [0, 1, 4, 8, 16, 32, 56, 81]
    for k in BEST:
        l = []
        for lo, hi in zip(edges, edges[1:]):
            q = [wins(*v[:2]) for v in V[k].values() if lo <= v[0] < hi]; l.append(f"{lo}-{hi-1}: {len(q):3} {100*np.mean(q):4.0f}")
        print(f"  {k:9}", "  ".join(l))
    print("\nplaces of the right answer after the filter (questions): 1st, 2nd, 3rd to 5th, later, absent")
    for k in BEST:
        c = collections.Counter()
        for r, w, *_ in V[k].values():
            p = 1 + sum(n >= r for n in w) if r else 0; c["absent" if not r else "1" if p == 1 else "2" if p == 2 else "3-5" if p <= 5 else "later"] += 1
        print(f"  {k:9}", {x: c[x] for x in ("1", "2", "3-5", "later", "absent")})
