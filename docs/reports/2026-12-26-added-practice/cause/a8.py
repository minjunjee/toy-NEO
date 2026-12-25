"""Reasons (d) and (h) from more.py."""
from an import *
def more(r, e=330):
    f = C / f"out/more-{FULL[r]}-e{e}.npz"; return np.load(f) if f.exists() else None
print("(h) ONE PROGRAM FOR ALL PAIRS: right % with the pairs' own programs -> with the one that agrees most with the others")
for e in (200, 330):
    D = {}
    for r in ("plain", "six", "replaced", "added"):
        m, z = more(r, e), load(r, e)
        if m is None or "agreed_at" not in m.files: continue
        v = np.zeros(len(Q)); v[m["agreed_at"]] = m["agreed_right"]; D[r] = {s: by_task(v, s) - by_task(z["right"], s) for s in ("loo", "test")}
        print(f"  {r:9} e{e}", "  ".join(f"{s} {100*by_task(z['right'], s).mean():.1f} -> {100*by_task(v, s).mean():.1f}, change {show(D[r][s])}" for s in ("loo", "test")))
    for a in ("replaced", "added"):
        for b in ("plain", "six"):
            if a in D and b in D: print(f"     {a} less {b}: " + "  ".join(f"{s} {show(D[a][s] - D[b][s])}" for s in ("loo", "test")))
print("\n(d) HOW LIKELY IS THE RIGHT ANSWER TURNED, OR WITH TWO COLOURS EXCHANGED? demonstrations of the evaluation tasks, no evaluation output")
for e in (200, 330):
    keep = {}
    for r in ("plain", "six", "replaced", "added", "vector"):
        m = more(r, e)
        if m is None: continue
        n, turn, w = m["turned_about"].T; nll = m["turned_nll"]; true = {a: x for a, x, k in zip(n, nll, w) if k == -1}
        best = collections.defaultdict(lambda: [np.inf, np.inf])
        for a, t, k, x in zip(n, turn, w, nll):
            if k != -1: best[a][0 if t else 1] = min(best[a][0 if t else 1], x)
        ids = sorted(true); T_ = np.array([true[i] for i in ids]); B = np.array([best[i] for i in ids]); keep[r] = np.array([TASK[i] for i in ids]), T_, B
        print(f"  {r:9} e{e} questions {len(ids)}: right answer's probability {100*np.exp(-T_).mean():.1f}%; best turned one likelier than the right one {100*(B[:,0] < T_).mean():.2f}%, best exchanged one {100*(B[:,1] < T_).mean():.2f}%; their mean probability {100*np.exp(-B[:,0]).mean():.2f}%, {100*np.exp(-B[:,1]).mean():.2f}%")
    if "plain" in keep:
        for r in keep:
            if r == "plain": continue
            t, a, b = keep["plain"]; _, a2, b2 = keep[r]; u = np.unique(t); g = lambda v: np.array([v[t == x].mean() for x in u])
            print(f"     {r} less plain, over tasks: right {show(g(np.exp(-a2)) - g(np.exp(-a)))}  turned {show(g(np.exp(-b2[:,0])) - g(np.exp(-b[:,0])))}  exchanged {show(g(np.exp(-b2[:,1])) - g(np.exp(-b[:,1])))}")
print("\n(d) THE OPERATIONS' CODES in the programs of the evaluation tasks, and the loss of the tasks that use them")
import a5
for r in ("plain", "six", "replaced", "added"):
    m, z = more(r), load(r, 330)
    if m is None: continue
    ops = m["op_codes"]; o = m["op"]; n = np.bincount(ops.ravel(), minlength=512); opset = {}                    # a code belongs to an operation if a third of the pairs that show it have it somewhere
    for k in np.unique(o):
        c = ops[o == k]; has = np.array([(c == q).any(1).mean() for q in range(512)]); opset[k] = set(np.flatnonzero(has >= 1/3))
    allop = set().union(*opset.values()); ev, tr = a5.programs(z); share = {t: np.mean([np.isin(c, list(allop)).mean() for c in v]) for t, v in ev.items()}; st = np.mean([np.mean([np.isin(c, list(allop)).mean() for c in v]) for v in tr.values()])
    who = collections.Counter(q for s in opset.values() for q in s)
    print(f"  {r:9} codes that belong to an operation {len(allop)}, to exactly one {sum(v == 1 for v in who.values())}; share of the places of evaluation tasks' programs that hold one {100*np.mean(list(share.values())):.1f}%, of training tasks' {100*st:.1f}%")
    if r in ("replaced", "added"):
        sys.path.insert(0, str(C.parent / "lost")); import core; S = {k: core.score(q) for k, q in core.BEST.items()}; x = np.array([share[t] for t in core.T])
        for b in ("plain", "six"):
            d = S[r] - S[b]; print(f"     change in score against {b}: tasks with no such code {show(d[x == 0])} ({(x == 0).sum()} tasks), with up to a third {show(d[(x > 0) & (x <= 1/3)])} ({((x > 0) & (x <= 1/3)).sum()}), with more {show(d[x > 1/3])} ({(x > 1/3).sum()})")
            l = by_task(z["right"], "loo") - by_task(load(b, 330)["right"], "loo"); print(f"     change in LOO:                 {show(l[x == 0])}   {show(l[(x > 0) & (x <= 1/3)])}   {show(l[x > 1/3])}")
