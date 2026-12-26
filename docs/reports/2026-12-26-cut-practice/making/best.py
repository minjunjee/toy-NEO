"""The most tasks that can be written with at most k operations, each used in the chosen lists of two tasks or more (exact, by integer programming; a list that holds another list of the same task is left out)."""
import collections, numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
def small(ls):
    ls = sorted({frozenset(l) for l in ls}, key=lambda l: (len(l), sorted(map(str, l)))); out = []
    for l in ls:
        if not any(m <= l for m in out): out.append(l)
    return out
def settle(lists):
    keep = {t: small(ls) for t, ls in lists.items() if ls}
    while True:
        used = collections.Counter(g for ls in keep.values() for g in set().union(*ls))
        new = {t: [l for l in ls if all(used[g] >= 2 for g in l)] for t, ls in keep.items()}; new = {t: l for t, l in new.items() if l}
        if new == keep: return keep
        keep = new
def best(lists, k=None, seconds=20, twice=True, private=0):
    """tasks, operations, chosen lists, proven? private: how many operations of one's own a list may hold beside a shared one"""
    keep = settle(lists) if twice else {t: small(ls) for t, ls in lists.items() if ls}
    if not keep: return 0, 0, {}, True
    ops_ = sorted({g for ls in keep.values() for l in ls for g in l}, key=str); at = {g: i for i, g in enumerate(ops_)}; X = [(t, l) for t, ls in keep.items() for l in ls]; n, m = len(X), len(ops_)
    rows, lo, hi = [], [], []
    by_t, by_o = collections.defaultdict(list), collections.defaultdict(list)
    for i, (t, l) in enumerate(X):
        by_t[t].append(i)
        for g in l: by_o[g].append(i); rows.append({i: 1, n + at[g]: -1}); lo.append(-np.inf); hi.append(0)
    for t, v in by_t.items(): rows.append({i: 1 for i in v}); lo.append(0); hi.append(1)
    if twice:
        for g, v in by_o.items(): rows.append({**{i: 1 for i in v}, n + at[g]: -2}); lo.append(0); hi.append(np.inf)
    if k is not None: rows.append({n + j: 1 for j in range(m)}); lo.append(0); hi.append(k)
    A = lil_matrix((len(rows), n + m))
    for r, d in enumerate(rows):
        for c, v in d.items(): A[r, c] = v
    cost = np.r_[-np.ones(n), np.full(m, 1e-4)]
    s = milp(cost, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=np.ones(n + m), bounds=Bounds(0, 1), options={"time_limit": seconds})
    if s.x is None: return None, None, {}, False
    ch = {X[i][0]: X[i][1] for i in range(n) if s.x[i] > .5}; return len(ch), len(set().union(*ch.values())) if ch else 0, ch, s.status == 0
def table(lists, ks=(5, 10, 15, 20, 30, 40, 60, 80, 120), **kw):
    n, m, ch, ok = best(lists, None, **kw); out = {"any number": f"{n} tasks with {m}{'' if ok else ' (not proven best)'}"}
    for k in ks:
        if n and k < m: a, b, _, ok = best(lists, k, **kw); out[k] = f"{a}{'' if ok else '+'}"
    return out, ch
