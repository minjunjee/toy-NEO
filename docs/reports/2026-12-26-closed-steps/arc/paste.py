"""Things that are put on free ground of the picture AND of the answer and stay unmarked (training of step 2 only): a twin of a marked thing, and a thing of another task's picture."""
import numpy as np
from rule import things
def grown(u): p = np.pad(u, 1); return np.logical_or.reduce([np.roll(np.roll(p, a, 0), b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1)])
def put(u, col, free, r, tries=24):
    """a thing (small mask, small colours) at a random place where it and the cells round it are free. -> (r, c) or None"""
    (h, w), (H, W) = u.shape, free.shape
    if h > H or w > W: return None
    f = np.pad(free, 1, constant_values=True); g = grown(u)
    for _ in range(tries):
        i, j = r.randrange(H - h + 1), r.randrange(W - w + 1)
        if f[i:i + h + 2, j:j + w + 2][g].all(): return i, j
def cut(x, lab, i): a, b = np.nonzero(lab == i); s = np.s_[a.min():a.max() + 1, b.min():b.max() + 1]; return (lab == i)[s], x[s]
def edited(x, y, m, other, r, twin=.85, foreign=.5):
    """-> picture, answer, where something was put"""
    x2, y2, U = x.copy(), y.copy(), np.zeros(x.shape, bool); b = np.bincount(x.ravel(), minlength=10).argmax(); free = (x == b) & (y == b); lab, n = things(x, b); jobs = []
    if n and m.any() and r.random() < twin: jobs.append(cut(x, lab, int(r.choice(np.unique(lab[m]).tolist()))))
    if r.random() < foreign:
        b2 = np.bincount(other.ravel(), minlength=10).argmax(); l2, n2 = things(other, b2)
        if n2: jobs.append(cut(other, l2, r.randrange(n2) + 1))
    for u, c in jobs:
        if u.sum() > .4 * x.size or (c[u] == b).any(): continue
        at = put(u, c, free, r)
        if at is None: continue
        s = np.s_[at[0]:at[0] + u.shape[0], at[1]:at[1] + u.shape[1]]; x2[s][u] = c[u]; y2[s][u] = c[u]; U[s] |= u; free = free & ~U
    return x2, y2, U
