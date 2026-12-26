"""What changed, read from a pair by one fixed rule, for ARC grids (numpy). The same for every task: no name, no hand-made program.
Things: cells of one colour that touch by a side, the commonest colour of the input is the ground. Marked: the things that hold a changed cell; if only ground changed, the touching things of the
colour that came in, or else the things that changed cells touch most. None where the two grids differ in size."""
import numpy as np

def around(a, f):
    """f (minimum or maximum) over the 3 x 3 cells around each cell"""
    p = np.pad(a, 1, mode="edge"); h, w = a.shape
    return f.reduce([p[i:i + h, j:j + w] for i in range(3) for j in range(3)])

def things(x, ground):
    lab = np.arange(1, x.size + 1).reshape(x.shape); lab[x == ground] = 0; big = x.size + 9; h, w = x.shape; X = np.pad(x, 1, constant_values=-1); nb = [(1, 1), (0, 1), (2, 1), (1, 0), (1, 2)]
    same = [X[i:i + h, j:j + w] == x for i, j in nb]
    while True:
        P = np.pad(lab, 1, constant_values=big); new = np.minimum.reduce([np.where(s, P[i:i + h, j:j + w], big) for s, (i, j) in zip(same, nb)]); new[x == ground] = 0
        if (new == lab).all(): break
        lab = new
    u = np.unique(lab[lab > 0]); out = np.zeros_like(lab); out[lab > 0] = np.searchsorted(u, lab[lab > 0]) + 1
    return out, len(u)

def changed(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape: return None
    ground = np.bincount(x.ravel(), minlength=10).argmax(); lab, n = things(x, ground); ch = x != y; fig = lab > 0
    if not n: return np.zeros(x.shape, bool)
    if (ch & fig).any(): keep = np.unique(lab[ch & fig])
    else:
        near = around(ch.astype(int), np.maximum) > 0; size = np.bincount(lab.ravel(), minlength=n + 1)[1:]; share = np.bincount(lab.ravel(), near.ravel().astype(float), minlength=n + 1)[1:] / size
        colour = np.array([x[lab == i][0] for i in range(1, n + 1)]); new = np.unique(y[ch & ~fig]); alike = (share > 0) & np.isin(colour, new)
        take = alike if alike.any() else (share > 0) & (share >= 0.75 * max(share.max(), 1e-9)); keep = np.flatnonzero(take) + 1
    return np.isin(lab, keep) & fig
