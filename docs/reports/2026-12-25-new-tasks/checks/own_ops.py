"""The judge's own versions of practised operations, written from their names and plain numpy; compared with the project's in own_ops_check.py."""
import numpy as np
from collections import deque
def ground(g):
    n = np.bincount(g.ravel(), minlength=10); return None if (n == n.max()).sum() != 1 or n.max() == n.sum() else int(n.argmax())
def around(m, eight):
    h, w = m.shape; o = np.zeros_like(m)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if (dy or dx) and (eight or not (dy and dx)):
                a = np.zeros_like(m); a[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = m[max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]; o |= a
    return o & ~m
def crop(g):
    b = ground(g); r, c = np.where(g != b); return g[r.min():r.max() + 1, c.min():c.max() + 1]
def fill_holes(g, k):
    b = ground(g); h, w = g.shape; seen = np.zeros((h, w), bool); q = deque()
    for r in range(h):
        for c in range(w):
            if (r in (0, h - 1) or c in (0, w - 1)) and g[r, c] == b and not seen[r, c]: seen[r, c] = True; q.append((r, c))
    while q:
        r, c = q.popleft()
        for y, x in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= y < h and 0 <= x < w and g[y, x] == b and not seen[y, x]: seen[y, x] = True; q.append((y, x))
    o = g.copy(); o[(g == b) & ~seen] = k; return o
def paint_all(g, k): o = g.copy(); o[g != ground(g)] = k; return o
def drop_repeats(g):
    rows = [0] + [i for i in range(1, len(g)) if (g[i] != g[i - 1]).any()]; g = g[rows]; cols = [0] + [j for j in range(1, g.shape[1]) if (g[:, j] != g[:, j - 1]).any()]; return g[:, cols]
def ring_of_colour(g, a, k, eight): m = g == a; o = g.copy(); o[around(m, eight)] = k; return o
def ring(g, k): m = g != ground(g); o = g.copy(); o[around(m, True)] = k; return o
def recolour(g, a, k): o = g.copy(); o[g == a] = k; return o
def enlarge2(g): return np.kron(g, np.ones((2, 2), g.dtype))
def move(g, d):
    b = ground(g); o = np.full_like(g, b); dy, dx = dict(u=(-1, 0), d=(1, 0), l=(0, -1), r=(0, 1))[d]; h, w = g.shape
    for r, c in zip(*np.where(g != b)):
        if 0 <= r + dy < h and 0 <= c + dx < w: o[r + dy, c + dx] = g[r, c]
    return o
def between(g, k):
    """ground cells that have the figure on both sides in their row, or above and below in their column"""
    b = ground(g); m = g != b; o = g.copy()
    for r in range(g.shape[0]):
        for c in range(g.shape[1]):
            if not m[r, c] and ((m[r, :c].any() and m[r, c + 1:].any()) or (m[:r, c].any() and m[r + 1:, c].any())): o[r, c] = k
    return o
def twice(g, how): return np.concatenate([g, g], 1) if how == "side" else np.concatenate([g, g], 0) if how == "below" else np.concatenate([np.concatenate([g, g], 1)] * 2, 0)
def quarters(g): return None
def turned(g, t): return np.rot90(g, t) if t < 4 else np.rot90(g[:, ::-1], t - 4)
