"""Own reading of the world's rules, from the pictures alone (things are found again as touching cells of one colour). Nothing of world/ is used but its random scenes."""
import numpy as np
S = 10; OUT = 10
W = ["every thing", "the largest", "the smallest", "those with a hole", "those without a hole", "those touching the border", "those not touching the border", "the most frequent shape", "the shape that occurs once",
     "the most frequent colour", "the colour that occurs once", "the solid rectangles", "the topmost", "the rightmost", "those of colour 1", "those of colour 2", "those of colour 3", "those of colour 4"]


def things(g):
    """-> side of the grid, list of cell sets with their colour"""
    n = int((g[0] != OUT).sum()); left = {(r, c) for r in range(n) for c in range(n) if g[r, c]}; out = []
    while left:
        first = min(left); col = g[first]; grp, todo = {first}, [first]
        while todo:
            r, c = todo.pop()
            for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if q in left and q not in grp and g[q] == col: grp.add(q); todo.append(q)
        left -= grp; out.append((frozenset(grp), int(col)))
    return n, out


def about(n, t):
    cells, col = t; rs = [r for r, _ in cells]; cs = [c for _, c in cells]; r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
    outside = {(r, c) for r in range(r0 - 1, r1 + 2) for c in range(c0 - 1, c1 + 2)} - cells; reach, todo = {(r0 - 1, c0 - 1)}, [(r0 - 1, c0 - 1)]
    while todo:
        r, c = todo.pop()
        for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if q in outside and q not in reach: reach.add(q); todo.append(q)
    return dict(n=len(cells), hole=len(reach) < len(outside), edge=min(r0, c0) == 0 or max(r1, c1) == n - 1, col=col, shape=frozenset((r - r0, c - c0) for r, c in cells), box=(r0, r1, c0, c1), full=len(cells) == (r1 - r0 + 1) * (c1 - c0 + 1))


def chosen(n, th):
    """word -> set of numbers of things, or None if the word has no meaning on this grid (nothing, everything or a tie)"""
    a = [about(n, t) for t in th]; k = len(a); ids = range(k); res = {}
    ok = lambda s: frozenset(s) if 0 < len(s) < k else None
    def extreme(v): b = [i for i in ids if v[i] == max(v)]; return ok(b) if len(b) == 1 else None
    def often(v):
        c = [v.count(x) for x in v]; top = {x for x, m in zip(v, c) if m == max(c)}; return ok([i for i in ids if v[i] in top]) if max(c) > 1 and len(top) == 1 else None
    def single(v): s = [i for i in ids if v.count(v[i]) == 1]; return ok(s) if len(s) == 1 and k > 2 else None
    shapes, cols = [x["shape"] for x in a], [x["col"] for x in a]
    sel = [frozenset(ids), extreme([x["n"] for x in a]), extreme([-x["n"] for x in a]), ok([i for i in ids if a[i]["hole"]]), ok([i for i in ids if not a[i]["hole"]]), ok([i for i in ids if a[i]["edge"]]), ok([i for i in ids if not a[i]["edge"]]),
           often(shapes), single(shapes), often(cols), single(cols), ok([i for i in ids if a[i]["full"] and a[i]["n"] > 1]), extreme([-x["box"][0] for x in a]), extreme([x["box"][3] for x in a])] + [ok([i for i in ids if cols[i] == c]) for c in (1, 2, 3, 4)]
    return dict(zip(W, sel)), a


GO = dict(up=(-1, 0), down=(1, 0), left=(0, -1), right=(0, 1))


def do(g, n, th, a, sel, name):
    x = g.copy(); p = name.split(); inside = lambda r, c: 0 <= r < n and 0 <= c < n
    if p[0] == "paint":
        for i in sel:
            for q in th[i][0]: x[q] = int(p[1])
    elif name == "erase" or p[0] == "keep":
        for i in range(len(th)):
            if (i in sel) == (name == "erase"):
                for q in th[i][0]: x[q] = 0
    elif p[0] == "fill":
        for i in sel:
            r0, r1, c0, c1 = a[i]["box"]
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    if x[r, c] == 0: x[r, c] = int(p[2])
    elif p[0] == "frame":
        for i in sel:
            r0, r1, c0, c1 = a[i]["box"]
            for r in range(r0 - 1, r1 + 2):
                for c in range(c0 - 1, c1 + 2):
                    if (r < r0 or r > r1 or c < c0 or c > c1) and inside(r, c) and x[r, c] == 0: x[r, c] = int(p[1])
    elif p[0] == "extend":
        dr, dc = GO[p[1]]
        for i in sel:
            for r, c in th[i][0]:
                r, c = r + dr, c + dc
                while inside(r, c) and g[r, c] == 0: x[r, c] = th[i][1]; r, c = r + dr, c + dc
    elif p[0] == "slide":
        dr, dc = GO[p[1]]; lead = lambda i: max(r * dr + c * dc for r, c in th[i][0]) if dr + dc < 0 else max(r * dr + c * dc for r, c in th[i][0])
        for i in sorted(sel, key=lambda i: (-lead(i), i)):
            cur = set(th[i][0]); free = lambda q: inside(*q) and (q in cur or x[q] == 0)
            while all(free((r + dr, c + dc)) for r, c in cur):
                for q in cur: x[q] = 0
                cur = {(r + dr, c + dc) for r, c in cur}
                for q in cur: x[q] = th[i][1]
    elif p[0] == "mirror":
        for i in sel:
            new = [(r, n - 1 - c) for r, c in th[i][0]]; free = [q for q in new if x[q] == 0]
            for q in free: x[q] = th[i][1]
    return x
