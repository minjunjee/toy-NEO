"""The 27 practised kinds and the 5 held out, written again from their plain descriptions with other algorithms (plain Python, cell by cell). Nothing of the tree is imported.
fits(kind number, pairs) -> the parameters with which ONE operation of that kind makes every output of its input."""
import itertools
N4, N8 = ((1, 0), (-1, 0), (0, 1), (0, -1)), tuple((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)


def bg_of(g):
    n = [sum(r.count(c) for r in g) for c in range(10)]; top = [c for c in range(10) if n[c] == max(n)]; return top[0] if len(top) == 1 else None


def size(g): return len(g), len(g[0])
def cells(g): return [(r, c) for r in range(len(g)) for c in range(len(g[0]))]
def painted(g, at, colour):
    out = [list(r) for r in g]
    for r, c in at: out[r][c] = colour(r, c) if callable(colour) else colour
    return out


def reach(start, free, near):
    seen, todo = set(start), list(start)
    while todo:
        r, c = todo.pop()
        for a, b in near:
            if (r + a, c + b) in free and (r + a, c + b) not in seen: seen.add((r + a, c + b)); todo.append((r + a, c + b))
    return seen


def things(g, bg, near, one_colour):
    left, out = {p for p in cells(g) if g[p[0]][p[1]] != bg}, []
    while left:
        p = min(left); c = g[p[0]][p[1]]; t = reach([p], {q for q in left if not one_colour or g[q[0]][q[1]] == c}, near); out.append(t); left -= t
    return out


def box(t): rs, cs = [r for r, _ in t], [c for _, c in t]; return min(rs), max(rs), min(cs), max(cs)
def cut(g, b): return [r[b[2]:b[3] + 1] for r in g[b[0]:b[1] + 1]]


def shut_in(t):
    """Cells of the box of t that cannot walk out of the box past t."""
    a, b, c, d = box(t); free = {(r, k) for r in range(a - 1, b + 2) for k in range(c - 1, d + 2)} - set(t); return free - reach([(a - 1, c - 1)], free, N4)


def rot(g): return [list(r) for r in zip(*g[::-1])]                       # a quarter turn to the right
def mirror(g): return [r[::-1] for r in g]
def turned(g, t):
    for _ in range(t % 4): g = rot(g)
    return mirror(g) if t >= 4 else [list(r) for r in g]
QUARTER, HALF, FLIP, DIAGONAL = (1, 3), (2,), (4, 6), (5, 7)             # as `turned` numbers them


def beside(a, b): return [x + y for x, y in zip(a, b)]


def panels(g, bg):
    """The panels between one-coloured full lines of the colour with the most lines, the background only if no other colour has any; None if they differ in size."""
    h, w = size(g); lines = {}
    for c in range(10):
        r, k = [i for i in range(h) if set(g[i]) == {c}], [j for j in range(w) if {x[j] for x in g} == {c}]
        if r or k: lines[c] = (r, k)
    lines = {c: v for c, v in lines.items() if c != bg} or lines
    if not lines: return None
    most = max(len(r) + len(k) for r, k in lines.values()); r, k = next(v for v in lines.values() if len(v[0]) + len(v[1]) == most)
    runs = lambda at, n: [(a, b) for a, b in zip([-1, *at], [*at, n]) if b - a > 1]  # noqa: E731
    R, K = runs(r, h), runs(k, w); ps = [[[x[c + 1:d] for x in g[a + 1:b]] for c, d in K] for a, b in R]
    return ps if len(R) * len(K) > 1 and len({size(p) for row in ps for p in row}) == 1 else None


def made(k, g, colours):
    """{parameters: grid} of kind k on g."""
    bg, (h, w), P = bg_of(g), size(g), range(10); fig = {(r, c) for r, c in cells(g) if g[r][c] != bg}; every = set(cells(g)); of = lambda c: {(a, b) for a, b in cells(g) if g[a][b] == c}  # noqa: E731
    ring = lambda t, near: {(r + a, c + b) for r, c in t for a, b in near} & every - t  # noqa: E731
    def paint(at): return {(c,): painted(g, at, c) for c in colours}
    def paint_by_colour(at): return {(a, c): painted(g, at(of(a)), c) for a in P if of(a) for c in colours}
    def lines_between(own):
        # reading order of the colours decides where two lines cross; the later colour of the smaller number stays: only asked where that does not matter
        at = {}
        for c in sorted({g[r][k] for r, k in fig}):
            for r, k in every - fig:
                row, col = [j for j in range(w) if g[r][j] == c], [i for i in range(h) if g[i][k] == c]
                if row and min(row) < k < max(row) or col and min(col) < r < max(col): at.setdefault((r, k), set()).add(c)
        return at
    if k == 0: return {(): cut(g, box(fig))} if fig else {}
    if k == 1: return paint(shut_in(fig) - fig if fig else set())
    if k == 2: return paint(fig)
    if k == 3: rows = [r for i, r in enumerate(g) if i == 0 or r != g[i - 1]]; tr = [list(c) for c in zip(*g)]; keep = [j for j in range(w) if j == 0 or tr[j] != tr[j - 1]]; return {(): [[r[j] for j in keep] for r in rows]}
    if k == 4: return paint_by_colour(lambda t: ring(t, N4))
    if k == 5: return paint_by_colour(lambda t: t)
    if k == 6: return paint(set(lines_between(False)))
    if k == 7: return paint(ring(fig, N8))
    if k == 8:
        solid = {(r + a, c + b) for r in range(h - 1) for c in range(w - 1) if g[r][c] != bg and len({g[r + a][c + b] for a in (0, 1) for b in (0, 1)}) == 1 for a in (0, 1) for b in (0, 1)}
        return paint(fig - solid)
    if k in (9, 10):
        n = 2 if k == 10 else len({g[r][c] for r, c in fig}); return {(): [[x for x in r for _ in range(n)] for r in g for _ in range(n)]} if n > 1 else {}
    if k == 11: return {"up": g[:h // 2], "down": g[h - h // 2:], "left": [r[:w // 2] for r in g], "right": [r[w - w // 2:] for r in g]}
    if k == 12:                                            # a grid and its three turned copies around the middle, the pinwheel in each of its forms
        if h != w: return {}
        out = {}
        for s in range(8):
            q = turned(g, s)
            for way in (1, 3):
                a, b, c, d = g, turned(g, way), turned(g, 2), turned(g, (3 * way) % 4)       # corners in the order upper left, upper right, lower right, lower left, starting anywhere
                for f in range(4): v = [(a, b, c, d)[(i - f) % 4] for i in range(4)]; out[way, f] = beside(v[0], v[1]) + beside(v[3], v[2])
        return out
    if k == 13:
        out = {}
        for d in N4: z = painted(g, fig, bg); out[d] = painted(z, {(r + d[0], c + d[1]) for r, c in fig} & every, lambda r, c, d=d: g[r - d[0]][c - d[1]])
        return out
    if k == 14: return paint_by_colour(lambda t: ring(t, N8))
    if k == 15: at = lines_between(True); return {(): painted(g, at, lambda r, c: min(at[r, c]))} if all(len(v) == 1 for v in at.values()) else {(): None}
    if k == 16:
        at = set()
        for t in things(g, bg, N8, False): a, b, c, d = box(t); at |= {(r, k) for r in range(a, b + 1) for k in range(c, d + 1)} - t
        return paint(at)
    if k == 17: return paint(set().union(*[t for t in things(g, bg, N4, True) if len(t) >= 4 and shut_in(t)], set()))
    if k == 18:
        ps = panels(g, bg)
        if ps is None: return {}
        n = [[sum(x != bg for r in p for x in r) for p in row] for row in ps]; m = max(map(max, n)); common = lambda p: {c for c in P if c != bg and (k := sum(r.count(c) for r in p)) and k == max(sum(r.count(d) for r in p) for d in P if d != bg)}  # noqa: E731
        if m and any(a == m and len(common(p)) != 1 for row, ns in zip(ps, n) for p, a in zip(row, ns)): return {(): None}
        return {(): [[min(common(p)) if a == m and m else bg for p, a in zip(row, ns)] for row, ns in zip(ps, n)]}
    if k == 19: return {"across": beside(g, g), "down": g + g}
    if k == 20: return {(): beside(g, g) + beside(g, g)}
    if k == 21:
        n = {c: len(of(c)) for c in P if c != bg and of(c)}; top = [c for c in n if n[c] == max(n.values())]
        if len(top) != 1: return {}
        return {(): [[g[r % h][c % w] if g[r // h][c // w] == top[0] else bg for c in range(w * w)] for r in range(h * h)]}
    if k in (22, 23, 24, 25): return {t: turned(g, t) for t in (QUARTER, HALF, FLIP, DIAGONAL)[k - 22]}
    if k == 26: return {(a, b): [[{a: b, b: a}.get(x, x) for x in r] for r in g] for a, b in itertools.combinations(P, 2)}
    # held out: 27 the mirrored copy beside it, 28 the largest thing cut out alone, 29 inside of every thing's box painted, 30 four mirrored copies, 31 panels laid on top of each other
    if k == 27: return {"right": beside(g, mirror(g)), "left": beside(mirror(g), g), "down": g + g[::-1], "up": g[::-1] + g}
    if k == 28:
        ts = things(g, bg, N4, True); m = [t for t in ts if len(t) == max(map(len, ts))]
        return {(): cut(painted(g, every - m[0], bg), box(m[0]))} if len(ts) > 1 and len(m) == 1 else {}
    if k == 29:
        at = set()
        for t in things(g, bg, N8, True): a, b, c, d = box(t); at |= {(r, k) for r in range(a + 1, b) for k in range(c + 1, d)}
        return paint(at)
    if k == 30:
        out = {}
        for a in (g, mirror(g), g[::-1], mirror(g)[::-1]): q = beside(a, mirror(a)); out[str(a)] = q + q[::-1]
        return out
    if k == 31:
        ps = panels(g, bg)
        if ps is None: return {}
        flat = [p for row in ps for p in row]; out = {}
        for name, order in (("first", flat), ("last", flat[::-1])): out[name] = [[next((p[r][c] for p in order if p[r][c] != bg), bg) for c in range(len(flat[0][0]))] for r in range(len(flat[0]))]
        return out


def fits(k, pairs):
    """With which parameters does one operation of kind k make all outputs? For kinds that paint, only the colours the outputs hold are tried."""
    left = None
    for x, y in pairs:
        if bg_of(x) is None: return set()
        got = {p for p, z in made(k, x, sorted({c for r in y for c in r})).items() if z == y}
        left = got if left is None else left & got
        if not left: return set()
    return left
