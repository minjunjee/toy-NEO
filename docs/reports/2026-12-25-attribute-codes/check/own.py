"""The world written again from its description, with sets of cells, without world.py. Used to make new questions and to look for held out rules in the training files."""
import random
N = 10
DIRS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1), "ul": (-1, -1), "ur": (-1, 1), "dl": (1, -1), "dr": (1, 1)}

def near(cells):
    return {(r + a, c + b) for r, c in cells for a in (-1, 0, 1) for b in (-1, 0, 1)}

def shape(rnd, size):
    """a 4-connected set of `size` cells that fits in 3x3"""
    while True:
        cells = {(0, 0)}
        while len(cells) < size:
            r, c = rnd.choice(sorted(cells)); a, b = rnd.choice(list(DIRS.values())[:4]); cells.add((r + a, c + b))
        rs, cs = [r for r, _ in cells], [c for _, c in cells]
        if max(rs) - min(rs) < 3 and max(cs) - min(cs) < 3:
            return {(r - min(rs), c - min(cs)) for r, c in cells}

def scene(rnd, plant=None):
    """3 or 4 objects (cells, colour) that never touch. plant: ("colour", c) or ("size", k) makes one or two objects have it and the others not."""
    n = rnd.choice((3, 4)); chosen = set(rnd.sample(range(n), rnd.choice((1, 2)))) if plant else set()
    out, taken = [], set()
    for i in range(n):
        size, colour = rnd.randint(2, 6), rnd.randint(1, 9)
        if plant and plant[0] == "size": size = plant[1] if i in chosen else rnd.choice([k for k in range(2, 7) if k != plant[1]])
        if plant and plant[0] == "colour": colour = plant[1] if i in chosen else rnd.choice([k for k in range(1, 10) if k != plant[1]])
        for _ in range(20):
            s = shape(rnd, size); h, w = 1 + max(r for r, _ in s), 1 + max(c for _, c in s)
            a, b = rnd.randint(0, N - h), rnd.randint(0, N - w); s = frozenset((r + a, c + b) for r, c in s)
            if not s & taken:
                taken |= near(s); out.append((s, colour)); break
        else: return None
    return out

def box(s):
    rs, cs = [r for r, _ in s], [c for _, c in s]
    return min(rs), max(rs), min(cs), max(cs)

def new_cells(what, s, colour):
    """what = (act, value) -> dict cell -> colour of the object afterwards, or None if it cannot (leaves the grid, nothing changes)"""
    act, v = what; t, b, l, r = box(s); h, w = b - t + 1, r - l + 1
    if act == "paint": return None if v == colour else {p: v for p in s}
    if act == "border":
        ring = near(s) - s
        return None if v == colour or any(not (0 <= a < N and 0 <= c < N) for a, c in ring) else {**{p: colour for p in s}, **{p: v for p in ring}}
    if act == "erase": return {}
    if act == "knight": d = v; made = {(a + d[0], c + d[1]) for a, c in s}
    elif act.startswith("move"): d = DIRS[v]; k = int(act[4:]); made = {(a + k * d[0], c + k * d[1]) for a, c in s}
    elif act in ("slide", "extend", "copy", "keep"):
        d = DIRS[v]
        if act == "slide":
            made = set(s)
            while True:
                on = {(a + d[0], c + d[1]) for a, c in made}
                if any(not (0 <= a < N and 0 <= c < N) for a, c in on): break
                made = on
        elif act == "extend": made = set(s) | {(a + d[0], c + d[1]) for a, c in s}
        elif act == "copy": made = set(s) | {(a + h * d[0], c + w * d[1]) for a, c in s}
        else:
            far = max(a * d[0] + c * d[1] for a, c in s); made = {(a, c) for a, c in s if a * d[0] + c * d[1] == far}
    elif act == "fill": made = {(a, c) for a in range(t, b + 1) for c in range(l, r + 1)}
    else:                                                                   # flips and turns inside the box's corner
        f = {"flip_lr": lambda a, c: (a, w - 1 - c), "flip_ud": lambda a, c: (h - 1 - a, c), "transpose": lambda a, c: (c, a), "antitranspose": lambda a, c: (w - 1 - c, h - 1 - a),
             ("turn", "right"): lambda a, c: (c, h - 1 - a), ("turn", "down"): lambda a, c: (h - 1 - a, w - 1 - c), ("turn", "left"): lambda a, c: (w - 1 - c, a)}[what if act == "turn" else act]
        made = {(t + x, l + y) for x, y in (f(a - t, c - l) for a, c in s)}
    if any(not (0 <= a < N and 0 <= c < N) for a, c in made) or made == set(s): return None
    if not near(made ^ set(s)) & set(s): return None
    return {p: colour for p in made}

def grid(objects):
    g = [0] * (N * N)
    for s, colour in objects:
        for r, c in s: g[r * N + c] = colour
    return bytes(g)

def output(what, objects, picked):
    """whole output grid, or None if some picked object cannot, or results would touch another object"""
    made = []
    for i in picked:
        m = new_cells(what, objects[i][0], objects[i][1])
        if m is None: return None
        made.append((i, m))
    for i, m in made:
        close = near(set(m))
        for j, (s, _) in enumerate(objects):
            if j != i and close & s: return None
        for j, m2 in made:
            if j != i and close & set(m2): return None
    g = [0] * (N * N)
    for i, (s, colour) in enumerate(objects):
        if i not in picked:
            for r, c in s: g[r * N + c] = colour
    for _, m in made:
        for (r, c), colour in m.items(): g[r * N + c] = colour
    return bytes(g)

def pick(where, objects):
    n = len(objects); c = [o[1] for o in objects]; s = [len(o[0]) for o in objects]; b = [box(o[0]) for o in objects]
    edge = [min(x[0], x[2]) == 0 or max(x[1], x[3]) == N - 1 for x in b]
    def one(v, best):
        got = [i for i in range(n) if v[i] == best]; return tuple(got) if len(got) == 1 else None
    if where == "all": return tuple(range(n))
    if where == "odd_colour":
        got = [i for i in range(n) if c.count(c[i]) == 1]; return tuple(got) if len(got) == 1 and len(set(c)) == 2 else None
    single = {"largest": (s, max), "smallest": (s, min), "topmost": ([x[0] for x in b], min), "bottommost": ([x[1] for x in b], max), "leftmost": ([x[2] for x in b], min), "rightmost": ([x[3] for x in b], max),
              "widest": ([x[3] - x[2] for x in b], max), "tallest": ([x[1] - x[0] for x in b], max)}
    if where in single: v, f = single[where]; return one(v, f(v))
    if where.startswith("colour_"): got = tuple(i for i in range(n) if c[i] == int(where[7:]))
    elif where.startswith("cells_"): got = tuple(i for i in range(n) if s[i] == int(where[6:]))
    else: got = tuple(i for i in range(n) if edge[i] == (where == "on_border"))
    return got if 0 < len(got) < n else None

def plant(where):
    return ("colour", int(where[7:])) if where.startswith("colour_") else ("size", int(where[6:])) if where.startswith("cells_") else None

def parse(n):
    """world.py's name of a what -> (act, value)"""
    k, *r = n.split("_")
    if k == "recolour": return "paint", int(r[0])
    if k == "outline": return "border", int(r[0])
    if k == "move":
        a, b = int(r[0]), int(r[1])
        if a and b and abs(a) != abs(b): return "knight", (a, b)
        m = max(abs(a), abs(b)); return f"move{m}", next(d for d, v in DIRS.items() if v == (a // m, b // m))
    if k in ("slide", "extend", "copy", "keep"): return k, {"top": "up", "bottom": "down"}.get(r[0], r[0])
    if k in ("rot90", "rot180", "rot270"): return "turn", {"rot90": "right", "rot180": "down", "rot270": "left"}[k]
    return ("fill", None) if n == "fill_box" else (n, None)

def objects_of(g):
    """grid (100 numbers) -> objects, by joining cells that touch"""
    left, out = {(i // N, i % N) for i in range(N * N) if g[i]}, []
    while left:
        seen, todo = set(), [next(iter(left))]
        while todo:
            p = todo.pop()
            if p in seen: continue
            seen.add(p); todo += [q for q in near({p}) if q in left and q not in seen]
        left -= seen; r, c = next(iter(seen)); out.append((frozenset(seen), int(g[r * N + c])))
    return out
