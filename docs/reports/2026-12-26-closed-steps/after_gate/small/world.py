"""The small world: grids of 8x8 to 10x10 with several things on them, rules "which things" x "what is done", and private rules.

    python -B world.py            writes data/world.npz (tasks) and data/rules.json, prints counts and example grids

Grids are stored on a 10x10 canvas; cells outside an 8x8 or 9x9 grid hold PAD (10). Background is 0, colours 1 to 9.
Nothing about rules, chosen cells or steps is used in training: rules.json and the arrays *_rule, *_sel are read by the measurements only.
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N, PAD = 10, 10
PAIRS = 5                                  # pairs in a task; three are shown, another one is asked
D8 = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
D4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]

WHICH = ["every thing", "the largest", "the smallest", "those with a hole", "those without a hole", "those touching the border",
         "those not touching the border", "the most frequent shape", "the shape that occurs once", "the most frequent colour",
         "the colour that occurs once", "the solid rectangles", "the topmost", "the rightmost"] + [f"those of colour {c}" for c in (1, 2, 3, 4)]
DO = [f"paint {c}" for c in (1, 2, 3, 6, 8)] + ["erase", "keep only"] + [f"slide {d}" for d in ("up", "down", "left", "right")] \
    + [f"frame {c}" for c in (2, 4, 7)] + [f"fill box {c}" for c in (1, 5, 8)] + [f"extend {d}" for d in ("up", "down", "left", "right")] + ["mirror copy"]
KIND = [d.split(" ")[0] for d in DO]
KINDS = sorted(set(KIND), key=KIND.index)
DIR = dict(up=0, down=1, left=2, right=3)


def has_hole(m):
    h, w = m.shape
    out = np.zeros((h + 2, w + 2), bool); stack = [(0, 0)]; out[0, 0] = True
    big = np.zeros((h + 2, w + 2), bool); big[1:-1, 1:-1] = m
    while stack:
        r, c = stack.pop()
        for a, b in D4:
            y, x = r + a, c + b
            if 0 <= y < h + 2 and 0 <= x < w + 2 and not out[y, x] and not big[y, x]:
                out[y, x] = True; stack.append((y, x))
    return bool((~out & ~big).any())


def shape(rng):
    u = rng.random()
    if u < 0.27:                                             # a ring
        h, w = rng.integers(3, 5), rng.integers(3, 5)
        m = np.ones((h, w), bool); m[1:-1, 1:-1] = False
        if h == 4 and w == 4 and rng.random() < .5: m[1, 1] = True
        return m
    if u < 0.52:                                             # a solid rectangle
        while True:
            h, w = rng.integers(1, 4), rng.integers(1, 4)
            if h * w > 1: return np.ones((h, w), bool)
    if u < 0.60: return np.ones((1, 1), bool)
    size = rng.integers(3, 9)                                # a grown shape
    cells = {(0, 0)}
    while len(cells) < size:
        r, c = list(cells)[rng.integers(len(cells))]
        a, b = D4[rng.integers(4)]
        cells.add((r + a, c + b))
        rs = [q[0] for q in cells]; cs = [q[1] for q in cells]
        if max(rs) - min(rs) > 3 or max(cs) - min(cs) > 3: cells.discard((r + a, c + b))
    r0, c0 = min(q[0] for q in cells), min(q[1] for q in cells)
    m = np.zeros((max(q[0] for q in cells) - r0 + 1, max(q[1] for q in cells) - c0 + 1), bool)
    for r, c in cells: m[r - r0, c - c0] = True
    return m


def scene(rng):
    """-> n, list of (mask on the canvas, colour, shape key)"""
    n = int(rng.integers(8, 11))
    want = int(rng.integers(3, 7))
    shapes = [shape(rng) for _ in range(want)]
    u = rng.random()
    if u < 0.35:                                             # one shape several times
        k = rng.integers(2, want + 1)
        for i in range(1, k): shapes[i] = shapes[0]
    elif u < 0.5 and want >= 4:                              # all but one are of two repeated shapes, or one
        for i in range(1, want - 1): shapes[i] = shapes[0]
    pal = rng.permutation(np.arange(1, 10))
    if rng.random() < 0.5: pal = np.concatenate((rng.permutation(np.arange(1, 5)), pal))
    u = rng.random()
    if u < 0.3: cols = [int(pal[i]) for i in range(want)]
    elif u < 0.6: cols = [int(pal[0])] * (want - 1) + [int(pal[1])]
    else:
        few = pal[:rng.integers(2, 4)]
        cols = [int(few[rng.integers(len(few))]) for _ in range(want)]
    cols = list(rng.permutation(cols))
    busy = np.zeros((N + 2, N + 2), bool)
    things = []
    for i in rng.permutation(want):
        m = shapes[i]; h, w = m.shape
        for _ in range(12):
            r, c = rng.integers(0, n - h + 1), rng.integers(0, n - w + 1)
            if not (busy[r:r + h + 2, c:c + w + 2]).any():
                full = np.zeros((N, N), bool); full[r:r + h, c:c + w] = m
                things.append((full, int(cols[i]), m.tobytes() + bytes(m.shape)))
                busy[r + 1:r + h + 1, c + 1:c + w + 1] |= m
                break
        # a gap of one cell also over corners: busy is tested on a window one cell wider on every side
    return n, things


def draw(n, things):
    g = np.full((N, N), PAD, np.uint8); g[:n, :n] = 0
    for m, c, _ in things: g[m] = c
    return g


def features(n, things):
    f = []
    for m, c, key in things:
        rs, cs = np.nonzero(m)
        r0, r1, c0, c1 = rs.min(), rs.max(), cs.min(), cs.max()
        box = m[r0:r1 + 1, c0:c1 + 1]
        f.append(dict(size=len(rs), hole=has_hole(box), border=r0 == 0 or c0 == 0 or r1 == n - 1 or c1 == n - 1, colour=c, key=key,
                      rect=len(rs) == box.size and len(rs) > 1, top=r0, right=c1, box=(r0, r1, c0, c1)))
    return f


def choices(f):
    """For every value of WHICH the tuple of chosen things, or None where the word means nothing on this grid."""
    k = len(f); out = []
    def some(t): t = [bool(v) for v in t]; return tuple(t) if 0 < sum(t) < k else None
    def one(vals, best):
        b = best(vals); return some([v == b for v in vals]) if vals.count(b) == 1 else None
    out.append((True,) * k)
    out.append(one([t["size"] for t in f], max)); out.append(one([t["size"] for t in f], min))
    out.append(some([t["hole"] for t in f])); out.append(some([not t["hole"] for t in f]))
    out.append(some([t["border"] for t in f])); out.append(some([not t["border"] for t in f]))
    for name in ("key", "colour"):
        vals = [t[name] for t in f]; cnt = [vals.count(v) for v in vals]; m = max(cnt)
        out.append(some([c == m for c in cnt]) if m >= 2 and len({v for v, c in zip(vals, cnt) if c == m}) == 1 else None)
        out.append(some([c == 1 for c in cnt]) if cnt.count(1) == 1 and k >= 3 else None)
    out.append(some([t["rect"] for t in f]))
    out.append(one([t["top"] for t in f], min)); out.append(one([t["right"] for t in f], max))
    for c in (1, 2, 3, 4): out.append(some([t["colour"] == c for t in f]))
    return out


def act(n, things, f, sel, d):
    """Carry out DO[d] on the chosen things -> grid."""
    name = DO[d].split(" "); kind = name[0]; g = draw(n, things)
    ch = [i for i, s in enumerate(sel) if s]
    if kind == "paint":
        for i in ch: g[things[i][0]] = int(name[1])
    elif kind == "erase":
        for i in ch: g[things[i][0]] = 0
    elif kind == "keep":
        for i, s in enumerate(sel):
            if not s: g[things[i][0]] = 0
    elif kind in ("frame", "fill"):
        c = int(name[-1])
        for i in ch:
            r0, r1, c0, c1 = f[i]["box"]
            if kind == "fill": area = g[r0:r1 + 1, c0:c1 + 1]; area[area == 0] = c
            else:
                for r in range(r0 - 1, r1 + 2):
                    for q in range(c0 - 1, c1 + 2):
                        if (r in (r0 - 1, r1 + 1) or q in (c0 - 1, c1 + 1)) and 0 <= r < n and 0 <= q < n and g[r, q] == 0: g[r, q] = c
    elif kind == "slide":
        a, b = D4[DIR[name[1]]]
        key = {(-1, 0): lambda i: f[i]["box"][0], (1, 0): lambda i: -f[i]["box"][1], (0, -1): lambda i: f[i]["box"][2], (0, 1): lambda i: -f[i]["box"][3]}[(a, b)]
        for i in sorted(ch, key=key):
            rs, cs = np.nonzero(things[i][0]); col = things[i][1]; g[rs, cs] = 0
            while True:
                r2, c2 = rs + a, cs + b
                if r2.min() < 0 or c2.min() < 0 or r2.max() >= n or c2.max() >= n or (g[r2, c2] != 0).any(): break
                rs, cs = r2, c2
            g[rs, cs] = col
    elif kind == "extend":
        a, b = D4[DIR[name[1]]]; base = g.copy()
        for i in ch:
            for r, c in zip(*np.nonzero(things[i][0])):
                r, c = r + a, c + b
                while 0 <= r < n and 0 <= c < n and base[r, c] == 0:
                    g[r, c] = things[i][1]; r, c = r + a, c + b
    elif kind == "mirror":
        for i in ch:
            rs, cs = np.nonzero(things[i][0]); q = n - 1 - cs; free = g[rs, q] == 0
            g[rs[free], q[free]] = things[i][1]
    return g


# ---- private rules: no pair of "which" and "what is done"
TURNS = ["flip left-right", "flip up-down", "turn half", "turn right", "turn left", "transpose", "other transpose"]


def turn(g, n, t):
    x = g[:n, :n]
    y = [x[:, ::-1], x[::-1], x[::-1, ::-1], np.rot90(x, -1), np.rot90(x), x.T, x[::-1, ::-1].T][t]
    out = np.full((N, N), PAD, np.uint8); out[:n, :n] = y
    return out


def private_rules():
    rng = np.random.default_rng(5)
    rules = [("turn", t) for t in range(7)]
    pairs = [(a, b) for a in range(1, 10) for b in range(a + 1, 10)]
    pick = [pairs[i] for i in rng.permutation(len(pairs))[:16]]
    rules += [("swap", a, b) for a, b in pick]
    rules += [("turn+swap", int(rng.integers(7)), a, b) for a, b in [pairs[i] for i in rng.permutation(len(pairs))[:16]]]
    rules += [("edge", c) for c in (1, 3, 5, 7, 9)]                          # the free cells of the outer ring of the grid
    rules += [("shift", k, d) for k in (1, 2) for d in range(4)]             # the whole grid by one or two cells, falling off
    rules += [("ground", c) for c in (4, 6, 9)]                              # the background gets a colour
    rules += [("checks", c) for c in (2, 5, 8)]                              # every second background cell
    rules += [("cycle", int(s)) for s in rng.integers(0, 10 ** 6, 8)]        # colours exchanged after a fixed list of nine
    rules += [("cross", c) for c in (1, 6, 8)] + [("both", t) for t in (0, 1)]    # middle row and column; the grid laid over its flip
    rules += [("half", 0), ("half", 1)]                                      # left or upper half erased
    return rules


def private(g, n, rule):
    k = rule[0]; x = g.copy(); lim = np.zeros((N, N), bool); lim[:n, :n] = True; bg = (x == 0) & lim
    r, c = np.mgrid[:N, :N]
    if k == "turn": return turn(g, n, rule[1])
    if k in ("swap", "turn+swap"):
        a, b = rule[-2:]; y = x.copy(); y[x == a] = b; y[x == b] = a
        if (x == a).any() + (x == b).any() == 0: return x
        return turn(y, n, rule[1]) if k == "turn+swap" else y
    if k == "edge": x[bg & ((r == 0) | (c == 0) | (r == n - 1) | (c == n - 1))] = rule[1]
    if k == "ground": x[bg] = rule[1]
    if k == "checks": x[bg & ((r + c) % 2 == 0)] = rule[1]
    if k == "cross": x[bg & ((r == n // 2) | (c == n // 2))] = rule[1]
    if k == "half": x[lim & ((c if rule[1] == 0 else r) < n // 2)] = 0
    if k == "both": y = turn(g, n, rule[1]); x[bg] = y[bg]
    if k == "cycle":
        table = np.concatenate(([0], np.random.default_rng(rule[1]).permutation(np.arange(1, 10)), [PAD])).astype(np.uint8); x = table[x]
    if k == "shift":
        a, b = D4[rule[2]]; y = np.full((N, N), PAD, np.uint8); y[:n, :n] = 0
        for i in range(n):
            for j in range(n):
                p, q = i + a * rule[1], j + b * rule[1]
                if 0 <= p < n and 0 <= q < n: y[p, q] = g[i, j]
        x = y
    return x


# ---- rules, what is held out, tasks
def valid_rule(w, d):
    if WHICH[w] == "every thing" and KIND[d] in ("erase", "keep"): return False
    if WHICH[w] == "the solid rectangles" and KIND[d] == "fill": return False
    if WHICH[w].startswith("those of colour") and DO[d] == "paint " + WHICH[w][-1]: return False
    return True


def table(seed=1, kinds=3.4, keep=0.55):
    """Which rules are trained. Every "which" meets three or four of the eight kinds of doing, and there about half of the colours or directions, so a part
    has few partners, as in ARC. A cell (which, kind) that is not trained is not trained in any colour or direction. -> trained (which, do), cells"""
    rng = np.random.default_rng(seed); kd = np.array([KINDS.index(k) for k in KIND]); V = np.array([[valid_rule(w, d) for d in range(len(DO))] for w in range(len(WHICH))])
    while True:                                              # the cells
        cell = np.zeros((len(WHICH), len(KINDS)), bool)
        for w in range(len(WHICH)): cell[w, rng.choice(len(KINDS), 3 + int(rng.random() < kinds - 3), replace=False)] = True
        if cell.sum(0).min() >= 5 and all(V[w, kd == k].any() for w, k in zip(*np.nonzero(cell))): break
    while True:                                              # about half of the colours or directions in each
        tr = cell[:, kd] & V & (rng.random(V.shape) < keep)
        for w, k in zip(*np.nonzero(cell)):
            if not tr[w, kd == k].any(): tr[w, rng.choice(np.nonzero((kd == k) & V[w])[0])] = True
        if tr.sum(0).min() >= 3: return tr, cell


def make(args):
    w, d, tasks, seed, pairs = args
    rng = np.random.default_rng(seed); X, Y, S, T = [], [], [], 0
    tries = 0
    while T < tasks:
        x, y, s = [], [], []; rivals = np.zeros(len(WHICH), int); rivald = np.zeros(len(DO), int)
        while len(x) < pairs:
            tries += 1
            n, th = scene(rng)
            if len(th) < 3: continue
            f = features(n, th); ch = choices(f)
            if ch[w] is None: continue
            g, o = draw(n, th), act(n, th, f, ch[w], d)
            if (g == o).all(): continue
            rw = np.array([c == ch[w] for c in ch]); rd = np.array([(act(n, th, f, ch[w], e) == o).all() for e in range(len(DO))])
            rw[w] = rd[d] = False
            if (rivals + rw).max() > 2 or (rivald + rd).max() > 2: continue          # any three pairs of a task leave one "which" and one "do"
            rivals += rw; rivald += rd
            sel = np.zeros((N, N), bool)
            for m, k in zip(th, ch[w]): sel |= m[0] & k
            x.append(g); y.append(o); s.append(sel)
        X.append(x); Y.append(y); S.append(s); T += 1
    return np.array(X, np.uint8), np.array(Y, np.uint8), np.array(S, bool), tries


def make_private(args):
    rule, tasks, seed, pairs = args
    rng = np.random.default_rng(seed); X, Y = [], []
    for _ in range(tasks):
        x, y = [], []
        while len(x) < pairs:
            n, th = scene(rng)
            if len(th) < 3: continue
            g = draw(n, th); o = private(g, n, rule)
            if (g == o).all(): continue
            x.append(g); y.append(o)
        X.append(x); Y.append(y)
    return np.array(X, np.uint8), np.array(Y, np.uint8)


def show(*grids):
    rows = []
    for r in range(N):
        line = []
        for g in grids: line.append(" ".join("." if v == 0 else " " if v == PAD else str(v) for v in g[r]))
        rows.append("   ".join(line))
    return "\n".join(r for r in rows if r.strip())


def main():
    per, new = int(os.environ.get("PER", 200)), 12
    t0 = time.time(); trained_table, cell = table(); rng = np.random.default_rng(3); rules, jobs = [], []
    for w in range(len(WHICH)):
        for d in range(len(DO)):
            tr, new_cell = bool(trained_table[w, d]), not cell[w, KINDS.index(KIND[d])]
            if valid_rule(w, d) and (tr or (new_cell and rng.random() < 0.65)): rules.append(dict(which=w, do=d, held=not tr, name=WHICH[w] + ": " + DO[d]))
    npairrules = len(rules)
    for p in private_rules(): rules.append(dict(which=-1, do=-1, held=False, name=" ".join(map(str, p)), private=p))
    with Pool(24) as pool:
        tr = pool.map(make, [(r["which"], r["do"], (1 if r["held"] else per) + new, 1000 + i, PAIRS) for i, r in enumerate(rules[:npairrules])], chunksize=1)
        pr = pool.map(make_private, [(r["private"], per + new, 9000 + i, PAIRS) for i, r in enumerate(rules[npairrules:])], chunksize=1)
    out = {k: [] for k in ("train_x", "train_y", "train_rule", "new_x", "new_y", "new_sel", "new_rule")}
    for i, r in enumerate(rules):
        if i < npairrules: x, y, s, _ = tr[i]
        else: x, y = pr[i - npairrules]; s = np.zeros(x.shape, bool)
        k = len(x) - new
        if not r["held"]:
            out["train_x"].append(x[:k]); out["train_y"].append(y[:k]); out["train_rule"].append(np.full(k, i))
        out["new_x"].append(x[k:]); out["new_y"].append(y[k:]); out["new_sel"].append(s[k:]); out["new_rule"].append(np.full(new, i))
    out = {k: np.concatenate(v) for k, v in out.items()}
    np.savez_compressed(f"{HERE}/data/world.npz", **out)
    json.dump(dict(rules=rules, which=WHICH, do=DO, kind=KIND, kinds=KINDS, trained_cells=cell.tolist()), open(f"{HERE}/data/rules.json", "w"))
    trained = [r for r in rules[:npairrules] if not r["held"]]
    print(f"{time.time() - t0:.0f}s; rules: {len(trained)} pairs trained, {npairrules - len(trained)} pairs never trained, {len(rules) - npairrules} private; "
          f"training tasks {len(out['train_x'])}, pairs {len(out['train_x']) * PAIRS}; new tasks {len(out['new_x'])}")
    print("cells which x kind trained:", int(cell.sum()), "of", cell.size, "; rules trained per which", trained_table.sum(1).tolist(), "per do", trained_table.sum(0).tolist())
    for i in (25, 60, 200):
        t = np.nonzero(out["new_rule"] == i)[0][0]; print(rules[i]["name"], "held" if rules[i]["held"] else "")
        for p in range(2): print(show(out["new_x"][t, p], out["new_y"][t, p])); print()


if __name__ == "__main__": main()
