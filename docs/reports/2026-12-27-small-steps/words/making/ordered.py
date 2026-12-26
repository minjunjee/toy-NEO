"""The DSL's functions with the order of sets and the choice among equals in one place.
seq = reading: members of a set in reading order (first by row, then by column); the choice among equals falls on the first in that order.
seq = mixed(salt): members in a random order that is the same for the same set. A value that changes with the salt was not told by the program."""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from run0 import *
from functools import lru_cache
SETS = (frozenset, set)
def low(e):
    """a cheap key: the first cell in reading order"""
    if isinstance(e, frozenset): return min((low(x) for x in e), default=(99, 99))
    if isinstance(e, tuple) and len(e) == 2 and isinstance(e[1], tuple) and isinstance(e[0], int): return e[1] + (e[0],)      # a coloured cell
    if isinstance(e, tuple) and e and isinstance(e[0], frozenset): return low(e[0])
    return e if isinstance(e, tuple) else (e,)
def full(e):
    if isinstance(e, frozenset): return tuple(sorted(map(full, e)))
    if isinstance(e, tuple) and len(e) == 2 and isinstance(e[1], tuple) and isinstance(e[0], int): return e[1] + (e[0],)
    if isinstance(e, tuple) and e and isinstance(e[0], frozenset): return tuple(map(full, e))
    return e
@lru_cache(20000)
def _reading(c):
    l = list(c)
    if len(l) < 2: return l
    if not isinstance(l[0], (frozenset, tuple)): return sorted(l)
    if isinstance(l[0], tuple) and len(l[0]) == 2 and isinstance(l[0][0], int): return sorted(l, key=low) if isinstance(l[0][1], tuple) else sorted(l)
    ks = [low(e) for e in l]
    if len(set(ks)) == len(l): return [l[i] for i in sorted(range(len(l)), key=ks.__getitem__)]
    fs = [(k, full(e)) for k, e in zip(ks, l)]
    return [l[i] for i in sorted(range(len(l)), key=lambda i: fs[i])]
def reading(c): return _reading(c) if isinstance(c, frozenset) else c
def mixed(salt):
    def seq(c): return sorted(c, key=lambda e: hash((salt, hash(e) * 2654435761 % 4294967291))) if isinstance(c, SETS) else c
    return seq
def table(seq):
    T = dict(F)
    def values(e): return [v for r in e for v in r] if isinstance(e, tuple) else [v for v, _ in e]
    def common(vals, pick):
        n = {}
        for v in vals: n[v] = n.get(v, 0) + 1
        return pick(seq(frozenset(n)), key=n.__getitem__)
    T.update(first=lambda c: next(iter(seq(c))), last=lambda c: list(seq(c))[-1], totuple=lambda c: tuple(seq(c)),
        other=lambda c, v: next(e for e in seq(c) if e != v), color=lambda o: next(iter(seq(o)))[0],
        mostcommon=lambda c: common(c, max), leastcommon=lambda c: common(c, min), mostcolor=lambda e: common(values(e), max), leastcolor=lambda e: common(values(e), min),
        colorfilter=lambda o, v: frozenset(x for x in o if next(iter(seq(x)))[0] == v), paint=lambda g, o: dsl.paint(g, seq(o)),
        pair=lambda a, b: tuple(zip(seq(a), seq(b))), zip=lambda a, b: tuple(zip(seq(a), seq(b))),
        merge=lambda cs: type(cs)(e for c in seq(cs) for e in seq(c)) if isinstance(cs, tuple) else frozenset().union(*cs) if all(isinstance(c, frozenset) for c in cs) else frozenset(e for c in cs for e in c),
        combine=lambda a, b: a | b if isinstance(a, frozenset) and isinstance(b, frozenset) else type(a)((*seq(a), *seq(b))),
        occurrences=occurrences)
    def under(g, o):
        bg = T['mostcolor'](g); h, w = len(g), len(g[0]); return dsl.paint(g, [(v, (i, j)) for v, (i, j) in seq(o) if 0 <= i < h and 0 <= j < w and g[i][j] == bg])
    T['underpaint'] = under
    T['underfill'] = lambda g, v, p: under(g, [(v, x) for x in dsl.toindices(p)])
    T['cover'] = lambda g, p: dsl.fill(g, T['mostcolor'](g), p)
    T['move'] = lambda g, o, d: T['paint'](T['cover'](g, o), dsl.shift(o, d))
    T['fgpartition'] = lambda g: frozenset(x for x in dsl.partition(g) if next(iter(x))[0] != T['mostcolor'](g))
    def objects(g, uni, diag, no_bg):
        bg = T['mostcolor'](g) if no_bg else None; h, w = len(g), len(g[0]); seen = [[False] * w for _ in g]; out = []
        D = ((0, 1), (1, 0), (0, -1), (-1, 0)) + (((1, 1), (1, -1), (-1, 1), (-1, -1)) if diag else ())
        for i in range(h):
            for j in range(w):
                c = g[i][j]
                if seen[i][j] or c == bg: continue
                seen[i][j] = True; todo = [(i, j)]; obj = []
                while todo:
                    a, b = todo.pop(); obj.append((g[a][b], (a, b)))
                    for x, y in D:
                        x += a; y += b
                        if 0 <= x < h and 0 <= y < w and not seen[x][y] and (g[x][y] == c if uni else g[x][y] != bg): seen[x][y] = True; todo.append((x, y))
                out.append(frozenset(obj))
        return frozenset(out)
    T['objects'] = objects
    return T
def occurrences(g, o):
    h, w = len(g), len(g[0]); n = list(dsl.normalize(o))
    if not n: return frozenset((i, j) for i in range(h) for j in range(w))
    H, W = max(x[1][0] for x in n), max(x[1][1] for x in n)
    return frozenset((i, j) for i in range(h - H) for j in range(w - W) if all(g[i + a][j + b] == v for v, (a, b) in n))
READING = table(reading)
