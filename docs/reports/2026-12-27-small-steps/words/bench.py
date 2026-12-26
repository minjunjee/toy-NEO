"""A bench of papers: 72 small words, programs of the 400 ARC training tasks written with them, and an interpreter that gives every paper back.

    from bench import load, run, steps, text
    P = load()                                  # {task: {'general': program, 'short': program}}
    r = run(P['a61f2674']['short'], grid)       # grid: list or tuple of rows
    r.answer                                    # the picture that the last step puts down
    for s in steps(r): ...                      # every step: word, choices, what it takes, what it puts down, one entry for each row of a "for each"
    print(text(P['a61f2674']['short']))         # the program in words

The programs come from hand-written solutions of the TRAINING tasks (M. Hodel: RE-ARC verifiers, arc-dsl solvers). Nothing of the evaluation set.
Papers are plain Python values: picture = tuple of rows; marks = frozenset of (row, column), or of (colour, (row, column)) when they have colours;
a list = tuple or frozenset; members of a frozenset are always gone through in reading order, and among equals the first in that order is taken.
A step that cannot be done puts down ERR (it matters only where a choice takes that side)."""
import json, os, sys
from functools import lru_cache
RE = '/data/minjun_dev/toy-NEO/arc/re-arc'
if RE not in sys.path: sys.path.insert(0, RE)
import dsl
HERE = os.path.dirname(os.path.abspath(__file__))
class _Err:
    def __repr__(s): return 'ERR'
class _Gone(_Err):
    """beside a list that is longer than its neighbour: this row does not count"""
    def __repr__(s): return 'GONE'
ERR, GONE = _Err(), _Gone()
VIEWS = ['as it is', 'quarter turn right', 'half turn', 'quarter turn left', 'upside down', 'left to right', 'over the diagonal', 'over the other diagonal', 'down', 'across']
class Fn(int):
    """one of the eight views, or one of the two ways to split; never equal to a whole number (else a set of views could be taken for a set of numbers)"""
    def __repr__(s): return VIEWS[int(s)]
    def __eq__(s, o): return isinstance(o, Fn) and int(s) == int(o)
    def __hash__(s): return hash(('view', int(s)))
# ---- order of sets
def _low(e):
    if isinstance(e, frozenset): return min((_low(x) for x in e), default=(99, 99))
    if isinstance(e, tuple) and len(e) == 2 and isinstance(e[1], tuple) and isinstance(e[0], int): return e[1] + (e[0],)
    if isinstance(e, tuple) and e and isinstance(e[0], frozenset): return _low(e[0])
    return e if isinstance(e, tuple) else (e,)
def _full(e):
    if isinstance(e, frozenset): return tuple(sorted(map(_full, e)))
    if isinstance(e, tuple) and len(e) == 2 and isinstance(e[1], tuple) and isinstance(e[0], int): return e[1] + (e[0],)
    if isinstance(e, tuple) and e and isinstance(e[0], frozenset): return tuple(map(_full, e))
    return e
@lru_cache(20000)
def _reading(c):
    l = list(c)
    if len(l) < 2: return l
    if not isinstance(l[0], (frozenset, tuple)): return sorted(l)
    if isinstance(l[0], tuple) and len(l[0]) == 2 and isinstance(l[0][0], int): return sorted(l, key=_low) if isinstance(l[0][1], tuple) else sorted(l)
    ks = [_low(e) for e in l]
    if len(set(ks)) == len(l): return [l[i] for i in sorted(range(len(l)), key=ks.__getitem__)]
    fs = [(k, _full(e)) for k, e in zip(ks, l)]
    return [l[i] for i in sorted(range(len(l)), key=lambda i: fs[i])]
def reading(c): return _reading(c) if isinstance(c, frozenset) else c
def mixed(salt):
    """another order of the members of a set, the same for the same set: a result that changes with the salt was not told by the step"""
    def seq(c): return sorted(c, key=lambda e: hash((salt, hash(e) * 2654435761 % 4294967291))) if isinstance(c, (set, frozenset)) else c
    return seq
# ---- the words: op -> (word, its fixed choice)
WORDS = {'things': ('find things', ''), 'uppermost': ('side of', 'top'), 'lowermost': ('side of', 'bottom'), 'leftmost': ('side of', 'left'), 'rightmost': ('side of', 'right'), 'ulcorner': ('corner of', 'top left'), 'urcorner': ('corner of', 'top right'), 'llcorner': ('corner of', 'bottom left'), 'lrcorner': ('corner of', 'bottom right'),
 'height': ('extent', 'down'), 'width': ('extent', 'across'), 'shape': ('size of', ''), 'hconcat': ('join', 'across'), 'vconcat': ('join', 'down'), 'vline': ('is a line', 'down'), 'hline': ('is a line', 'across'), 'hmatching': ('share a row', 'row'), 'vmatching': ('share a row', 'column'), 'hfrontier': ('whole line through', 'across'), 'vfrontier': ('whole line through', 'down'),
 'hperiod': ('period', 'across'), 'vperiod': ('period', 'down'), 'hupscale': ('enlarge', 'across'), 'vupscale': ('enlarge', 'down'), 'mostcolor': ('commonest colour', ''), 'leastcolor': ('rarest colour', ''), 'mostcommon': ('commonest of a list', 'most'), 'leastcommon': ('commonest of a list', 'least'), 'maximum': ('largest number', 'largest'), 'minimum': ('largest number', 'smallest'),
 'argmax': ('take the largest', 'largest'), 'argmin': ('take the largest', 'smallest'), 'first': ('first or last', 'first'), 'last': ('first or last', 'last'), 'astuple': ('make a pair', ''), 'dneighbors': ('four neighbours', 'beside'), 'ineighbors': ('four neighbours', 'at the corners'), 'outline': ('frame', ''), 'backdrop': ('filled box', ''), 'merge': ('put together', ''), 'gather': ('put together', ''),
 'keepcolor': ('sift by colour', 'keep'), 'dropcolor': ('sift by colour', 'drop'), 'combine': ('union', ''), 'where': ('take where', ''), 'extract': ('take the one where', ''), 'ofcolor': ('cells of colour', ''), 'toobject': ('lift', ''), 'toindices': ('without colours', ''), 'recolor': ('colour it', ''), 'shift': ('move by', ''), 'normalize': ('move to the corner', ''), 'subgrid': ('cut out', ''),
 'connect': ('line between', ''), 'shoot': ('ray', ''), 'occurrences': ('find a copy', ''), 'interval': ('count from to', ''), 'order': ('sort', ''), 'dedupe': ('drop repeats', ''), 'choose': ('choose', ''), 'contained': ('is in', ''), 'size': ('how many', ''), 'equality': ('is equal', ''), 'greater': ('is greater', ''), 'canvas': ('blank picture', ''), 'frontiers': ('full lines', ''), 'compress': ('drop full lines', ''),
 'palette': ('colours of', ''), 'colorcount': ('how many of a colour', ''), 'colorfilter': ('things of a colour', ''), 'sizefilter': ('things of a size', ''), 'other': ('the other', ''), 'replace': ('exchange a colour', ''), 'downscale': ('shrink', ''), 'gravitate': ('way until it touches', ''), 'manhattan': ('distance', ''), 'cross': ('every pair', ''), 'turn': ('turn', ''), 'split': ('split', ''), 'crop': ('crop', ''), 'fill': ('fill', ''), 'paint': ('paint', ''), 'underfill': ('underfill', ''), 'center': ('center', ''), 'corners': ('corners', ''), 'sign': ('sign', ''),
 'add': ('add', ''), 'subtract': ('subtract', ''), 'multiply': ('multiply', ''), 'divide': ('divide', ''), 'intersection': ('intersection', ''), 'difference': ('difference', '')}
FREE = {'const', 'input', 'item', 'instep', 'column', 'zip', 'each', 'cur', 'loopout', 'initset', 'totuple', 'asset', 'asobject', 'loop'}
# ---- what the words do
def ispic(x): return isinstance(x, tuple) and len(x) > 0 and isinstance(x[0], tuple) and type(x[0][0]) is int
def _outline(p, n):
    if len(p) == 0: return frozenset() if n == 0 else ERR
    if isinstance(p, tuple): p = dsl.asindices(p)
    a, b, x, y = dsl.uppermost(p) - n, dsl.leftmost(p) - n, dsl.lowermost(p) + n, dsl.rightmost(p) + n
    a, x, b, y = min(a, x), max(a, x), min(b, y), max(b, y)
    return frozenset([(i, j) for i in (a, x) for j in range(b, y + 1)] + [(i, j) for i in range(a, x + 1) for j in (b, y)])
def _occurrences(g, o):
    h, w = len(g), len(g[0]); n = list(dsl.normalize(o))
    if not n: return frozenset((i, j) for i in range(h) for j in range(w))
    H, W = max(x[1][0] for x in n), max(x[1][1] for x in n)
    return frozenset((i, j) for i in range(h - H) for j in range(w - W) if all(g[i + a][j + b] == v for v, (a, b) in n))
TURN = [getattr(dsl, n) for n in ('identity', 'rot90', 'rot180', 'rot270', 'hmirror', 'vmirror', 'dmirror', 'cmirror')]
def table(seq=reading):
    """the function of every word, with one order for the members of sets"""
    T = {n: getattr(dsl, n) for n in dir(dsl) if hasattr(getattr(dsl, n), '__code__')}
    def values(e): return [v for r in e for v in r] if isinstance(e, tuple) else [v for v, _ in e]
    def common(vals, pick):
        n = {}
        for v in vals: n[v] = n.get(v, 0) + 1
        return pick(seq(frozenset(n)), key=n.__getitem__) if n else None
    def merge(cs):
        if isinstance(cs, tuple): return tuple(e for c in cs for e in seq(c))
        return frozenset().union(*cs) if all(isinstance(c, frozenset) for c in cs) else frozenset(e for c in cs for e in c)
    def paint(g, o):
        h, w = len(g), len(g[0]); out = [list(r) for r in g]
        for v, (i, j) in seq(o):
            if 0 <= i < h and 0 <= j < w: out[i][j] = v
        return tuple(map(tuple, out))
    def objects(g, uni, diag, bg):
        bg = None if bg else T['mostcolor'](g); h, w = len(g), len(g[0]); seen = [[False] * w for _ in g]; out = []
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
    def things(g, how, uni, bg):
        if how != 'anywhere': return objects(g, uni, how == 'corner', bg)
        by = {}
        for i, r in enumerate(g):
            for j, v in enumerate(r): by.setdefault(v, []).append((v, (i, j)))
        if not bg: by.pop(T['mostcolor'](g))
        return frozenset(map(frozenset, by.values()))
    def under(g, v, p):
        bg = T['mostcolor'](g); h, w = len(g), len(g[0]); return paint(g, frozenset((v, (i, j)) for i, j in dsl.toindices(p) if 0 <= i < h and 0 <= j < w and g[i][j] == bg))
    def side(f, k): return lambda p: k(p) if isinstance(p, tuple) else f(p)
    def larger(a, b):
        f = dsl.hupscale if b else dsl.vupscale
        def go(p, n):
            if isinstance(p, tuple): return f(p, n)
            if not p: return p
            i0, j0 = dsl.ulcorner(p); x, y = (1, n) if b else (n, 1); return frozenset((v, (i0 + (i - i0) * x + s, j0 + (j - j0) * y + t)) for v, (i, j) in p for s in range(x) for t in range(y))
        return go
    T.update(first=lambda c: next(iter(seq(c))), last=lambda c: list(seq(c))[-1], totuple=lambda c: tuple(seq(c)), other=lambda c, v: next(e for e in seq(c) if e != v),
        mostcommon=lambda c: common(c, max), leastcommon=lambda c: common(c, min), mostcolor=lambda e: common(values(e), max), leastcolor=lambda e: common(values(e), min),
        colorfilter=lambda o, v: frozenset(x for x in o if next(iter(seq(x)))[0] == v), paint=paint, underfill=under, merge=merge, objects=objects, things=things, occurrences=_occurrences, outline=_outline,
        combine=lambda a, b: a | b if isinstance(a, frozenset) and isinstance(b, frozenset) else type(a)((*seq(a), *seq(b))), gather=lambda x: frozenset(x), asset=lambda x: frozenset(x), astuple=lambda a, b: (a, b), zip=lambda a, b: tuple(zip(seq(a), seq(b))),
        keepcolor=lambda x, k: frozenset(e for e in x if e[0] == k), dropcolor=lambda x, k: frozenset(e for e in x if e[0] != k), ofcolor=lambda g, k: dsl.ofcolor(g, k) if isinstance(g, tuple) else frozenset(p for v, p in g if v == k),
        backdrop=lambda p: dsl.asindices(p) if isinstance(p, tuple) else dsl.backdrop(p), uppermost=side(dsl.uppermost, lambda p: 0), leftmost=side(dsl.leftmost, lambda p: 0), lowermost=side(dsl.lowermost, lambda p: len(p) - 1), rightmost=side(dsl.rightmost, lambda p: len(p[0]) - 1),
        hupscale=larger(1, 1), vupscale=larger(1, 0), turn=lambda x, v: TURN[v](x), split=lambda g, n, a: (dsl.vsplit if int(a) == 8 else dsl.hsplit)(g, n), cross=lambda a, b, d: tuple((i, j)[d] for j in seq(b) for i in seq(a)))
    return T
READING = table()
def _best(el, b, pick): return pick(range(len(el)), key=lambda i: b[i])
ROWS = {'each': lambda C, el, b: type(C)(b), 'column': lambda C, el, b: tuple(b), 'where': lambda C, el, b: type(C)(e for e, x in zip(el, b) if x), 'extract': lambda C, el, b: next(e for e, x in zip(el, b) if x),
        'argmax': lambda C, el, b: el[_best(el, b, max)], 'argmin': lambda C, el, b: el[_best(el, b, min)], 'order': lambda C, el, b: tuple(el[i] for i in sorted(range(len(el)), key=lambda i: b[i]))}
# ---- programs
class Node:
    __slots__ = ('op', 'args', 'data', 'fv', 'id', 'cur')
class Program:
    """nodes in order, arguments first; fv = the loop variables (list node, number) that a node depends on; cur = the repeated blocks it stands in"""
    def __init__(s, rows, info=None):
        s.nodes, s.info = [], info or {}
        for i, (op, args, data, fv, cur) in enumerate(rows):
            n = Node(); n.op, n.id = op, i; n.args = tuple(s.nodes[a] for a in args); n.fv = frozenset(map(tuple, fv)); n.cur = frozenset(cur)
            if op == 'const': data = Fn(data[1]) if data[0] == 'Fn' else bool(data[1]) if data[0] == 'bool' else tuple(data[1]) if data[0] == 'tuple' else data[1]
            elif op in ROWS: data = tuple(data)
            elif op == 'cur': data = (data[0], data[1])
            elif isinstance(data, list): data = tuple(data)
            n.data = data; s.nodes.append(n)
        s.out = s.nodes[-1]
    def __len__(s): return sum(n.op not in FREE for n in s.nodes)
def load(path=None):
    d = json.load(open(path or HERE + '/programs.json')); return {k: {n: Program(d['programs'][k][v['use'][n]]['rows'], d['programs'][k][v['use'][n]]) for n in v['use'] if v['use'][n]} for k, v in d['tasks'].items()}
class Run:
    """one program on one picture; val(node) gives one value for every row of its loops"""
    def __init__(s, p, I, seq=reading, funcs=READING, up=None, lid=None, cur=None):
        s.p, s.I, s.seq, s.f, s.up, s.lid, s.cur = p, I, seq, funcs, up, lid, cur; s.mem, s.fr, s.pr, s.turns = {}, {}, {}, []
    @property
    def answer(s): return s.val(s.p.out)[0]
    def home(s, n):
        while s.up is not None and s.lid not in n.cur: s = s.up
        return s
    def fhome(s, S):
        while s.up is not None and not any(s.lid in s.p.nodes[v[0]].cur for v in S): s = s.up
        return s
    def rows(s, S):
        s = s.fhome(S)
        if S in s.fr: return s.fr[S]
        if not S: r = [()]
        else:
            v = max(S); T = S - {v}; C = s.p.nodes[v[0]]; val = s.els(C); at = s.proj(T, C.fv); r = []
            for i, k in enumerate(s.rows(T)[0]):
                c = val[at[i]]
                if c is not ERR: r += [k + (j,) for j in range(len(c))]
        s.fr[S] = r, {k: i for i, k in enumerate(r)}; return s.fr[S]
    def proj(s, S, T):
        """for every row of S the row of T it lies in"""
        s = s.fhome(S)
        if (S, T) in s.pr: return s.pr[S, T]
        r = s.rows(S)[0]
        if S == T: p = range(len(r))
        elif not T: p = [0] * len(r)
        else:
            vs = sorted(S); pos = [vs.index(v) for v in sorted(T)]; at = s.rows(T)[1]; p = [at.get(tuple([k[i] for i in pos]), -1) for k in r]
        s.pr[S, T] = p; return p
    def els(s, C):
        s = s.home(C); key = ~C.id
        if key not in s.mem: s.mem[key] = [ERR if isinstance(c, _Err) else list(s.seq(c)) for c in s.val(C)]
        return s.mem[key]
    def val(s, n):
        s = s.home(n)
        if n.id not in s.mem: s.mem[n.id] = s.make(n)
        return s.mem[n.id]
    def make(s, n):
        op, S = n.op, n.fv
        if op == 'const': return [n.data]
        if op == 'input': return [s.I]
        if op == 'cur': return s.cur[n.data[1]]
        if op == 'item':
            C = n.args[0]; el = s.els(C); r = s.rows(S)[0]; at = s.proj(S, C.fv); pos = sorted(S).index((C.id, n.data)); return [el[at[i]][x[pos]] for i, x in enumerate(r)]
        if op == 'instep':
            X, L = n.args; el = s.els(X); r = s.rows(S)[0]; at = s.proj(S, X.fv); pos = sorted(S).index((L.id, n.data))
            return [ERR if el[at[i]] is ERR else el[at[i]][x[pos]] if x[pos] < len(el[at[i]]) else GONE for i, x in enumerate(r)]
        if op in ROWS:
            f = ROWS[op]; out = []
            for c, e, q in s.lists(n):
                if c is ERR or any(isinstance(x, _Err) for x in q): out.append(ERR); continue
                try: out.append(f(c, e, q))
                except Exception: out.append(ERR)
            return out
        if op == 'choose':
            c, a, b = [s.val(x) for x in n.args]; pc, pa, pb = [s.proj(S, x.fv) for x in n.args]
            return [c[pc[i]] if isinstance(c[pc[i]], _Err) else a[pa[i]] if c[pc[i]] else b[pb[i]] for i in range(len(pc))]
        if op == 'loop': return s.loop(n)
        if op == 'loopout': return [v if v is ERR else v[n.data] for v in s.val(n.args[0])]
        f = s.f[op]; d = n.data; out = []
        for a in s.taken(n):
            if any(isinstance(x, _Err) for x in a): out.append(GONE if any(x is GONE for x in a) else ERR); continue
            try: out.append(f(*a) if d is None else f(*a, d) if op == 'cross' else f(*a, *d))
            except Exception: out.append(ERR)
        return out
    def taken(s, n):
        """what a step takes, row by row"""
        cols = [(s.val(a), s.proj(n.fv, a.fv)) for a in n.args]; return [[v[p[i]] for v, p in cols] for i in range(len(s.rows(n.fv)[0]))]
    def lists(s, n):
        """for a step over a list: the list, its members in order, and the value beside each member"""
        C, b = n.args; T = n.fv | {n.data}; el, col, vc = s.els(C), s.val(b), s.val(C); nr = len(s.rows(n.fv)[0]); group = [[] for _ in range(nr)]
        pc, pb, pg = s.proj(n.fv, C.fv), s.proj(T, b.fv), s.proj(T, n.fv)
        for i in range(len(pg)): group[pg[i]].append(col[pb[i]])
        for i in range(nr):
            c = vc[pc[i]]; e, q = el[pc[i]], group[i]
            if c is not ERR and any(x is GONE for x in q): e, q = [x for x, y in zip(e, q) if y is not GONE], [y for y in q if y is not GONE]
            yield c, e if c is ERR else e[:len(q)], q
    def loop(s, n):
        lid, m = n.data; S = n.fv; nn = [s.val(n.args[0])[i] for i in s.proj(S, n.args[0].fv)]
        cur = [[s.val(a)[i] for i in s.proj(S, a.fv)] for a in n.args[1:1 + m]]; outs = n.args[1 + 2 * m:]; R = len(nn); res = [[c[i] for c in cur] for i in range(R)]
        for t in range(max([x for x in nn if x is not ERR], default=0)):
            r = Run(s.p, s.I, s.seq, s.f, s, lid, cur); new = [[r.val(o)[i] for i in r.proj(S, o.fv)] for o in outs]; s.turns.append(r)
            for i in range(R):
                if nn[i] is not ERR and t < nn[i]: res[i] = [c[i] for c in new]
            if new == cur: break
            cur = new
        return [ERR if nn[i] is ERR else res[i] for i in range(R)]
def run(p, grid, seq=reading, funcs=READING):
    """carries the whole program out"""
    r = Run(p, tuple(map(tuple, grid)), seq, funcs); r.val(p.out); return r
def steps(r):
    """every step that was done: dict(step, word, choice, op, takes, puts, turn); takes and puts have one entry for each row; the constants of a step stand among what it takes (see `constant`)"""
    out = []
    for n in r.p.nodes:
        if n.op in FREE or n.id not in r.mem: continue
        out.append(dict(step=n.id, word=WORDS[n.op][0], choice=WORDS[n.op][1] or (n.data if n.op in ('things', 'cross') else ''), op=n.op, takes=[(c, q) for c, e, q in r.lists(n)] if n.op in ROWS else r.taken(n), puts=r.mem[n.id], constant=[a.op == 'const' for a in n.args], node=n))
    for t in r.turns: out += steps(t)
    return out
# ---- the program in words
def text(p):
    name = {}; lines = []; k = [0]
    def say(a):
        if a.op == 'const': return repr(a.data) if not isinstance(a.data, bool) else ('yes' if a.data else 'no')
        if a.op == 'input': return 'the input'
        if a.op == 'item': return 'each of ' + say(a.args[0]) + "'" * a.data
        if a.op == 'instep': return 'its neighbour in ' + say(a.args[0]) + (' (beside ' + say(a.args[1]) + "'" * a.data + ')')
        if a.op == 'cur': return f'the block value {a.data[1] + 1}'
        if a.op == 'loopout': return f'{say(a.args[0])}, value {a.data + 1}'
        if a.op in ('each', 'column'): return say(a.args[1]) + ' (all)'
        if a.op in FREE and a.op != 'loop': return say(a.args[0]) if a.op != 'zip' else say(a.args[0]) + ' beside ' + say(a.args[1])
        return name[a.id]
    for n in p.nodes:
        if n.op in FREE and n.op != 'loop': continue
        k[0] += 1; name[n.id] = f'p{k[0]}'
        if n.op == 'loop': m = n.data[1]; lines.append(f'p{k[0]} = repeat the block {say(n.args[0])} times: starts with {", ".join(say(a) for a in n.args[1:1 + m])}; each time becomes {", ".join(say(a) for a in n.args[1 + 2 * m:])}'); continue
        w, ch = WORDS[n.op]
        if n.op == 'things': h, uni, bg = n.data; ch = {'side': 'joined at sides', 'corner': 'joined at sides or corners', 'anywhere': 'joined anywhere'}[h] + (', one colour' if uni else ', any colours') + (', background too' if bg else '')
        if n.op == 'cross': ch = ['first of the pair', 'second of the pair'][n.data]
        lines.append(f'p{k[0]} = {w}{" [" + ch + "]" if ch else ""}: ' + ', '.join(say(a) for a in n.args))
    return '\n'.join(lines)
def seen(v):
    """the kind of a paper as far as its value tells it (a whole number may be a colour or a number)"""
    if isinstance(v, _Err) or v is None: return None
    if isinstance(v, Fn): return 'view'
    if isinstance(v, bool): return 'yes/no'
    if isinstance(v, int): return 'whole number'
    if len(v) == 0: return None
    e = next(iter(v)); pairlike = lambda x: isinstance(x, tuple) and len(x) == 2 and type(x[0]) is int and type(x[1]) is int; coloured = lambda x: isinstance(x, tuple) and len(x) == 2 and type(x[0]) is int and isinstance(x[1], tuple)
    if isinstance(v, frozenset): return 'marks' if pairlike(e) or coloured(e) else 'list of ' + (seen(e) or 'empty')
    if pairlike(v): return 'pair'
    if coloured(v): return 'coloured cell'
    if isinstance(e, tuple) and e and type(e[0]) is int and not coloured(e): return 'marks or picture' if len(e) == 2 else 'picture'
    if coloured(e): return 'marks'
    return 'list of ' + (seen(e) or 'empty')
def agrees(kind, v):
    """does the value fit the kind that the program's text gives it"""
    k = seen(v)
    if k is None or k == kind: return True
    if 'empty' in k: return k == 'list of empty' and kind in ('picture', 'marks') or k == 'list of list of empty' and kind in ('list of picture', 'list of marks')
    if k == 'whole number': return kind in ('number', 'colour')
    if k == 'yes/no': return kind in ('yes/no', 'number')
    if k == 'pair': return kind in ('pair', 'list of number', 'list of colour')
    if k == 'marks or picture': return kind in ('marks', 'picture', 'list of pair', 'list of list of colour', 'list of list of number')
    if k == 'picture': return kind in ('picture', 'list of list of colour', 'list of list of number', 'list of list of marks')
    if k == 'marks': return kind in ('marks', 'list of pair', 'list of coloured cell') or 'colour, number' in kind or 'pair, number' in kind
    if k == 'list of whole number': return kind in ('list of number', 'list of colour') or kind.startswith('(')
    if k == 'list of yes/no': return kind.startswith('(yes/no')
    if k == 'list of pair': return kind in ('marks', 'list of pair', 'picture', 'list of list of colour', 'list of list of number')
    if k.startswith('list of ') and kind.startswith('list of '): return agrees(kind[8:], next((x for x in v if seen(x)), None))
    return False
