"""Rules that write a graph with fewer different words. BASE: only sameness (no step more, no meaning changed). EXPAND: a longer word said with shorter ones."""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from rewrite import *
from types_ import typed, name as kname
import ordered
C1 = lambda f: Clo(1, f)
BLIND = {'fill': (2,), 'underfill': (2,), 'recolor': (1,), 'toobject': (0,), 'subgrid': (0,), 'cover': (1,), **{k: (0,) for k in 'height width shape uppermost lowermost leftmost rightmost ulcorner urcorner llcorner lrcorner center corners backdrop delta box inbox outbox vline hline portrait square bordering toindices'.split()},
         **{k: (0, 1) for k in 'hmatching vmatching manhattan adjacent position gravitate'.split()}}
def consumers(out):
    c = {}
    for n in reach(out):
        for i, a in enumerate(n.args): c.setdefault(a.id, []).append((n, i))
    return c
def isc(n, v=None): return n.op == 'const' and (v is None or (n.data[1] == v and type(n.data[1]) is type(v)))
def same(e, c):
    """equality(first(member), c) in any order -> (member, c)"""
    if e.op != 'equality': return None
    for a, b in (e.args, e.args[::-1]):
        if a.op == 'first' and a.args[0].op == 'item': return a.args[0], b
def base(out):
    """steps that are the same get the same words"""
    T, K, _ = typed(out); use = consumers(out); num = lambda u, x, op, k: u.run(op, x, u.const(k))
    R = {}
    R['increment'] = lambda u, n, x: num(u, x, 'add', 1)
    R['decrement'] = lambda u, n, x: num(u, x, 'add', -1)
    R['double'] = lambda u, n, x: num(u, x, 'multiply', 2)
    R['halve'] = lambda u, n, x: num(u, x, 'divide', 2)
    R['invert'] = lambda u, n, x: u.const(tuple(-a for a in x.data[1]) if isinstance(x.data[1], tuple) else -x.data[1]) if x.op == 'const' else num(u, x, 'multiply', -1)
    R['positive'] = lambda u, n, x: num(u, x, 'greater', 0)
    R['toivec'] = lambda u, n, x: u.do_astuple(x, u.const(0))
    R['tojvec'] = lambda u, n, x: u.do_astuple(u.const(0), x)
    def arith(op):
        f = {'add': lambda a, b: a + b, 'subtract': lambda a, b: a - b, 'multiply': lambda a, b: a * b, 'divide': lambda a, b: a // b}[op]
        def r(u, n, a, b):
            if a.op == b.op == 'const': return u.const(getattr(dsl, op)(a.data[1], b.data[1]))
            if op in ('add', 'multiply') and a.op == 'const': a, b = b, a
            if op == 'subtract' and isc(b) and type(b.data[1]) is int: return u.run('add', a, u.const(-b.data[1]))
            if op == 'subtract' and isc(b): return u.run('add', a, u.const(tuple(-x for x in b.data[1])))
            if b.op == 'const' and a.op == op and a.args[1].op == 'const' and op in ('add', 'multiply') and type(b.data[1]) is type(a.args[1].data[1]) is int: return u.run(op, a.args[0], u.const(f(a.args[1].data[1], b.data[1])))
            return u.run(op, a, b)
        return r
    for op in ('add', 'subtract', 'multiply', 'divide'): R[op] = arith(op)
    for i, op in enumerate(NAMED[:8]):
        if i: R[op] = lambda u, n, x, i=i: u.g.make('turn', (x, u.const(Fn(i))))
    R['vsplit'] = lambda u, n, x, k: u.g.make('split', (x, k, u.const(Fn(8))))
    R['hsplit'] = lambda u, n, x, k: u.g.make('split', (x, k, u.const(Fn(9))))
    def ends(op, k):
        def r(u, n, x):
            if x.op == 'astuple': return x.args[k]
            if x.op == 'item' and isinstance(x.args[0], Node) and x.args[0].op == 'zip': return None
            return u.run(op, x)
        return r
    R['first'], R['last'] = ends('first', 0), ends('last', 1)
    R['asindices'] = lambda u, n, x: u.run('backdrop', x)
    R['neighbors'] = lambda u, n, x: u.g.make('outline', (u.run('initset', x), u.const(1)))
    R['box'] = lambda u, n, x: u.g.make('outline', (x, u.const(0)))
    R['inbox'] = lambda u, n, x: u.g.make('outline', (x, u.const(-1)))
    R['outbox'] = lambda u, n, x: u.g.make('outline', (x, u.const(1)))
    R['color'] = lambda u, n, x: u.run('mostcolor', x) if T[n.args[0].id] is None or T[n.args[0].id][0] == 'set' else u.run('first', u.run('first', x))
    R['partition'] = lambda u, n, x: u.g.make('things', (x,), ('anywhere', True, True))
    R['fgpartition'] = lambda u, n, x: u.g.make('things', (x,), ('anywhere', True, False))
    def objects(u, n, x, uni, diag, nobg):
        if uni.op == diag.op == nobg.op == 'const': return u.g.make('things', (x,), ('corner' if diag.data[1] else 'side', uni.data[1], not nobg.data[1]))
    R['objects'] = objects
    R['repeat'] = lambda u, n, x, k: u.over('each', u.run('interval', u.const(0), k, u.const(1)), C1(lambda e: x))
    R['remove'] = lambda u, n, v, C: u.run('difference', C, u.run('initset', v))
    R['insert'] = lambda u, n, v, C: u.run('combine', C, u.run('initset', v))
    R['valmax'] = lambda u, n, C, b, v: u.run('maximum', u.g.make('each', (C, b), v, fv=C.fv | (b.fv - {v})))
    R['valmin'] = lambda u, n, C, b, v: u.run('minimum', u.g.make('each', (C, b), v, fv=C.fv | (b.fv - {v})))
    R['equality'] = lambda u, n, a, b: u.run('equality', b, a) if a.op == 'const' and b.op != 'const' else None
    def where(u, n, C, b, v):
        """members that are coloured cells: keep or drop one colour"""
        if kname(T[n.args[0].id]) != 'thing': return None
        neg = b.op == 'flip'; s = same(b.args[0] if neg else b, None)
        if s and s[0].args[0] is C and v not in s[1].fv: return u.g.make('dropcolor' if neg else 'keepcolor', (C, s[1]))
    R['where'] = where
    loops = {'item', 'instep', 'each', 'column', 'valmax', 'valmin', 'zip'}
    def pair(u, n, a, b):
        z = u.zip(a, b)
        if all(c.op in loops for c, _ in use.get(n.id, ())): return z
        return u.over('each', z, C1(lambda e: e))
    R['pair'] = pair
    def each(u, n, C, b, v):
        """places or coloured cells found one by one are put on one paper when a step needs them together"""
        m = C if b.op == 'item' and b.args[0] is C and b.data == v[1] and C.op != 'zip' else u.g.make('each', (C, b), v, fv=C.fv | (b.fv - {v}))
        if m is C: return m
        if kname(T[n.id]) in ('cells', 'thing') and any(not (c.op in ('item', 'zip', 'pair', 'merge', 'gather', 'asset', 'initset') and c.op != 'initset' or c.op in REDUCE and i == 0) for c, i in use.get(n.id, ())): return u.g.make('gather', (m,))
        return m
    R['each'] = each
    def asset(u, n, x):
        if x.op in ('gather', 'asset'): return x
        if x.op == 'column' and kname(T[n.id]) in ('cells', 'thing') and any(not (c.op in ('item', 'instep', 'zip', 'pair', 'merge', 'gather', 'asset') or c.op in REDUCE and i == 0) for c, i in use.get(n.id, ())): return u.g.make('gather', (x,))
    R['asset'] = asset
    R['multiply'] = (lambda old: lambda u, n, a, b: u.g.make('choose', (a, b, u.const(0))) if T[n.args[0].id] == 'yes/no' and kname(K.get((n.id, 1), T[n.args[1].id])).startswith('number') else u.g.make('choose', (b, a, u.const(0))) if T[n.args[1].id] == 'yes/no' and kname(K.get((n.id, 0), T[n.args[0].id])).startswith('number') else old(u, n, a, b))(R['multiply'])
    def patch(op, places):
        """an ordered list of places, or two of them, given to a step that wants cells"""
        old = R.get(op)
        def r(u, n, *a):
            a = list(a)
            for i in places:
                t = T[n.args[i].id]
                if t is not None and t[0] in ('list', 'pair') and kname(t) != 'pair' and kname(t[1]) in ('pair', 'coloured cell'):
                    a[i] = u.g.make('asset' if a[i].op in ('merge', 'order', 'where', 'astuple') else 'gather', (a[i],)) if a[i].op != 'gather' else a[i]
            return old(u, n, *a) if old else u.g.make(op, tuple(a), n.data)
        return r
    def blind(op, places):
        old = R.get(op)
        def r(u, n, *a):
            a = [x.args[0] if i in places and x.op == 'toindices' else x for i, x in enumerate(a)]
            return old(u, n, *a) if old else u.g.make(op, tuple(a), n.data)
        return r
    for op, places in BLIND.items(): R[op] = blind(op, places)
    for op, places in {**BLIND, 'shift': (0,), 'normalize': (0,), 'paint': (1,), 'fill': (2,), 'underpaint': (1,), 'turn': (0,)}.items(): R[op] = patch(op, places)
    old = R['toindices']
    R['toindices'] = lambda u, n, x: old(u, n, x) if kname(T[n.args[0].id]) not in ('cells', 'places in order') else x
    return R
# ---- longer words said with shorter ones
def E_(f): return lambda u, n, *a: f(u, *a)
c = lambda u, v: u.const(v)
run = lambda u, *a: u.run(*a)
EXPAND = {
 'even': E_(lambda u, x: u.run('equality', u.run('multiply', u.run('divide', x, c(u, 2)), c(u, 2)), x)),
 'crement': E_(lambda u, x: u.run('add', x, u.run('sign', x))),
 'shape': E_(lambda u, x: u.run('astuple', u.run('height', x), u.run('width', x))),
 'ulcorner': E_(lambda u, x: u.run('astuple', u.run('uppermost', x), u.run('leftmost', x))),
 'urcorner': E_(lambda u, x: u.run('astuple', u.run('uppermost', x), u.run('rightmost', x))),
 'llcorner': E_(lambda u, x: u.run('astuple', u.run('lowermost', x), u.run('leftmost', x))),
 'lrcorner': E_(lambda u, x: u.run('astuple', u.run('lowermost', x), u.run('rightmost', x))),
 'height': E_(lambda u, x: u.run('add', u.run('subtract', u.run('lowermost', x), u.run('uppermost', x)), c(u, 1))),
 'width': E_(lambda u, x: u.run('add', u.run('subtract', u.run('rightmost', x), u.run('leftmost', x)), c(u, 1))),
 'center': E_(lambda u, x: u.run('add', u.run('ulcorner', x), u.run('divide', u.run('shape', x), c(u, 2)))),
 'centerofmass': E_(lambda u, x: u.run('divide', u.run('add', u.run('ulcorner', x), u.run('lrcorner', x)), c(u, 2))),
 'corners': E_(lambda u, x: u.run('combine', u.run('combine', u.run('initset', u.run('ulcorner', x)), u.run('initset', u.run('urcorner', x))), u.run('combine', u.run('initset', u.run('llcorner', x)), u.run('initset', u.run('lrcorner', x))))),
 'normalize': E_(lambda u, x: u.run('shift', x, u.run('multiply', u.run('ulcorner', x), c(u, -1)))),
 'subgrid': E_(lambda u, p, g: u.run('crop', g, u.run('ulcorner', p), u.run('shape', p))),
 'trim': E_(lambda u, g: u.run('crop', g, c(u, (1, 1)), u.run('add', u.run('shape', g), c(u, -2)))),
 'tophalf': E_(lambda u, g: u.run('first', u.g.make('split', (g, c(u, 2), c(u, Fn(8)))))),
 'bottomhalf': E_(lambda u, g: u.run('last', u.g.make('split', (g, c(u, 2), c(u, Fn(8)))))),
 'lefthalf': E_(lambda u, g: u.run('first', u.g.make('split', (g, c(u, 2), c(u, Fn(9)))))),
 'righthalf': E_(lambda u, g: u.run('last', u.g.make('split', (g, c(u, 2), c(u, Fn(9)))))),
 'fill': E_(lambda u, g, k, p: u.run('paint', g, u.run('recolor', k, p))),
 'underfill': E_(lambda u, g, k, p: u.run('fill', g, k, u.run('intersection', u.run('toindices', p), u.run('ofcolor', g, u.run('mostcolor', g))))),
 'underpaint': E_(lambda u, g, o: u.run('paint', u.run('paint', g, o), u.run('dropcolor', u.run('asobject', g), u.run('mostcolor', g)))),
 'cover': E_(lambda u, g, p: u.run('fill', g, u.run('mostcolor', g), p)),
 'move': E_(lambda u, g, o, d: u.run('paint', u.run('cover', g, o), u.run('shift', o, d))),
 'replace': E_(lambda u, g, a, b: u.run('fill', g, b, u.run('ofcolor', g, a))),
 'switch': E_(lambda u, g, a, b: u.run('fill', u.run('fill', g, b, u.run('ofcolor', g, a)), a, u.run('ofcolor', g, b))),
 'cellwise': E_(lambda u, a, b, k: u.run('paint', u.run('canvas', k, u.run('shape', a)), u.run('intersection', u.run('asobject', a), u.run('asobject', b)))),
 'colorcount': E_(lambda u, x, k: u.run('size', u.run('ofcolor', x, k))),
 'numcolors': E_(lambda u, x: u.run('size', u.run('palette', x))),
 'colorfilter': E_(lambda u, C, k: u.over('where', C, C1(lambda e: u.run('equality', u.run('mostcolor', e), k)))),
 'sizefilter': E_(lambda u, C, k: u.over('where', C, C1(lambda e: u.run('equality', u.run('size', e), k)))),
 'extract': lambda u, n, C, b, v: u.run('first', u.g.make('where', (C, b), v, fv=C.fv | (b.fv - {v}))),
 'other': E_(lambda u, C, v: u.run('first', u.run('difference', C, u.run('initset', v)))),
 'vline': E_(lambda u, p: u.run('both', u.run('equality', u.run('width', p), c(u, 1)), u.run('equality', u.run('height', p), u.run('size', p)))),
 'hline': E_(lambda u, p: u.run('both', u.run('equality', u.run('height', p), c(u, 1)), u.run('equality', u.run('width', p), u.run('size', p)))),
 'adjacent': E_(lambda u, a, b: u.run('equality', u.run('manhattan', a, b), c(u, 1))),
 'portrait': E_(lambda u, p: u.run('greater', u.run('height', p), u.run('width', p))),
 'delta': E_(lambda u, p: u.run('difference', u.run('backdrop', p), u.run('toindices', p))),
 'bordering': E_(lambda u, p, g: u.run('greater', u.run('size', u.run('intersection', u.run('toindices', p), u.g.make('outline', (u.run('asobject', g), c(u, 0))))), c(u, 0))),
 'position': E_(lambda u, a, b: u.run('sign', u.run('subtract', u.run('center', b), u.run('center', a)))),
 'hmatching': E_(lambda u, a, b: u.run('greater', u.run('size', u.run('intersection', u.over('each', u.run('toindices', a), C1(lambda e: u.run('first', e))), u.over('each', u.run('toindices', b), C1(lambda e: u.run('first', e))))), c(u, 0))),
 'vmatching': E_(lambda u, a, b: u.run('greater', u.run('size', u.run('intersection', u.over('each', u.run('toindices', a), C1(lambda e: u.run('last', e))), u.over('each', u.run('toindices', b), C1(lambda e: u.run('last', e))))), c(u, 0))),
 'ineighbors': E_(lambda u, x: u.run('corners', u.g.make('outline', (u.run('initset', x), c(u, 1))))),
 'dneighbors': E_(lambda u, x: u.run('difference', u.g.make('outline', (u.run('initset', x), c(u, 1))), u.run('ineighbors', x))),
 'intersection': E_(lambda u, a, b: u.run('difference', a, u.run('difference', a, b))),
 'both': E_(lambda u, a, b: u.g.make('choose', (a, b, c(u, False)))),
 'either': E_(lambda u, a, b: u.g.make('choose', (a, c(u, True), b))),
 'flip': E_(lambda u, a: u.g.make('choose', (a, c(u, False), c(u, True)))),
 'subtract': E_(lambda u, a, b: u.run('add', a, u.run('multiply', b, c(u, -1)))),
 'contained': E_(lambda u, v, C: u.run('greater', u.run('size', u.over('where', C, C1(lambda e: u.run('equality', e, v)))), c(u, 0))),
 'shoot': E_(lambda u, p, d: u.run('connect', p, u.run('add', p, u.run('multiply', d, c(u, 42))))),
 'hfrontier': E_(lambda u, p: u.run('connect', u.run('astuple', u.run('first', p), c(u, 0)), u.run('astuple', u.run('first', p), c(u, 29)))),
 'vfrontier': E_(lambda u, p: u.run('connect', u.run('astuple', c(u, 0), u.run('last', p)), u.run('astuple', c(u, 29), u.run('last', p)))),
 'index': E_(lambda u, g, p: u.run('mostcolor', u.run('toobject', u.run('initset', p), g))),
 'palette': E_(lambda u, x: u.over('each', u.g.make('things', (x,), ('anywhere', True, True)), C1(lambda e: u.run('mostcolor', e)))),
 'upscale': E_(lambda u, x, k: u.run('hupscale', u.run('vupscale', x, k), k)),
 'product': E_(lambda u, a, b: u.g.make('gather', (u.run('merge', u.over('each', b, C1(lambda j: u.over('each', a, C1(lambda i: u.run('astuple', i, j)))))),))),
 'minimum': E_(lambda u, x: u.run('first', u.over('order', x, C1(lambda e: e)))),
 'maximum': E_(lambda u, x: u.run('last', u.over('order', x, C1(lambda e: e)))),
 'dropcolor': E_(lambda u, x, k: u.run('difference', x, u.g.make('keepcolor', (x, k)))),
 'keepcolor': E_(lambda u, x, k: u.run('recolor', k, u.run('ofcolor', x, k))),
 'square': E_(lambda u, p: u.run('both', u.run('equality', u.run('height', p), u.run('width', p)), u.run('equality', u.run('size', p), u.run('multiply', u.run('height', p), u.run('width', p))))),
 'compress': None, 'mostcolor': None,
}
EXPAND = {k: v for k, v in EXPAND.items() if v}
# ---- the functions of the new names
def outline(p, n):
    if len(p) == 0: return frozenset() if n == 0 else ERR
    if isinstance(p, tuple): p = dsl.asindices(p)
    a, b, x, y = dsl.uppermost(p) - n, dsl.leftmost(p) - n, dsl.lowermost(p) + n, dsl.rightmost(p) + n
    a, x, b, y = min(a, x), max(a, x), min(b, y), max(b, y)
    return frozenset([(i, j) for i in (a, x) for j in range(b, y + 1)] + [(i, j) for i in range(a, x + 1) for j in (b, y)])
def new_table(seq=ordered.reading):
    T = ordered.table(seq) if seq is not ordered.reading else dict(ordered.READING)
    def asthing(x): return dsl.asobject(x) if isinstance(x, tuple) and x and isinstance(x[0], tuple) and type(x[0][0]) is int and not (len(x) == 2 and type(x[0]) is int) else x
    for k in ('mostcolor', 'leastcolor'): f0 = T[k]; T[k] = lambda x, f0=f0: f0(x) if len(x) else None
    T['cross'] = None; T['outline'] = outline; T['gather'] = lambda x: frozenset(x); T['keepcolor'] = lambda x, k: frozenset(e for e in x if e[0] == k); T['dropcolor'] = lambda x, k: frozenset(e for e in x if e[0] != k)
    of = T['ofcolor']; T['ofcolor'] = lambda g, k: of(g, k) if isinstance(g, tuple) else frozenset(p for v, p in g if v == k)
    bd = T['backdrop']; T['backdrop'] = lambda p: dsl.asindices(p) if isinstance(p, tuple) else bd(p)
    for k in ('uppermost', 'leftmost'): f = T[k]; T[k] = lambda p, f=f: 0 if isinstance(p, tuple) else f(p)
    f1 = T['lowermost']; T['lowermost'] = lambda p: len(p) - 1 if isinstance(p, tuple) else f1(p)
    f2 = T['rightmost']; T['rightmost'] = lambda p: len(p[0]) - 1 if isinstance(p, tuple) else f2(p)
    part, fg, obj = T['partition'], T['fgpartition'], T['objects']; T['things'] = None
    T['_things'] = lambda x, how, uni, bg: (part(x) if bg else fg(x)) if how == 'anywhere' else obj(x, uni, how == 'corner', not bg)
    hu = T['hupscale']; vu = T['vupscale']
    def enl(p, a, b):
        if not p: return p
        i0, j0 = dsl.ulcorner(p); return frozenset((v, (i0 + (i - i0) * a + x, j0 + (j - j0) * b + y)) for v, (i, j) in p for x in range(a) for y in range(b))
    T['hupscale'] = lambda g, k: hu(g, k) if isinstance(g, tuple) else enl(g, 1, k)
    T['vupscale'] = lambda g, k: vu(g, k) if isinstance(g, tuple) else enl(g, k, 1)
    return T
NEW = new_table()
def attr_calls(n, f):
    """nodes that carry their attributes in data"""
    if n.op == 'things': return lambda x: f['_things'](x, *n.data)
# ---- more words that can be said with others (each tested like the ones above)
def _sign(u, n, x):
    one = lambda y: u.g.make('choose', (u.run('greater', y, c(u, 0)), c(u, 1), u.g.make('choose', (u.run('greater', c(u, 0), y), c(u, -1), c(u, 0)))))
    pair = any(p == 'pair' for p in (TYPES.get(n.id),)); return u.run('astuple', one(u.run('first', x)), one(u.run('last', x))) if pair else one(x)
TYPES = {}
def _gravitate(u, a, b):
    d = u.run('subtract', u.run('center', b), u.run('center', a)); z = c(u, 0)
    way = u.g.make('choose', (u.run('vmatching', a, b), u.node(u.do_astuple(u.do_first(d), z)), u.node(u.do_astuple(z, u.do_last(d)))))
    return u.run('multiply', u.run('sign', way), u.run('add', u.run('manhattan', a, b), c(u, -1)))
def _joined(axis):
    def f(u, a, b):
        at = u.do_astuple(c(u, 0), u.run('width', a)) if axis else u.do_astuple(u.run('height', a), c(u, 0))
        size = u.do_astuple(u.run('height', a), u.run('add', u.run('width', a), u.run('width', b))) if axis else u.do_astuple(u.run('add', u.run('height', a), u.run('height', b)), u.run('width', a))
        return u.run('paint', u.run('paint', u.run('canvas', c(u, 0), size), u.run('asobject', a)), u.run('shift', u.run('asobject', b), at))
    return f
def _count(pick): return lambda u, C: u.over(pick, C, C1(lambda v: u.run('size', u.over('where', C, C1(lambda w: u.run('equality', w, v))))))
def _pick(which): return lambda u, n, C, b, v: u.run('first', u.g.make('where', (C, u.run('equality', b, u.run(which, u.g.make('each', (C, b), v, fv=C.fv | (b.fv - {v}))))), v, fv=C.fv | (b.fv - {v})))
EXPAND.update({'sign': _sign, 'gravitate': E_(_gravitate), 'hconcat': E_(_joined(1)), 'vconcat': E_(_joined(0)), 'mostcommon': E_(_count('argmax')), 'leastcommon': E_(_count('argmin')),
 'argmax': _pick('maximum'), 'argmin': _pick('minimum'),
 'leastcolor': E_(lambda u, x: u.run('mostcolor', u.over('argmin', u.g.make('things', (x,), ('anywhere', True, True)), C1(lambda e: u.run('size', e))))),
 'toobject': E_(lambda u, p, g: u.over('where', u.run('asobject', g), C1(lambda e: u.run('contained', u.run('last', e), p)))),
})
FAMILY = {'things': 'find things', 'uppermost': 'side of', 'lowermost': 'side of', 'leftmost': 'side of', 'rightmost': 'side of', 'ulcorner': 'corner of', 'urcorner': 'corner of', 'llcorner': 'corner of', 'lrcorner': 'corner of',
 'height': 'extent', 'width': 'extent', 'shape': 'size of', 'hconcat': 'join', 'vconcat': 'join', 'vline': 'is a line', 'hline': 'is a line', 'hmatching': 'share a row', 'vmatching': 'share a row', 'hfrontier': 'whole line through', 'vfrontier': 'whole line through',
 'hperiod': 'period', 'vperiod': 'period', 'hupscale': 'enlarge', 'vupscale': 'enlarge', 'upscale': 'enlarge both ways', 'mostcolor': 'commonest colour', 'leastcolor': 'rarest colour', 'mostcommon': 'commonest of a list', 'leastcommon': 'commonest of a list',
 'maximum': 'largest number', 'minimum': 'largest number', 'argmax': 'take the largest', 'argmin': 'take the largest', 'tophalf': 'half', 'bottomhalf': 'half', 'lefthalf': 'half', 'righthalf': 'half', 'first': 'first or last', 'last': 'first or last', 'astuple': 'make a pair',
 'dneighbors': 'four neighbours', 'ineighbors': 'four neighbours', 'outline': 'frame', 'backdrop': 'filled box', 'merge': 'put together', 'gather': 'put together', 'keepcolor': 'sift by colour', 'dropcolor': 'sift by colour', 'combine': 'union', 'where': 'take where', 'extract': 'take the one where',
 'ofcolor': 'cells of colour', 'toobject': 'lift', 'toindices': 'without colours', 'recolor': 'colour it', 'shift': 'move by', 'normalize': 'move to the corner', 'subgrid': 'cut out', 'connect': 'line between', 'shoot': 'ray', 'occurrences': 'find a copy', 'interval': 'count from to', 'order': 'sort', 'dedupe': 'drop repeats',
 'choose': 'choose', 'contained': 'is in', 'size': 'how many', 'equality': 'is equal', 'greater': 'is greater', 'flip': 'not', 'both': 'and', 'either': 'or', 'canvas': 'blank picture', 'frontiers': 'full lines', 'compress': 'drop full lines', 'index': 'colour at', 'palette': 'colours of', 'numcolors': 'how many colours', 'colorcount': 'how many of a colour',
 'colorfilter': 'things of a colour', 'sizefilter': 'things of a size', 'other': 'the other', 'trim': 'cut the rim off', 'cover': 'wipe out', 'move': 'move in the picture', 'replace': 'exchange a colour', 'switch': 'swap two colours', 'cellwise': 'where two agree', 'delta': 'holes of the box', 'downscale': 'shrink', 'gravitate': 'way until it touches', 'manhattan': 'distance'}
def family(n): return FAMILY.get(n.op, n.op)
