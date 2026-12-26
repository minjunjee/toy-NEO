"""Takes the higher-order glue out of a hand-written ARC solution (Hodel's verifiers or solvers).

A solution is a list of lines `x = f(a, b)` in which values may be functions. It is carried out with symbols instead of values:
functions stay on the side of this program (Clo), values become nodes of a graph. What is left is a graph of FIRST-ORDER nodes.
A function applied over a set becomes a loop variable that runs over the members of the set (op 'item'), so every node knows the
loop variables it depends on (fv). `power(f, n)` becomes a loop node with the body written once.
"""
import ast, itertools, sys
RE = '/data/minjun_dev/toy-NEO/arc/re-arc'
sys.path.insert(0, RE)
import dsl
CONST = {n: getattr(dsl, n) for n in dir(dsl) if n.isupper()}
FN = {n: getattr(dsl, n) for n in dir(dsl) if callable(getattr(dsl, n)) and hasattr(getattr(dsl, n), '__code__')}
ARITY = {n: f.__code__.co_argcount for n, f in FN.items()}

class Fn(int):
    """a named function that is kept as a value: 0..7 the eight views, 8 and 9 the two ways to split"""
    def __repr__(s): return 'fn_' + NAMED[int(s)]
NAMED = ['identity', 'rot90', 'rot180', 'rot270', 'hmirror', 'vmirror', 'dmirror', 'cmirror', 'vsplit', 'hsplit']
class Node:
    __slots__ = ('op', 'args', 'data', 'fv', 'id', 'key', 'cur')
    def __repr__(s): return show(s)
class Graph:
    def __init__(g): g.table = {}; g.nodes = []; g.active = []; g.nloop = 0
    def make(g, op, args=(), data=None, fv=None, cur=None):
        key = (op, tuple(a.id for a in args), data)
        if key in g.table: return g.table[key]
        n = Node(); n.op, n.args, n.data, n.key = op, tuple(args), data, key; n.id = len(g.nodes); g.nodes.append(n)
        n.fv = frozenset().union(*[a.fv for a in args]) if fv is None else fv
        n.cur = frozenset().union(*[a.cur for a in args]) if cur is None else cur
        g.table[key] = n; return n
class Clo:
    """a function that lives only here"""
    def __init__(s, arity, f, name=None): s.arity, s.f, s.name = arity, f, name
class Many:
    """a set or list of functions: parts are ('one', closure) or ('map', closure giving a closure, container node)"""
    def __init__(s, parts): s.parts = parts
class Tup:
    """a pair that holds at least one function, or a pair of papers inside a loop"""
    def __init__(s, a, b): s.a, s.b = a, b
class Cannot(Exception): pass

def show(n, depth=0):
    if n.op == 'const': return repr(n.data)
    if n.op == 'item': return f'v{n.args[0].id}' + ("'" * n.data if isinstance(n.data, int) else "'" * n.data[0] + '.' + 'ab'[n.data[1]])
    if n.op == 'input': return 'I'
    if n.op == 'instep': return f'{show(n.args[0])}[v{n.args[1].id}' + "'" * n.data + ']'
    return f'{n.op}#{n.id}'

class Unfold:
    def __init__(s, g=None): s.g = g or Graph(); s.I = s.g.make('input', cur=frozenset(), fv=frozenset())
    def const(s, v): return s.g.make('const', data=(type(v).__name__, v), fv=frozenset(), cur=frozenset())
    # ---- functions
    def call(s, f, *a):
        if isinstance(f, Clo): return f.f(*a)
        if isinstance(f, Node): return s.g.make('turn' if len(a) == 1 else 'split', (*[s.node(x) for x in a], f))
        raise Cannot(f'calls a value {type(f).__name__} {f}')
    def prim(s, name):
        return Clo(ARITY[name], lambda *a: s.run(name, *a), name)
    def loop_over(s, C, body):
        """a fresh variable over the members of C, body(item) -> node; returns (item, body node)"""
        if not isinstance(C, Node): raise Cannot(f'loop over {type(C).__name__}')
        k = 0
        while (C.id, k) in s.g.active: k += 1
        v = s.item(C, k); s.g.active.append((C.id, k))
        try: b = body(v)
        finally: s.g.active.pop()
        return v, b
    def item(s, C, k):
        if C.op == 'zip': return Tup(s.zipitem(C, k, 0), s.zipitem(C, k, 1))
        n = s.g.make('item', (C,), k); var = (C.id, k)
        n.fv = C.fv | {var}; return n
    def zipitem(s, C, k, side):
        n = s.g.make('item', (C,), (k, side)); n.fv = C.fv | {(C.id, k)}; return n
    def instep(s, X, L, k):
        """the member of the list X that stands beside the member of L in loop k over L"""
        n = s.g.make('instep', (X, L), k); n.fv = X.fv | L.fv | {(L.id, k)}; return n
    def var(s, v):
        while isinstance(v, Tup): v = v.a
        return (v.args[0].id, v.data if isinstance(v.data, int) else v.data[0])
    def node(s, x):
        if isinstance(x, Clo) and x.name in NAMED: return s.const(Fn(NAMED.index(x.name)))
        if isinstance(x, Many) and all(p[0] == 'one' and isinstance(p[1], Clo) and p[1].name in NAMED for p in x.parts):
            out = None
            for p in x.parts[::-1]: out = s.g.make('initset', (s.node(p[1]),)) if out is None else s.g.make('insert', (s.node(p[1]), out))
            return out
        if isinstance(x, Tup): return s.g.make('astuple', (s.node(x.a), s.node(x.b)))
        if not isinstance(x, Node): raise Cannot(f'a function where a value is needed: {type(x).__name__} {getattr(x, "name", "")}')
        return x
    def over(s, op, C, f):
        """op in each, where, argmax, ...: a word that takes a set and one value of each member"""
        v, b = s.loop_over(C, lambda e: s.call(f, e)); b = s.node(b); x = s.var(v)
        if op == 'each' and isinstance(v, Node) and b is v and C.op not in ('zip', 'cross'): return C
        return s.g.make(op, (C, b), x, fv=C.fv | (b.fv - {x}))
    # ---- the glue
    def run(s, name, *a):
        h = getattr(s, 'do_' + name, None)
        if h: return h(*a)
        return s.g.make(name, tuple(s.node(x) for x in a))
    def do_identity(s, x): return x
    def do_compose(s, f, g): return Clo(1, lambda x: s.call(f, s.call(g, x)))
    def do_chain(s, h, g, f): return Clo(1, lambda x: s.call(h, s.call(g, s.call(f, x))))
    def do_fork(s, o, a, b): return Clo(1, lambda x: s.call(o, s.call(a, x), s.call(b, x)))
    def do_matcher(s, f, t): return Clo(1, lambda x: s.run('equality', s.call(f, x), t))
    def do_rbind(s, f, y):
        n = getattr(f, 'arity', 1)
        return Clo({2: 1, 3: 2}.get(n, 3), lambda *x: s.call(f, *x, y))
    def do_lbind(s, f, y):
        n = getattr(f, 'arity', 1)
        return Clo({2: 1, 3: 2}.get(n, 3), lambda *x: s.call(f, y, *x))
    def do_power(s, f, n):
        if isinstance(n, Node) and n.op == 'const' and n.data[1] <= 1: return f
        return Clo(1, lambda x: s.repeat(f, n, x))
    def do_branch(s, c, a, b):
        if isinstance(a, Clo) or isinstance(b, Clo):
            return Clo(max(getattr(a, 'arity', 1), getattr(b, 'arity', 1)), lambda *x: s.do_branch(c, s.call(a, *x), s.call(b, *x)))
        if isinstance(a, Tup) or isinstance(b, Tup): return Tup(s.do_branch(c, s.do_first(a), s.do_first(b)), s.do_branch(c, s.do_last(a), s.do_last(b)))
        if isinstance(a, Many) or isinstance(b, Many): raise Cannot('choice between sets of functions')
        return s.g.make('choose', (s.node(c), s.node(a), s.node(b)))
    # ---- sets
    def do_apply(s, f, C):
        if isinstance(C, Many): return s.over_functions(f, C)
        if isinstance(C, Tup) and not isinstance(C.a, Node): return s.do_astuple(s.call(f, C.a), s.call(f, C.b))
        C = s.node(C); probe = s.loop_over(C, lambda e: s.call(f, e))[1]
        if isinstance(probe, (Clo, Many)): return Many([('map', f, C)])
        return s.over('each', C, f)
    def over_functions(s, f, C):
        """f on every function of a set of functions; f may give functions or values"""
        out = None
        for p in C.parts:
            if p[0] == 'one': r = s.do_initset(s.call(f, p[1]))
            else: r = s.do_apply(Clo(1, lambda e, g=p[1]: s.call(f, s.call(g, e))), p[2])
            out = r if out is None else s.do_combine(out, r)
        return out
    def do_rapply(s, F, x):
        if isinstance(F, Tup): return s.do_astuple(s.call(F.a, x), s.call(F.b, x))
        if isinstance(F, Node): return s.over('each', F, Clo(1, lambda g: s.call(g, x)))
        return s.over_functions(Clo(1, lambda g: s.call(g, x)), F)
    def do_mapply(s, f, C):
        r = s.do_apply(f, C); return s.do_merge(r)
    def do_merge(s, C):
        if isinstance(C, Many): raise Cannot('merge of functions')
        if isinstance(C, Node) and C.op == 'zip': C = s.do_pair(*C.args)
        if isinstance(C, Tup): return s.do_combine(C.a, C.b)
        return s.g.make('merge', (s.node(C),))
    def zip(s, a, b): return s.g.make('zip', (s.node(a), s.node(b)))
    def do_pair(s, a, b):
        return s.g.make('pair', (s.node(a), s.node(b)))
    def do_papply(s, f, a, b):
        def side(x):
            if isinstance(x, Many) and len(x.parts) == 1 and x.parts[0][0] == 'map': return x.parts[0][1], x.parts[0][2]
            return Clo(1, lambda e: e), x
        (g, a), (h, b) = side(a), side(b)
        return s.do_apply(Clo(1, lambda t: s.call(f, s.call(g, t.a), s.call(h, t.b))), s.zip(a, b))
    def do_mpapply(s, f, a, b): return s.do_merge(s.do_papply(f, a, b))
    def do_prapply(s, f, a, b):
        """for every j of b and every i of a"""
        a, b = s.node(a), s.node(b)
        inner = lambda j: s.over('each', a, Clo(1, lambda i: s.call(f, i, j)))
        return s.g.make('asset', (s.g.make('merge', (s.over('each', b, Clo(1, inner)),)),))
    def do_sfilter(s, C, f):
        if isinstance(C, Tup): C = s.node(C)
        return s.over('where', C, f)
    def do_mfilter(s, C, f): return s.do_merge(s.do_sfilter(C, f))
    def do_extract(s, C, f): return s.over('extract', s.node(C), f)
    def do_argmax(s, C, f): return s.over('argmax', s.node(C), f)
    def do_argmin(s, C, f): return s.over('argmin', s.node(C), f)
    def do_valmax(s, C, f): return s.over('valmax', s.node(C), f)
    def do_valmin(s, C, f): return s.over('valmin', s.node(C), f)
    def do_order(s, C, f): return s.over('order', s.node(C), f)
    def do_initset(s, x): return Many([('one', x)]) if isinstance(x, Clo) else s.g.make('initset', (s.node(x),))
    def do_insert(s, x, C):
        if (isinstance(x, Clo) or isinstance(C, Many)) and isinstance(C, Many): return Many([('one', x)] + C.parts)
        return s.g.make('insert', (s.node(x), s.node(C)))
    def do_combine(s, a, b):
        many = lambda x: x.parts if isinstance(x, Many) else [('map', Clo(1, lambda e: e), s.node(x))]
        if (isinstance(a, Many) or isinstance(b, Many)) and any(p[0] == 'map' or p[1].name not in NAMED for x in (a, b) if isinstance(x, Many) for p in x.parts): return Many(many(a) + many(b))
        return s.g.make('combine', (s.node(a), s.node(b)))
    def do_repeat(s, x, n):
        if isinstance(x, Clo) and x.name not in NAMED: return Many([('map', Clo(1, lambda e: x), s.g.make('interval', (s.const(0), n, s.const(1))))])
        return s.g.make('repeat', (s.node(x), s.node(n)))
    def do_totuple(s, x): return x if isinstance(x, Many) else s.g.make('totuple', (s.node(x),))
    def do_astuple(s, a, b):
        if isinstance(a, Node) and isinstance(b, Node) and a.op == 'const' and b.op == 'const' and type(a.data[1]) is int and type(b.data[1]) is int: return s.const((a.data[1], b.data[1]))
        return Tup(a, b)
    def do_first(s, x):
        if isinstance(x, Tup): return x.a
        if isinstance(x, Many): return s.pick(x, 0)
        if x.op == 'const' and isinstance(x.data[1], tuple): return s.const(x.data[1][0])
        if x.op == 'initset': return x.args[0]
        if x.op == 'zip': return Tup(s.do_first(x.args[0]), s.do_first(x.args[1]))
        return s.g.make('first', (x,))
    def do_last(s, x):
        if isinstance(x, Tup): return x.b
        if isinstance(x, Many): return s.pick(x, -1)
        if x.op == 'const' and isinstance(x.data[1], tuple): return s.const(x.data[1][1])
        if x.op == 'initset': return x.args[0]
        return s.g.make('last', (x,))
    def pick(s, x, k):
        p = x.parts[k]
        if len(x.parts) > 1: raise Cannot('first of several functions')
        return p[1] if p[0] == 'one' else s.call(p[1], s.run('first' if k == 0 else 'last', p[2]))
    # ---- loops
    def repeat(s, f, n, x):
        """f done n times on x; the body is written once"""
        leaves = []
        def flat(v):
            if isinstance(v, Tup): return (flat(v.a), flat(v.b))
            if not isinstance(v, Node): raise Cannot('a function goes round a loop')
            leaves.append(v); return len(leaves) - 1
        def split(v, form):
            """the value of a body in the form of the start"""
            if isinstance(form, int): out.append(s.node(v)); return
            split(s.do_first(v), form[0]); split(s.do_last(v), form[1])
        def build(form, c): return c[form] if isinstance(form, int) else Tup(build(form[0], c), build(form[1], c))
        if isinstance(x, Node) and x.op == 'astuple': x = Tup(*x.args)
        form = flat(x); n = s.node(n)
        if n.op == 'const' and n.data[1] <= 3 and s.cheap(f, x): 
            for _ in range(n.data[1]): x = s.call(f, x)
            return x
        fv = frozenset().union(n.fv, *[l.fv for l in leaves]); lid = s.g.nloop; s.g.nloop += 1
        for _ in range(6):
            cur = [s.g.make('cur', (), (lid, i, tuple(sorted(fv))), fv=fv, cur=frozenset({lid})) for i in range(len(leaves))]
            out = []; split(s.call(f, build(form, cur)), form)
            new = fv.union(*[o.fv for o in out])
            if new == fv: break
            fv = new
        else: raise Cannot('loop does not settle')
        L = s.g.make('loop', (n, *leaves, *cur, *out), (lid, len(leaves)), fv=fv, cur=frozenset().union(n.cur, *[l.cur for l in leaves], *[o.cur for o in out]) - {lid})
        res = [s.g.make('loopout', (L,), i) for i in range(len(leaves))]
        return build(form, res)
    def cheap(s, f, x):
        before = len(s.g.nodes); s.call(f, x); return len(s.g.nodes) - before <= 1

def solutions(path, prefix):
    out = {}
    for f in ast.parse(open(path).read()).body:
        if isinstance(f, ast.FunctionDef) and f.name.startswith(prefix): out[f.name[len(prefix):]] = f
    return out
def unfold(f):
    """ast of one solution -> (graph, output node)"""
    u = Unfold(); env = {'I': u.I}; sys.setrecursionlimit(20000)
    def val(n):
        if n.id in env: return env[n.id]
        if n.id in CONST: return u.const(CONST[n.id])
        if n.id in FN: return u.prim(n.id)
        raise Cannot('unknown name ' + n.id)
    for st in f.body:
        if isinstance(st, ast.Return): return u.g, u.node(env[st.value.id])
        c = st.value; env[st.targets[0].id] = u.call(val(c.func), *[val(a) for a in c.args])
def reach(out):
    """nodes needed for out, arguments first; a loop value comes after the sets that its loop variables run over"""
    seen, stack = {}, [out]
    while stack:
        n = stack.pop()
        if n.id not in seen: seen[n.id] = n; stack += n.args
    done, order, stack = set(), [], [(out, False)]
    while stack:
        n, ready = stack.pop()
        if ready:
            if n.id not in done: done.add(n.id); order.append(n)
            continue
        if n.id in done: continue
        need = n.args if n.op != 'cur' else tuple(seen[v[0]] for v in n.data[2])
        stack.append((n, True)); stack += [(a, False) for a in need if a.id not in done]
    return order
