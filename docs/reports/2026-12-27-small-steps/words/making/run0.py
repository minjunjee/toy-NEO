"""Carries out an unfolded graph with the functions of the DSL itself. Sets are run through in an order given by `seq`."""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from unfold import *
class _Err:
    def __repr__(s): return 'ERR'
ERR = _Err()
class _Gone(_Err):
    """beside a list that is longer than its neighbour: this row does not count"""
    def __repr__(s): return 'GONE'
GONE = _Gone()
TURN = [getattr(dsl, n) for n in NAMED[:8]]
F = {n: f for n, f in FN.items()}
F['turn'] = lambda x, v: TURN[v](x)
F['split'] = lambda g, n, a: (dsl.vsplit if a == 8 else dsl.hsplit)(g, n)
F['astuple'] = lambda a, b: (a, b)
F['asset'] = lambda c: frozenset(c)
F['zip'] = lambda a, b: tuple(zip(a, b))
def natural(c): return c
def _where(C, el, b): return type(C)(e for e, x in zip(el, b) if x)
def _best(el, b, pick):
    i = pick(range(len(el)), key=lambda i: b[i]) if len(el) else None
    return None if i is None else (el[i], b[i])
RED = {'each': lambda C, el, b: type(C)(b), 'column': lambda C, el, b: tuple(b), 'where': _where, 'extract': lambda C, el, b: next(e for e, x in zip(el, b) if x),
       'argmax': lambda C, el, b: _best(el, b, max)[0], 'argmin': lambda C, el, b: _best(el, b, min)[0], 'valmax': lambda C, el, b: _best(el, b, max)[1], 'valmin': lambda C, el, b: _best(el, b, min)[1],
       'order': lambda C, el, b: tuple(el[i] for i in sorted(range(len(el)), key=lambda i: b[i]))}
class Run:
    def __init__(s, I, seq=natural, funcs=F, up=None, lid=None, cur=None):
        s.I, s.seq, s.f, s.up, s.lid, s.cur = I, seq, funcs, up, lid, cur; s.g = s.up.g if up else None
        s.mem, s.fr, s.pr = {}, {}, {}
    def home(s, n):
        while s.up is not None and s.lid not in n.cur: s = s.up
        return s
    def fhome(s, S):
        while s.up is not None and not any(s.lid in s.g.nodes[v[0]].cur for v in S): s = s.up
        return s
    def rows(s, S):
        """list of keys (one number a variable) for the variables in S, and their places"""
        s = s.fhome(S)
        if S in s.fr: return s.fr[S]
        vs = sorted(S)
        if not vs: r = [()]
        else:
            v = vs[-1]; T = S - {v}; C = s.g.nodes[v[0]]; val = s.val(C); at = s.proj(T, C.fv); r = []
            for i, k in enumerate(s.rows(T)[0]):
                c = val[at[i]]
                if c is not ERR: r += [k + (j,) for j in range(len(c))]
        s.fr[S] = r, {k: i for i, k in enumerate(r)}; return s.fr[S]
    def proj(s, S, T):
        """for every row of S the row of T in it (T a part of S)"""
        s = s.fhome(S)
        if (S, T) in s.pr: return s.pr[S, T]
        r = s.rows(S)[0]
        if S == T: p = range(len(r))
        elif not T: p = [0] * len(r)
        else:
            vs = sorted(S); pos = [vs.index(v) for v in sorted(T)]; at = s.rows(T)[1]; p = [at.get(tuple(k[i] for i in pos), -1) for k in r]
        s.pr[S, T] = p; return p
    def els(s, C):
        """the members of a container node in order, row by row"""
        s = s.home(C); key = ('els', C.id)
        if key not in s.mem: s.mem[key] = [ERR if c is ERR else list(s.seq(c)) for c in s.val(C)]
        return s.mem[key]
    def val(s, n):
        s = s.home(n)
        if n.id not in s.mem: s.mem[n.id] = s.make(n)
        return s.mem[n.id]
    def make(s, n):
        op, S = n.op, n.fv
        if op == 'const': return [n.data[1]]
        if op == 'input': return [s.I]
        if op == 'cur': return s.cur[n.data[1]]
        if op == 'item':
            C = n.args[0]; el = s.els(C); k = n.data if isinstance(n.data, int) else n.data[0]; side = None if isinstance(n.data, int) else n.data[1]
            r = s.rows(S)[0]; at = s.proj(S, C.fv); pos = sorted(S).index((C.id, k)); out = [el[at[i]][x[pos]] for i, x in enumerate(r)]
            return out if side is None else [e[side] for e in out]
        if op == 'instep':
            X, L = n.args; el = s.els(X); r = s.rows(S)[0]; at = s.proj(S, X.fv); pos = sorted(S).index((L.id, n.data))
            return [ERR if el[at[i]] is ERR else el[at[i]][x[pos]] if x[pos] < len(el[at[i]]) else GONE for i, x in enumerate(r)]
        if op in RED:
            C, b = n.args; f = RED[op]; T = S | {n.data}; el, col, vc = s.els(C), s.val(b), s.val(C); nr = len(s.rows(S)[0])
            group = [[] for _ in range(nr)]; pc, pb, pg = s.proj(S, C.fv), s.proj(T, b.fv), s.proj(T, S)
            for i in range(len(pg)): group[pg[i]].append(col[pb[i]])
            out = []
            for i in range(nr):
                c = vc[pc[i]]; e, q = el[pc[i]], group[i]
                if any(x is GONE for x in q): e, q = [x for x, y in zip(e, q) if y is not GONE], [y for y in q if y is not GONE]
                if c is ERR or any(x is ERR for x in q): out.append(ERR); continue
                if len(e) > len(q): e = e[:len(q)]
                try: out.append(f(c, e, q))
                except Exception: out.append(ERR)
            return out
        if op == 'choose':
            c, a, b = [s.val(x) for x in n.args]; pc, pa, pb = [s.proj(S, x.fv) for x in n.args]
            return [c[pc[i]] if isinstance(c[pc[i]], _Err) else a[pa[i]] if c[pc[i]] else b[pb[i]] for i in range(len(pc))]
        if op == 'loop': return s.loop(n)
        if op == 'loopout': return [v[n.data] for v in s.val(n.args[0])]
        f = s.f[op] if op not in ('things', 'cross') else (lambda x, d=n.data: s.f['_things'](x, *d)) if op == 'things' else (lambda a, b, d=n.data: tuple((i, j)[d] for j in s.seq(b) for i in s.seq(a))); cols = [(s.val(a), s.proj(S, a.fv)) for a in n.args]; out = []
        for i in range(len(s.rows(S)[0])):
            a = [v[p[i]] for v, p in cols]
            if any(isinstance(x, _Err) for x in a): out.append(GONE if any(x is GONE for x in a) else ERR); continue
            try: out.append(f(*a))
            except Exception: out.append(ERR)
        return out
    def loop(s, n):
        lid, m = n.data; S = n.fv; nn = [s.val(n.args[0])[i] for i in s.proj(S, n.args[0].fv)]
        cur = [[s.val(a)[i] for i in s.proj(S, a.fv)] for a in n.args[1:1 + m]]; outs = n.args[1 + 2 * m:]; R = len(nn)
        res = [[c[i] for c in cur] for i in range(R)]; s.turns = 0
        for t in range(max([x for x in nn if x is not ERR], default=0)):
            r = Run(s.I, s.seq, s.f, s, lid, cur); new = [[r.val(o)[i] for i in r.proj(S, o.fv)] for o in outs]
            for i in range(R):
                if nn[i] is not ERR and t < nn[i]: res[i] = [c[i] for c in new]
            if new == cur: break
            cur = new
        return [ERR if nn[i] is ERR else res[i] for i in range(R)]
def answer(g, o, I, seq=natural, funcs=F):
    r = Run(I, seq, funcs); r.g = g; return r.val(o)[0]
