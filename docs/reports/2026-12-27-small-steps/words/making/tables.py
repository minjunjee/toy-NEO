"""Pairs of papers and lists of pairs are only a way to carry two things in one hand. On a bench they are two papers, or two lists in step. This pass splits them."""
from rules import *
class Table:
    """lists in step with each other; cols is a list node or a pair of cols"""
    def __init__(s, cols): s.cols = cols
def leaves(t): return [t] if isinstance(t, Node) else leaves(t[0]) + leaves(t[1])
def tmap(f, t, *o): return f(t, *o) if isinstance(t, Node) else (tmap(f, t[0], *[x[0] for x in o]), tmap(f, t[1], *[x[1] for x in o]))
def totup(t): return t if isinstance(t, Node) else Tup(totup(t[0]), totup(t[1]))
def tree(v): return (tree(v.a), tree(v.b)) if isinstance(v, Tup) else v
def heavy(t):
    """a pair type that is not a place, a size or a coloured cell"""
    return isinstance(t, tuple) and t[0] == 'pair' and kname(t) not in ('pair', 'coloured cell')
def like(a, b):
    if isinstance(a, Node) or isinstance(b, Node): return isinstance(a, Node) and isinstance(b, Node)
    return like(a[0], b[0]) and like(a[1], b[1])
def split_pairs(out):
    T, K, _ = typed(out); nodes = reach(out); u = Unfold(); new = {}; meet = {}; var = {}
    for n in nodes:
        for a in n.fv | (frozenset({n.data}) if n.op in REDUCE else frozenset()): meet.setdefault(a, set()).update(n.fv)
    def value(x):
        if isinstance(x, Table): return zipped(x.cols)
        return u.node(x)
    def zipped(t): return t if isinstance(t, Node) else u.g.make('zip', (zipped(t[0]), zipped(t[1])))
    def lead(C): return leaves(C.cols)[0] if isinstance(C, Table) else C
    def newvar(v, L):
        if v not in var:
            bad = {var[w][1] for w in meet.get(v, ()) if w != v and w in var and var[w][0] == L.id} | {var[w][1] for w in var if v in meet.get(w, ()) and var[w][0] == L.id}; k = 0
            while k in bad: k += 1
            var[v] = (L.id, k)
        return var[v]
    def items(C, v):
        if not isinstance(C, Table): return u.item(C, v[1]) if C.op != 'zip' else None
        L = lead(C); return totup(tmap(lambda X: u.item(X, v[1]) if X is L else u.instep(X, L, v[1]), C.cols))
    def red(op, C, b, v): return u.g.make(op, (C, b), v, fv=C.fv | (b.fv - {v}))
    lst = lambda x: x if x.op in ('column', 'cross', 'totuple', 'interval') else u.run('totuple', x)
    single = lambda t: Table(tmap(lambda x: lst(u.run('initset', x)), tree(t)))
    def table(x):
        """x as a table, also when it is a pair of pairs"""
        if isinstance(x, Table): return x
        if isinstance(x, Tup) and isinstance(x.a, Tup) and isinstance(x.b, Tup) and like(tree(x.a), tree(x.b)): return Table(tmap(lambda p, q: u.run('totuple', u.g.make('astuple', (p, q))), tree(x.a), tree(x.b)))
        return None
    for n in nodes:
        raw = [new[x.id] for x in n.args]; op = n.op; t = T[n.id]; m = None
        u.g.active = list(frozenset().union(*[value(x).fv if not isinstance(x, (Tup, Table)) else frozenset().union(*[y.fv for y in leaves(tree(x) if isinstance(x, Tup) else x.cols)]) for x in raw]))
        if op == 'const': m = u.g.make('const', data=n.data, fv=frozenset(), cur=frozenset())
        elif op == 'input': m = u.I
        elif op == 'cur':
            lid, i, fv = n.data; f = frozenset(newvar(v, lead(new[v[0]])) for v in fv); m = u.g.make('cur', (), (lid, i, tuple(sorted(f))), fv=f, cur=frozenset({lid}))
        elif op == 'loop':
            a = [value(x) for x in raw]; S = frozenset(newvar(v, lead(new[v[0]])) for v in n.fv)
            for x in a: S |= frozenset() if x.op == 'cur' else x.fv
            m = u.g.make('loop', tuple(a), n.data, fv=S, cur=frozenset().union(*[x.cur for x in a]) - {n.data[0]})
        elif op == 'item':
            k = n.data if isinstance(n.data, int) else n.data[0]; C = raw[0]
            if not isinstance(C, Table) and table(C): C = new[n.args[0].id] = table(C)
            if not isinstance(C, Table): C = value(C); new[n.args[0].id] = C
            v = newvar((n.args[0].id, k), lead(C)); m = items(C, v)
            if not isinstance(n.data, int): m = m.a if n.data[1] == 0 else m.b
        elif op == 'instep':
            X, L = [value(x) for x in raw]; v = newvar((n.args[1].id, n.data), L); m = u.instep(X, L, v[1])
        elif op == 'zip': m = Table((raw[0].cols if isinstance(raw[0], Table) else value(raw[0]), raw[1].cols if isinstance(raw[1], Table) else value(raw[1])))
        elif op in REDUCE:
            C, b = raw; tab = table(C) if heavy(T[n.args[0].id][1] if T[n.args[0].id] else None) or n.args[0].op == 'zip' else None
            C = tab or value(C); v = newvar(n.data, lead(C)); bs = tree(b)
            if op in ('each', 'column') and (isinstance(b, Tup) and heavy(t[1])): m = Table(tmap(lambda x: red('column', lead(C), x, v), bs))
            elif tab:
                b = value(b); L = lead(C)
                if op == 'each': m = red('column', L, b, v); m = u.run('asset', m) if t[0] == 'set' else m
                elif op == 'where': m = Table(tmap(lambda X: red('where', X, b, v), C.cols))
                elif op == 'order': m = Table(tmap(lambda X: red('order', X, b, v), C.cols))
                elif op in ('extract', 'argmax', 'argmin'): m = totup(tmap(lambda X: red(op, X, b, v), C.cols))
                else: m = red(op, value(C), b, v)
            else:
                b = value(b); m = C if op == 'each' and b.op == 'item' and b.args[0] is C and b.data == v[1] and v[0] == C.id else red(op, C, b, v)
        elif op == 'astuple' and heavy(t): m = Tup(*raw)
        elif op in ('first', 'last') and isinstance(raw[0], Tup): m = raw[0].a if op == 'first' else raw[0].b
        elif op in ('first', 'last') and isinstance(raw[0], Table): m = totup(tmap(lambda X: u.run(op, X), raw[0].cols))
        elif op == 'choose' and isinstance(raw[1], Tup) and isinstance(raw[2], Tup) and like(tree(raw[1]), tree(raw[2])): c_ = value(raw[0]); m = totup(tmap(lambda a, b: u.g.make('choose', (c_, a, b)), tree(raw[1]), tree(raw[2])))
        elif op == 'choose' and isinstance(raw[1], Table) and isinstance(raw[2], Table) and like(raw[1].cols, raw[2].cols): c_ = value(raw[0]); m = Table(tmap(lambda a, b: u.g.make('choose', (c_, a, b)), raw[1].cols, raw[2].cols))
        elif op == 'combine' and table(raw[0]) and table(raw[1]) and like(table(raw[0]).cols, table(raw[1]).cols): m = Table(tmap(lambda a, b: u.g.make('combine', (lst(a), lst(b))), table(raw[0]).cols, table(raw[1]).cols))
        elif op == 'initset' and isinstance(raw[0], Tup) and heavy(T[n.args[0].id]): m = single(raw[0])
        elif op in ('totuple', 'asset') and isinstance(raw[0], Table): m = raw[0]
        elif op == 'size' and isinstance(raw[0], Table): m = u.run('size', lead(raw[0]))
        elif op == 'merge' and isinstance(raw[0], Tup): a, b = raw[0].a, raw[0].b; m = u.g.make('combine', (value(a), value(b))); m = u.run('totuple', m) if t[0] == 'list' and kname(t) not in ('thing', 'cells') else m
        elif op == 'product' and heavy(t[1]):
            a, b = [value(x) for x in raw]; m = Table((u.g.make('cross', (a, b), 0), u.g.make('cross', (a, b), 1)))
        if m is None: m = u.g.make(op, tuple(value(x) for x in raw), n.data)
        u.g.active = []; new[n.id] = m
    u.g.nloop = 1 + max([n.data[0] for n in nodes if n.op == 'loop'], default=-1)
    return u.node(value(new[out.id]))
if __name__ == '__main__':
    from progs import *
    from shorter import tidy
    from variants import variants
    import collections, traceback
    B = pickle.load(open(HERE + '/base.pkl', 'rb'))
    def job(a):
        k, name = a; o = based(k, name); own, new = pairs(k); ps = own + new[:30]; r = rightg(o, ps)
        try: q = tidy(tidy(o)); s = rightg(q, ps); return k, name, len(steps(o)), len(steps(q)), sum(r), sum(s), sum(a and not b for a, b in zip(r, s)), variants(q, 'kinds')
        except Exception: return k, name, len(steps(o)), None, sum(r), 0, traceback.format_exc()[-400:], {}
    with multiprocessing.Pool(40) as p: R = p.map(job, [a for a in sorted(B) if B[a]], chunksize=2)
    bad = [r[:7] for r in R if r[6]]; print('programs', len(R), 'worse', len(bad)); [print(*b) for b in bad[:12]]
    print('steps before', sum(r[2] for r in R), 'after', sum(r[3] or 0 for r in R)); n = collections.Counter(); [n.update(set(r[7])) for r in R if r[1] == 'v']; print(len(n), [(' '.join(a), b) for a, b in n.most_common() if '(' in ' '.join(a)])
