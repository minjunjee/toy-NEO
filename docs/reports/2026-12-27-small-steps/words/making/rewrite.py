"""Writes a graph anew with other words. A rule takes the maker of the new graph and the new arguments of a node and gives the node that stands for it."""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from unfold import *
REDUCE = ('each', 'column', 'where', 'extract', 'argmax', 'argmin', 'valmax', 'valmin', 'order')
FREE = {'const', 'input', 'item', 'instep', 'column', 'zip', 'each', 'cur', 'loopout', 'initset', 'totuple', 'asset', 'asobject', 'loop'}
def rewrite(out, rules):
    """rules: {op: f(u, node, *new arguments)}; returns (graph, new output)"""
    nodes = reach(out); u = Unfold(); new = {}; meet = {}; var = {}; used = {}
    for n in nodes:
        for a in n.fv | (frozenset({n.data}) if n.op in REDUCE else frozenset()):
            meet.setdefault(a, set()).update(n.fv)
    # a loop body stands among the nodes that are reached, so 'cur' comes before its uses
    def newvar(v, C):
        if v not in var:
            bad = {var[w][1] for w in meet.get(v, ()) if w != v and w in var and var[w][0] == C.id} | {var[w][1] for w in var if v in meet.get(w, ()) and var[w][0] == C.id}
            k = 0
            while k in bad: k += 1
            var[v] = (C.id, k)
        return var[v]
    for n in nodes:
        a = [new[x.id] for x in n.args]; op = n.op
        if op == 'const': m = u.g.make('const', data=n.data, fv=frozenset(), cur=frozenset())
        elif op == 'input': m = u.I
        elif op == 'item':
            k = n.data if isinstance(n.data, int) else n.data[0]; C = a[0]; v = newvar((n.args[0].id, k), C)
            if isinstance(n.data, int): m = u.node(u.item(C, v[1]))
            else: m = u.zipitem(C, v[1], n.data[1])
        elif op == 'instep':
            X, L = a; v = newvar((n.args[1].id, n.data), L); m = u.item(L, v[1]) if X is L else u.instep(X, L, v[1])
        elif op == 'cur':
            lid, i, fv = n.data; f = frozenset(newvar(v, new[v[0]]) for v in fv); m = u.g.make('cur', (), (lid, i, tuple(sorted(f))), fv=f, cur=frozenset({lid}))
        elif op == 'loop':
            lid = n.data[0]; S = frozenset(newvar(v, new[v[0]]) for v in n.fv)
            for x in a: S |= frozenset() if x.op == 'cur' else x.fv
            m = u.g.make('loop', tuple(a), n.data, fv=S, cur=frozenset().union(*[x.cur for x in a]) - {lid})
        elif op in REDUCE:
            C, b = a; v = newvar(n.data, C); u.g.active = list(C.fv | b.fv); r = rules.get(op)
            m = r(u, n, C, b, v) if r else None
            if m is None:
                m = C if op == 'each' and b.op == 'item' and b.args[0] is C and b.data == v[1] and C.op != 'zip' and v[0] == C.id else u.g.make(op, (C, b), v, fv=C.fv | (b.fv - {v}))
        else:
            r = rules.get(op); u.g.active = list(frozenset().union(*[x.fv for x in a])); m = r(u, n, *a) if r else None
            m = u.g.make(op, tuple(a), n.data) if m is None else u.node(m)
        u.g.active = []; new[n.id] = m
    u.g.nloop = 1 + max([n.data[0] for n in nodes if n.op == 'loop'], default=-1)
    return u.g, new[out.id]
def steps(out): return [n for n in reach(out) if n.op not in FREE]
