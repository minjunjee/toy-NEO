"""The base programs of all tasks, both sources, with the ones that are right on the task's own pairs and on 95 of 100 new ones."""
import sys, pickle, multiprocessing, os
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from rules import *
import rules
from t_run0 import pairs, VS, SS, HERE
from t_rules import right
from ordered import READING
def based(k, name):
    g, o = unfold({'v': VS, 's': SS}[name][k]); return rewrite(o, base(o))[1]
def check(a):
    k, name = a
    try: o = based(k, name)
    except Exception as e: return k, name, None
    own, new = pairs(k); r = right(None, o, own + new, NEW) if False else rightg(o, own + new); n = len(own)
    return k, name, (sum(r[:n]), n, sum(r[n:]), len(new), len(steps(o)))
def rightg(o, ps, T=NEW, seq=None):
    """right answers pair by pair; the graph is found from its nodes"""
    class G: nodes = {n.id: n for n in reach(o)}
    return right(G, o, ps, T)
def expand(o, gone, most=12):
    """o with none of the ops in gone"""
    for _ in range(most):
        have = {n.op for n in reach(o)} & gone
        if not have: return o
        if 'sign' in have:
            T, _, _ = typed(o); rules.TYPES.clear(); rules.TYPES.update({n.id: kname(T[n.args[0].id]) for n in reach(o) if n.op == 'sign'})
        # one level at a time: a word whose expansion makes others goes first
        R = {op: EXPAND[op] for op in have}; o = rewrite(o, R)[1]
    return o
if __name__ == '__main__':
    todo = [(k, n) for k in sorted(VS) for n in 'vs' if n == 'v' or k in SS]
    with multiprocessing.Pool(40) as p: R = {(k, n): r for k, n, r in p.imap_unordered(check, todo)}
    pickle.dump(R, open(HERE + '/base.pkl', 'wb'))
    v = {k: r for (k, n), r in R.items() if n == 'v'}; s = {k: r for (k, n), r in R.items() if n == 's'}
    ok = lambda r: r and r[0] == r[1] and r[2] >= .95 * r[3]
    print('verifier: right on all own pairs and 95 of 100 new', sum(map(ok, v.values()) if False else [bool(ok(r)) for r in v.values()])); print('  not', {k: r for k, r in v.items() if not ok(r)})
    print('solver: own pairs', sum(bool(r and r[0] == r[1]) for r in s.values()), 'and 95 of 100 new', sum(bool(ok(r)) for r in s.values()))
    print('either', sum(bool(ok(v[k]) or ok(s.get(k))) for k in v), 'shorter solver taken', sum(bool(ok(s.get(k)) and s[k][4] < v[k][4]) for k in v))
