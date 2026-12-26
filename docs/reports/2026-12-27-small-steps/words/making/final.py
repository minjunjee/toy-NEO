"""The final programs: every task said with the chosen list of words, checked against the answers and the original code. -> programs.pkl, programs.json, programs.txt"""
from progs import *
from shorter import tidy, general, own
from bundles import lst
from run0 import answer
import json, collections, statistics as st, verifiers
SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 72
def job(a):
    k, name, gone = a; o = tidy(based(k, name)); q = tidy(expand(o, gone)); own_, new = pairs(k); r = rightg(q, own_ + new); n = len(own_)
    same = None
    if name == 'v':
        class G: nodes = {m.id: m for m in reach(q)}
        same = 0
        for x, _ in own_ + new:
            try: same += answer(G, q, x, ordered.reading, NEW) == getattr(verifiers, 'verify_' + k)(x)
            except Exception: pass
    from variants import simple
    T, K, _ = typed(q); ns = reach(q); at = {m.id: i for i, m in enumerate(ns)}; kinds = ['block' if m.op == 'loop' else simple(T[m.id]) for m in ns]; ck = {f'{at[a]},{i}': simple(t) for (a, i), t in K.items()}
    return k, name, (dump(q), kinds, ck), [r[:n], r[n:]], same
def dump(o):
    """a program as plain data: [op, places of the arguments, data, loop variables], arguments first"""
    ns = reach(o); at = {n.id: i for i, n in enumerate(ns)}; v = lambda S: sorted((at[c], k) for c, k in S); rows = []
    for n in ns:
        d = n.data
        if n.op == 'const': d = (n.data[0], int(n.data[1]) if isinstance(n.data[1], (Fn, bool)) else n.data[1])
        elif n.op in REDUCE: d = (at[n.data[0]], n.data[1])
        elif n.op == 'cur': d = (n.data[0], n.data[1], tuple(v(n.data[2])))
        rows.append((n.op, tuple(at[x.id] for x in n.args), d, tuple(v(n.fv)), tuple(sorted(n.cur))))
    return rows
if __name__ == '__main__':
    gone = lst('both', SIZE); B = pickle.load(open(HERE + '/base.pkl', 'rb'))
    with multiprocessing.Pool(40) as p: R = p.map(job, [(k, n, gone) for k, n in sorted(B) if B[k, n]], chunksize=2)
    out = {}
    for k, n, (rows, kinds, ck), r, same in R: out[k, n] = dict(rows=rows, kinds=kinds, ck=ck, own=r[0], new=r[1], same=same)
    pickle.dump(out, open(HERE + '/programs_raw.pkl', 'wb')); v = {k: x for (k, n), x in out.items() if n == 'v'}
    print('list', SIZE, 'ops gone', len(gone)); allp = lambda x: len(x['own']) + len(x['new'])
    print('verifiers: same answer as the original on every pair', sum(x['same'] == allp(x) for x in v.values()), 'on 95%', sum(x['same'] >= .95 * allp(x) for x in v.values()), 'differ', {k: (x['same'], allp(x)) for k, x in v.items() if x['same'] < allp(x)})
    good = lambda x: all(x['own']) and sum(x['new']) >= .95 * len(x['new'])
    print('verifier programs right on own pairs and 95 of 100', sum(map(good, v.values())), '95 of 100 new', sum(sum(x['new']) >= .95 * len(x['new']) for x in v.values()), 'any program right on all own pairs', len({k for (k, n), x in out.items() if all(x['own'])}))
