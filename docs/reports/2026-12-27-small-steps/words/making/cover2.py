"""Cover of unseen tasks when a word is counted (a) alone, (b) with the kinds of paper it takes, list words blind to what the rows hold, (c) with all kinds, (d) with its fixed choices too; one program a task, or any of its right programs."""
from variants import *
import random
BLINDLIST = {'where', 'extract', 'argmax', 'argmin', 'order', 'choose', 'first', 'last', 'size', 'combine', 'cross'}
def blind(o):
    T, K, _ = typed(o); W = collections.Counter()
    for n in steps(o):
        ks = [simple(K.get((n.id, i)) if a.op == 'const' else T[a.id]) for i, a in enumerate(n.args)]
        if n.op == 'choose': ks = ['yes/no', 'any', 'any']
        elif n.op in BLINDLIST: ks = ['list' if k.startswith('list') or n.op in REDUCE and i == 0 else 'number' if i == 1 and n.op in ('argmax', 'argmin', 'order') else k for i, k in enumerate(ks)]
        W[(family(n), *ks)] += 1
    return W
def many(P, splits=200, cut=300):
    """P: task -> list of word counts of its right programs; the 300 give the words of ALL their programs"""
    ks = sorted(P); rng = random.Random(0); a, b = [], []
    for _ in range(splits):
        rng.shuffle(ks); have = {w for k in ks[:cut] for W in P[k] for w in W}; t = ks[cut:]
        a.append(sum(any(set(W) <= have for W in P[k]) for k in t) / len(t)); b.append(st.mean(max(sum(c for w, c in W.items() if w in have) / max(1, sum(W.values())) for W in P[k]) for k in t))
    n = collections.Counter(); [n.update({w for W in p for w in W}) for p in P.values()]; G = None
    return len(n), 100 * st.mean(b), 100 * st.mean(a)
if __name__ == '__main__':
    B = pickle.load(open(HERE + '/base.pkl', 'rb')); fine = lambda r: r and r[0] == r[1]
    V = {(k, n): tidy(based(k, n)) for k, n in B if B[k, n]}
    for nw, src in ((94, 'general'), (83, 'general'), (73, 'general'), (68, 'general'), (63, 'general'), (58, 'general'), (48, 'general'), (72, 'own'), (62, 'own')):
        gone = lst(src, nw); Q = {a: tidy(expand(o, gone)) for a, o in V.items()}; how = {'word': lambda o: collections.Counter(family(n) for n in steps(o)), 'kinds, lists blind': blind, 'kinds': lambda o: variants(o, 'kinds'), 'choices': lambda o: variants(o, 'choices')}
        line = f'{nw} words ({src} order)'
        for h, f in how.items():
            G = {k: [f(Q[k, 'v'])] for k in VS}; E = {k: [f(Q[k, n]) for n in 'vs' if fine(B.get((k, n)))] or [f(Q[k, 'v'])] for k in VS}
            a, b = many(G), many(E); line += f' | {h}: general {a[0]} -> {a[1]:.1f} {a[2]:.1f}; any right on own pairs {b[0]} -> {b[1]:.1f} {b[2]:.1f}'
        print(line, flush=True)
