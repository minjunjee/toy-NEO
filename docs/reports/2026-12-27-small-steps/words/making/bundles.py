"""Coarser words with a price in bits. Words are learned from 300 tasks (frequent neighbours are bundled into one more word, the small ones stay) and the programs of the other 100 are written with them.
Bits of a step: the word (by its frequency in the 300 tasks), and for every paper it takes which of the papers on the bench (log2 of their number), for every constant its value (by frequency). A bundle also pays its own definition once."""
import sys
from progs import *
from shorter import tidy, general, own, OPSOF
import collections, math, random, statistics as st
def lst(which, words_):
    """ops that are gone when the curve stands at this number of words"""
    log = pickle.load(open(HERE + f'/curve_{which}.pkl', 'rb')); gone = set()
    for e in log[1:]:
        if e[1] < words_: break
        gone |= OPSOF[e[0][2:].rsplit(' (', 1)[0]]
    return gone
def flat(o):
    """steps with their inputs: {id: (word, [slots])}; a slot is ('paper', id, step or None) or ('const', kind, value)"""
    T, K, _ = typed(o); S = {n.id: n for n in steps(o)}; out = {}
    def through(a):
        """the step that a free node stands for"""
        while a.op in ('each', 'initset', 'totuple', 'asset', 'asobject') : a = a.args[1] if a.op == 'each' else a.args[0]
        return a
    for n in S.values():
        sl = []
        for i, a in enumerate(n.args):
            b = through(a)
            if b.op == 'const': sl.append(('const', kname(K.get((n.id, i)) or T[b.id]), repr(b.data[1])))
            else:
                near = b.id in S and (b.fv == n.fv or (a.op == 'each' and len(b.fv) == len(n.fv) + 1) or (n.op in REDUCE and i == 1))
                sl.append(('paper', b.id, near))
        if n.op == 'things': sl.append(('const', 'things', repr(n.data)))
        out[n.id] = (family(n), sl)
    return out
def link(p, root):
    use = collections.Counter(s[1] for w, sl in p.values() for s in sl if s[0] == 'paper'); return [(i, j, s[1]) for i, (w, sl) in p.items() for j, s in enumerate(sl) if s[0] == 'paper' and s[2] and s[1] in p and use[s[1]] == 1 and s[1] != root]
def merge_(p, root, key, new):
    p = dict(p)
    while True:
        for i, j, x in link(p, root):
            if (p[i][0], j, p[x][0]) == key: p[i] = (new, p[i][1][:j] + p[x][1] + p[i][1][j + 1:]); del p[x]; break
        else: return p
def bits(p, W, C, nw, nc):
    b = 0; tw = sum(W.values())
    for n, (w, sl) in enumerate(p.values()):
        b += -math.log2((W[w] + .5) / (tw + .5 * nw))
        for s in sl: b += math.log2(n + 2) if s[0] == 'paper' else -math.log2((C[s[1]][s[2]] + .5) / (sum(C[s[1]].values()) + .5 * (len(C[s[1]]) + 1)))
    return b
if __name__ == '__main__':
    which = sys.argv[1]; pick = {'general': general, 'own': own}[which]; O = {k: tidy(based(k, pick(k))) for k in sorted(VS)}; rows = collections.defaultdict(list); first = {}
    def one(a):
        nw, seed = a; gone = lst(which, nw); P = {}; out = {}
        for k, o in O.items():
            q = tidy(expand(o, gone)); r = q
            while r.op in FREE and r.args: r = r.args[0]
            P[k] = (flat(q), r.id)
        ks = sorted(P); random.Random(seed).shuffle(ks); test, train = ks[:100], ks[100:]; names = []; deff = 0
        def say(m):
            W = collections.Counter(w for k in train for w, _ in P[k][0].values()); C = collections.defaultdict(collections.Counter)
            for k in train:
                for w, sl in P[k][0].values():
                    for s in sl:
                        if s[0] == 'const': C[s[1]][s[2]] += 1
            n = len(W); L = [len(P[k][0]) for k in test]; B = [bits(P[k][0], W, C, n, 0) for k in test]; Bt = sum(bits(P[k][0], W, C, n, 0) for k in train)
            out[m] = (n, st.mean(L), st.median(L), sorted(L)[90], st.mean(B), st.median(B), (Bt + deff) / 300, sum(x <= 4 for x in L), sum(x <= 8 for x in L), sum(x <= 12 for x in L))
        say(0)
        for m in range(1, 401):
            c = collections.Counter()
            for k in train: c.update({(P[k][0][i][0], j, P[k][0][x][0]) for i, j, x in link(*P[k])})
            if not c: break
            key, v = c.most_common(1)[0]
            if v < 2: break
            new = f'{key[0]}[{key[1]}:{key[2]}]'; names.append((v, new)); deff += 3 * math.log2(nw + m)
            for k in ks: P[k] = (merge_(*P[k], key, new), P[k][1])
            if m in (10, 25, 50, 100, 200, 400): say(m)
        return nw, seed, out, names
    jobs = [(n, s) for n in map(int, sys.argv[2].split(',')) for s in range(5)]
    with multiprocessing.Pool(40) as p: R = p.map(one, jobs, chunksize=1)
    for nw, seed, out, names in R:
        for m, v in out.items(): rows[nw, m].append(v)
        first.setdefault(nw, names)
    print(which, '| small words, bundles, words in all | unseen programs: mean length, median, p90 | bits a program unseen: mean, median | seen with definitions | unseen tasks of <=4 <=8 <=12 steps')
    for (nw, m), v in sorted(rows.items(), key=lambda x: (-x[0][0], x[0][1])): a = [st.mean(x) for x in zip(*v)]; print(f'{nw:3d} {m:4d} {a[0]:5.0f} | {a[1]:5.1f} {a[2]:5.1f} {a[3]:5.1f} | {a[4]:6.1f} {a[5]:6.1f} | {a[6]:6.1f} | {a[7]:.0f} {a[8]:.0f} {a[9]:.0f}')
    for nw, names in first.items(): print(nw, names[:30])
    pickle.dump((dict(rows), first), open(HERE + f'/bundles_{which}.pkl', 'wb'))
