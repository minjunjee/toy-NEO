"""Takes one word after another out of the list, always the one that costs the fewest extra steps. -> curve.pkl"""
import sys
from progs import *
import collections, random, statistics as st, time
B = pickle.load(open(HERE + '/base.pkl', 'rb'))
OPSOF = collections.defaultdict(set)
for op in list(EXPAND): OPSOF[FAMILY.get(op, op)].add(op)
for op, f in FAMILY.items():
    if op not in EXPAND: OPSOF[f].add(op)
CAN = {f for f, ops in OPSOF.items() if ops <= set(EXPAND)}
def words(o): return collections.Counter(family(n) for n in steps(o))
ok = lambda r: r and r[0] == r[1] and r[2] >= .95 * r[3]
def general(k):
    """the program that is right on new pairs: the verifier, or the short solution where it is right too and shorter"""
    s = B.get((k, 's')); return 's' if ok(s) and s[4] < B[k, 'v'][4] else 'v'
def own(k):
    """the shortest program right on the task's own pairs"""
    c = [(B[k, n][4], n) for n in 'vs' if B.get((k, n)) and B[k, n][0] == B[k, n][1]]; return min(c)[1] if c else 'v'
CUR, GONE = {}, set()
def tidy(o):
    from tables import split_pairs
    o = split_pairs(rewrite(o, base(o))[1]); return rewrite(o, base(o))[1]
def without(a):
    """(program key, family) -> steps of the program without it"""
    key, f = a
    try: q = tidy(expand(CUR[key], GONE | OPSOF[f])); return key, f, len(steps(q))
    except Exception as e: return key, f, None
def make(key):
    k, n, gone = key; o = tidy(based(k, n)); return tidy(expand(o, set(gone))) if gone else o
if __name__ == '__main__':
    which = sys.argv[1]
    for k in sorted(VS):
        if which in ('general', 'both'): CUR[k if which != 'both' else (k, 'general')] = tidy(based(k, general(k)))
        if which in ('own', 'both'): CUR[k if which != 'both' else (k, 'own')] = tidy(based(k, own(k)))
    print(which, 'programs', len(CUR), 'can be taken out', len(CAN), flush=True); log = []
    def state(note):
        W = {k: words(o) for k, o in CUR.items()}; ln = sorted(sum(w.values()) for w in W.values()); allw = collections.Counter(); [allw.update(set(w)) for w in W.values()]
        log.append((note, len(allw), sum(ln), st.median(ln), ln[int(.9 * len(ln))], W)); print(f'{note:28s} words {len(allw):3d} steps {sum(ln):6d} median {st.median(ln):5.1f} p90 {ln[int(.9 * len(ln))]:3d}  words in one task {sum(v == 1 for v in allw.values())}', flush=True); return W
    W = state('all')
    while True:
        cand = [(k, f) for k, w in W.items() for f in w if f in CAN]
        if not cand: break
        with multiprocessing.Pool(40) as p: R = p.map(without, cand, chunksize=8)
        extra = collections.Counter(); bad = set()
        for k, f, n in R:
            if n is None: bad.add(f)
            else: extra[f] += n - sum(W[k].values())
        c_ = [(e, f) for f, e in extra.items() if f not in bad]
        if bad: print('  fails', bad)
        if not c_: break
        e, f = min(c_); GONE |= OPSOF[f]
        for k in CUR:
            if f in W[k]: CUR[k] = tidy(expand(CUR[k], GONE))
        CAN.discard(f); W = state(f'- {f} (+{e})')
        if len(log) > 75: break
    pickle.dump(log, open(HERE + f'/curve_{which}.pkl', 'wb'))
