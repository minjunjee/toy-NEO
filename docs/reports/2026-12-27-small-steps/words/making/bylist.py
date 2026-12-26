"""For lists of different size (one order of removal, found on the general and the short programs together): length, cover, kinds of papers a word takes, papers on the bench at once, papers a step takes."""
from progs import *
from shorter import tidy, general, own
from bundles import lst
from cover import cover, groups
from variants import simple, variants
import collections, statistics as st, sys
SIZES = [95, 83, 72, 66, 62, 57, 52, 48, 45, 42, 39]
def through(x):
    while x.op in FREE and x.args: x = x.args[1] if x.op in ('each', 'column') else x.args[0]
    return x
def held(o, big=None):
    """the most papers that wait on the bench at one time, the input, constants and the newest one not counted"""
    s = steps(o); last = {}; take = []
    for i, m in enumerate(s):
        ys = [through(x) for x in m.args]; take.append(sum(y.op != 'const' for y in ys))
        for y in ys:
            if y.op not in ('const', 'input', 'cur'): last[y.id] = i
    keep = [m for m in s if big is None or big[m.id]]
    at = {m.id: i for i, m in enumerate(s)}; return max((sum(last.get(m.id, -1) > i and at[m.id] < i for m in keep) for i in range(len(s))), default=0), take
def job(a):
    k, use, size = a; n = general(k) if use == 'general' else own(k); o = tidy(based(k, n)); o = tidy(expand(o, lst('both', size))) if size < 95 else o
    T, _, _ = typed(o); big = {m.id: simple(T[m.id]) in ('picture', 'marks', 'list of marks', 'list of picture') for m in steps(o)}; h, t = held(o); return k, use, size, len(steps(o)), h, held(o, big)[0], t, collections.Counter(family(m) for m in steps(o)), {tuple('list' if str(x).startswith('list') else x for x in v): c for v, c in variants(o, 'kinds').items()}
if __name__ == '__main__':
    with multiprocessing.Pool(20) as p: R = p.map(job, [(k, u, s) for s in SIZES for u in ('general', 'own') for k in sorted(VS)], chunksize=4)
    for use in ('general', 'own'):
        print(use, '| words | steps in all | median | p90 | unseen tasks whose words are all known, 300 to 100 | 40 groups left out | words with kinds of papers: how many, unseen tasks | papers waiting: median p90 max | of these pictures and marks | papers a step takes 0 1 2 3')
        for s in SIZES:
            r = [x for x in R if x[1] == use and x[2] == s]; L = sorted(x[3] for x in r); W = {x[0]: x[7] for x in r}; V = {x[0]: x[8] for x in r}; c = cover(W, 200, groups(W, 40)); cv = cover(V, 200); h = sorted(x[4] for x in r); hb = sorted(x[5] for x in r); t = collections.Counter(y for x in r for y in x[6]); z = sum(t.values())
            print(len({w for x in W.values() for w in x}), sum(L), st.median(L), L[360], f"| {c['tasks']:.2f} | {c['groups']:.1f} | {len({w for x in V.values() for w in x})} {cv['tasks']:.1f} | {st.median(h):.0f} {h[360]} {h[-1]} | {st.median(hb):.0f} {hb[360]} {hb[-1]} |", ' '.join(f'{100 * t[i] / z:.0f}' for i in range(4)), flush=True)
