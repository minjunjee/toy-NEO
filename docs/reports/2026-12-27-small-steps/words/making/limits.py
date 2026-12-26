"""If every paper has to be drawn on a fixed sheet, how many programs still give the right answer? Values are cut or refused after every step."""
import sys, json, multiprocessing, collections
sys.path.insert(0, __file__.rsplit('/', 2)[0]); sys.path.insert(1, __file__.rsplit('/', 1)[0])
import bench
from bench import ERR
from t_run0 import pairs
D = json.load(open(bench.HERE + '/programs.json'))
ONE = lambda e: isinstance(e, tuple) and len(e) == 2 and type(e[0]) is int
def cut(v, lo, hi):
    if isinstance(v, frozenset) and v:
        e = next(iter(v))
        if ONE(e): return frozenset(x for x in v if lo <= (x[1] if isinstance(x[1], tuple) else x)[0] < hi and lo <= (x[1] if isinstance(x[1], tuple) else x)[1] < hi)
        if isinstance(e, frozenset): return frozenset(cut(x, lo, hi) for x in v)
    return v
def onecolour(v):
    if isinstance(v, frozenset) and v and ONE(next(iter(v))) and isinstance(next(iter(v))[1], tuple):
        d = {}
        for c, p in bench.reading(v): d[p] = c                 # the last one painted stays, as in paint
        return frozenset((c, p) for p, c in d.items()) if len(d) < len(v) else v
    return v
def rule(name):
    kind, *a = name
    if kind == 'marks': return lambda op, v: cut(v, -a[0], 30 + a[0])
    if kind == 'lines': return lambda op, v: cut(v, 0, 30) if op in ('shoot', 'connect', 'hfrontier', 'vfrontier') else v
    if kind == 'number': return lambda op, v: ERR if (type(v) is int and abs(v) > a[0]) or (isinstance(v, tuple) and len(v) == 2 and type(v[0]) is int and type(v[1]) is int and max(map(abs, v)) > a[0]) else v
    if kind == 'things': return lambda op, v: ERR if isinstance(v, (frozenset, tuple)) and v and isinstance(next(iter(v)), (frozenset, tuple)) and isinstance(next(iter(next(iter(v))), None), tuple) and len(v) > a[0] else v
    if kind == 'one colour a cell': return lambda op, v: onecolour(v)
    if kind == 'picture': return lambda op, v: ERR if bench.ispic(v) and (len(v) > a[0] or len(v[0]) > a[0]) else v
    if kind == 'all': fs = [rule(x) for x in a]; return lambda op, v: __import__('functools').reduce(lambda x, f: f(op, x), fs, v)
def wrapped(name):
    r = rule(name)
    def w(op, f):
        def g(*a): return r(op, f(*a))
        return g
    return {k: w(k, f) for k, f in bench.READING.items()}
RULES = [('marks', 0), ('marks', 1), ('marks', 3), ('marks', 5), ('marks', 10), ('lines',), ('number', 30), ('number', 60), ('number', 100), ('number', 900), ('things', 30), ('things', 60), ('things', 100), ('things', 200), ('picture', 30), ('one colour a cell',), ('all', ('marks', 1), ('number', 900), ('things', 30), ('one colour a cell',), ('picture', 32)), ('all', ('marks', 5), ('number', 900), ('things', 100), ('one colour a cell',), ('picture', 40)), ('all', ('marks', 0), ('number', 900), ('things', 30), ('one colour a cell',), ('picture', 30))]
def job(a):
    k, use = a; name = D['tasks'][k]['use'][use]
    if not name: return None
    q = D['programs'][k][name]; p = bench.Program(q['rows']); own, new = pairs(k); L = own + new if use == 'general' else own; out = {}
    ref = [bench.run(p, x).answer == y for x, y in L]
    for r in RULES:
        f = wrapped(r); ok = [bench.run(p, x, funcs=f).answer == y for x, y in L]; out[r] = (sum(ok) >= .95 * sum(ref), sum(ok), sum(ref))
    return k, use, out
if __name__ == '__main__':
    with multiprocessing.Pool(40) as p: R = [x for x in p.imap_unordered(job, [(k, u) for k in sorted(D['tasks']) for u in ('general', 'short')], chunksize=2) if x]
    for use in ('general', 'short'):
        r = [x for x in R if x[1] == use]; print('==', use, len(r))
        for z in RULES:
            bad = sorted((x[2][z][1], x[0]) for x in r if not x[2][z][0]); print(z, 'still as good', len(r) - len(bad), '| share of pairs', round(100 * sum(x[2][z][1] for x in r) / sum(x[2][z][2] for x in r), 1), '| lost', [b[1] for b in bad][:10])
