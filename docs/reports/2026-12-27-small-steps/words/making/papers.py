"""What papers arise: their kinds, which of them can be drawn on a grid of 30x30, how many rows a "for each" has, how many papers must be kept at once."""
import sys, json, pickle, multiprocessing, collections, statistics as st
sys.path.insert(0, __file__.rsplit('/', 2)[0]); sys.path.insert(1, __file__.rsplit('/', 1)[0])
import bench
from bench import ERR, FREE, ROWS, WORDS
from t_run0 import pairs
D = json.load(open(bench.HERE + '/programs.json'))
def cells(v): return [e[1] if isinstance(e[1], tuple) else e for e in v]
def marks(v):
    """can this set of cells be drawn: '' or the reason why not"""
    c = cells(v)
    if not c: return ''
    if len({x for x in c}) < len(c): return 'two colours in one cell'
    a, b, x, y = min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c)
    if a >= 0 and b >= 0 and x < 30 and y < 30: return ''
    return 'over the edge, fits when moved' if x - a < 30 and y - b < 30 else 'longer than 30'
def verdict(kind, v):
    if isinstance(v, bench._Err) or v is None: return 'nothing'
    k = bench.seen(v)                                                  # where the value disagrees with the program's text, the value decides
    if k and not bench.agrees(kind, v): kind = {'marks or picture': 'picture', 'whole number': 'number'}.get(k, k)
    if kind in ('picture', 'marks', 'list of marks', 'list of picture') and len(v) == 0: return ''
    if kind == 'picture': return '' if len(v) <= 30 and len(v[0]) <= 30 else 'picture larger than 30' if len(v) and len(v[0]) else 'empty picture'
    if kind == 'marks': return marks(v)
    if kind == 'number' and isinstance(v, (int, bool)): return '' if -30 <= v <= 30 else 'number up to 100' if abs(v) <= 100 else 'number up to 900' if abs(v) <= 900 else 'number over 900'
    if kind == 'pair' and len(v) == 2: return '' if all(-30 <= x <= 30 for x in v) else 'pair with a number over 30'
    if kind in ('colour', 'yes/no', 'view', 'coloured cell'): return ''
    if kind == 'list of marks':
        if len(v) > 100: return 'list of more than 100'
        bad = [m for m in map(marks, v) if m]
        if bad: return bad[0]
        n = sum(len(set(cells(x))) for x in v); u = len({c for x in v for c in cells(x)})
        return ('more than 30 things' if len(v) > 30 else '') if u == n else 'things that overlap'
    if kind == 'list of picture': return '' if sum(len(x[0]) if x else 0 for x in v) <= 30 and max(map(len, v), default=0) <= 30 or sum(map(len, v)) <= 30 and max((len(x[0]) if x else 0 for x in v), default=0) <= 30 else 'pictures that do not fit beside each other'
    if kind == 'list of pair': return '' if len(v) <= 30 else 'list of more than 30'
    if kind in ('list of colour', 'list of number', 'list of yes/no', 'list of view'): return '' if len(v) <= 30 else 'list of more than 30'
    return 'odd kind'
def job(a):
    k, use, n = a; name = D['tasks'][k]['use'][use]; 
    if not name: return None
    q = D['programs'][k][name]; p = bench.Program(q['rows']); own, new = pairs(k); C = collections.Counter(); W = collections.Counter(); rowsn = []; live = []; takes = collections.Counter(); ex = {}
    # papers kept at once: a value (or a list in step) that a later step still needs, the input and the newest one not counted
    st_ = [m for m in p.nodes if m.op not in FREE]
    def through(x):
        while x.op in FREE and x.args: x = x.args[1] if x.op in ('each', 'column') else x.args[0]
        return x
    last = {}
    for i, m in enumerate(st_):
        for x in m.args:
            y = through(x)
            if y.op not in ('const', 'input', 'cur'): last[y.id] = i
        takes[sum(through(x).op != 'const' for x in m.args)] += 1
    held = [sum(last.get(m.id, -1) > i for m in st_[:i]) for i in range(len(st_))]; big = {'picture', 'marks', 'list of marks', 'list of picture'}
    held_big = [sum(last.get(m.id, -1) > i and q['kinds'][m.id] in big for m in st_[:i]) for i in range(len(st_))]
    for x, _ in (own + new[:n] if use == 'general' else own):
        r = bench.run(p, x)
        for s in bench.steps(r):
            m = s['node']; kd = q['kinds'][m.id]; rowsn.append(len(s['puts'])); seen = set()
            for v in s['puts'][:200]:
                z = verdict(kd, v); seen.add(z); C[kd, z] += 1 / min(200, len(s['puts']))
            for z in seen:
                if z and z != 'nothing': W[z, s['word']] += 1; ex.setdefault((z, s['word']), k)
    loopk = collections.Counter()
    for m in st_:
        for v in m.fv: loopk[q['kinds'][v[0]]] += 1
    return k, use, C, W, rowsn, max(held, default=0), max(held_big, default=0), takes, ex, len(st_), loopk
if __name__ == '__main__':
    with multiprocessing.Pool(40) as p: R = [x for x in p.imap_unordered(job, [(k, u, 30) for k in sorted(D['tasks']) for u in ('general', 'short')], chunksize=2) if x]
    for use in ('general', 'short'):
        r = [x for x in R if x[1] == use]; C = collections.Counter(); W = collections.Counter(); ex = {}
        T = collections.Counter(); task = collections.defaultdict(set)
        for x in r:
            C.update(x[2]); W.update(x[3]); T.update(x[7]); [ex.setdefault(a, b) for a, b in x[8].items()]
            for (kd, z), c in x[2].items():
                if z and z != 'nothing': task[z].add(x[0])
        tot = sum(C.values()); print('=====', use, 'papers put down', round(tot)); K = collections.Counter()
        for (kd, z), c in C.items(): K[kd] += c
        for kd, c in K.most_common(): print(f'{kd:22s} {100 * c / tot:5.1f}%  ', {z or 'fits': f'{100 * v / c:.1f}%' for (a, z), v in sorted(C.items(), key=lambda t: -t[1]) if a == kd})
        fit = sum(v for (a, z), v in C.items() if z in ('', 'nothing')); print('fits', round(100 * fit / tot, 2), '% of papers; programs in which some paper does not fit', {z: len(v) for z, v in sorted(task.items(), key=lambda t: -len(t[1]))}, 'any', len(set().union(*task.values())))
        print('words that put down what does not fit'); 
        for z in task: print('  ', z, [(w, c) for (a, w), c in W.most_common() if a == z][:12])
        rn = [n for x in r for n in x[4]]; rn.sort(); print('rows of a step: 1 in', round(100 * sum(n <= 1 for n in rn) / len(rn), 1), '%, median of the others', st.median([n for n in rn if n > 1]), 'p90', [n for n in rn if n > 1][int(.9 * sum(n > 1 for n in rn))], 'over 30', round(100 * sum(n > 30 for n in rn) / len(rn), 2), '% over 100', round(100 * sum(n > 100 for n in rn) / len(rn), 2), '%')
        print('papers kept at once beside the input and the newest: tasks', sorted(collections.Counter(x[5] for x in r).items())); print('  of these pictures, marks and things', sorted(collections.Counter(x[6] for x in r).items())); print('papers a step takes', sorted(T.items()))
        L = collections.Counter(); [L.update(x[10]) for x in r]; print('steps done for each member of', L.most_common(12))
