"""How far do words cut from OTHER training tasks write a training task? Four sizes of a word.

Only the 400 training tasks' verifiers (hand-written, RE-ARC) are read. Nothing of the evaluation set.
"""
import ast, json, random, statistics as st, sys
from collections import Counter, defaultdict
D = '/data/minjun_dev/toy-NEO/arc/re-arc'
sys.path.insert(0, D)
import dsl, verifiers
src = open(D + '/verifiers.py').read()
CONST = {n for n in dir(dsl) if n.isupper()}
COL = 'colour'
def kind(v):
    if callable(v): return 'fn'
    if isinstance(v, bool): return 'yes/no'
    if isinstance(v, int): return 'number'
    if isinstance(v, tuple):
        if v and isinstance(v[0], tuple) and v[0] and all(isinstance(r, tuple) and r and isinstance(r[0], int) for r in v) and len({len(r) for r in v}) == 1:
            return 'grid'
        if len(v) == 2 and all(isinstance(a, int) for a in v): return 'pair'
        return 'list'
    if isinstance(v, frozenset):
        if not v: return 'set'
        e = next(iter(v))
        if isinstance(e, frozenset): return 'things'
        if isinstance(e, tuple) and len(e) == 2 and isinstance(e[1], tuple): return 'thing'
        if isinstance(e, tuple) and len(e) == 2: return 'cells'
        return 'set'
    return type(v).__name__
def example(k):
    p = json.load(open(f'{D}/re_arc/tasks/{k}.json'))
    return [tuple(map(tuple, q['input'])) for q in p[:4]]
tasks = {}
for f in ast.parse(src).body:
    if not (isinstance(f, ast.FunctionDef) and f.name.startswith('verify_')): continue
    k = f.name[7:]
    lines = []
    for s in f.body:
        if isinstance(s, ast.Return): out = s.value.id if isinstance(s.value, ast.Name) else None; continue
        lines.append((s.targets[0].id, s.value))
    kinds = {'I': 'grid'}
    for grid in example(k):
        env = dict(vars(verifiers)); env['I'] = grid
        try:
            for n, e in lines:
                env[n] = eval(compile(ast.Expression(e), 'v', 'eval'), env)
                t = kind(env[n])
                if kinds.get(n) in (None, 'set', 'list'): kinds[n] = t
        except Exception as ex:
            continue
    tasks[k] = (lines, kinds, out)
print('verifiers', len(tasks))

def words(lines):
    c = Counter()
    for n, e in lines:
        for a in ast.walk(e):
            if isinstance(a, ast.Name) and a.id in vars(dsl) and a.id not in CONST and callable(getattr(dsl, a.id)): c[a.id] += 1
    return c
def steps(lines, kinds, out):
    """data steps: function-valued lines written into the line that uses them"""
    fn = {n: e for n, e in lines if kinds.get(n) == 'fn'}
    rows = []
    def text(e, args, konst):
        if isinstance(e, ast.Name):
            if e.id in fn: return text(fn[e.id], args, konst)
            if e.id == 'I' or (e.id.startswith('x') and e.id[1:].isdigit()):
                if e.id not in args: args.append(e.id)
                return f'<{kinds.get(e.id)}{args.index(e.id)}>'
            if e.id in CONST:
                if not konst: return e.id
                v = getattr(dsl, e.id)
                return '#' + kind(v)
            return e.id
        if isinstance(e, ast.Call):
            return text(e.func, args, konst) + '(' + ','.join(text(a, args, konst) for a in e.args) + ')'
        return ast.dump(e)
    for n, e in lines:
        if n in fn: continue
        a = []; w = text(e, a, True); full = text(e, [], False)
        inner = len([1 for x in ast.walk(ast.parse(w.replace('<', 'v_').replace('>', '').replace('#', 'c_').replace('/', '_').replace(' ', '_'))) if isinstance(x, ast.Call)])
        rows.append((n, w, full, a, inner))
    # drop dead lines
    need = {out}; keep = []
    for r in reversed(rows):
        if r[0] in need: keep.append(r); need.update(r[3])
    return keep[::-1]
def live(rows, kinds, out):
    last = {}
    for i, r in enumerate(rows):
        for a in r[3]: last[a] = i
    last[out] = len(rows)
    big = lambda n: kinds.get(n) in ('grid', 'thing', 'things', 'cells', 'set', 'list')
    m = ms = 0; have = set()
    for i, r in enumerate(rows):
        have.add(r[0]); have = {h for h in have if last.get(h, -1) > i}
        m = max(m, sum(big(h) for h in have)); ms = max(ms, sum(not big(h) for h in have))
    return m, ms
W = {k: words(t[0]) for k, t in tasks.items()}
G = {k: steps(*t) for k, t in tasks.items()}
L = {k: live(G[k], tasks[k][1], tasks[k][2]) for k in tasks}


def cover(name, uses):
    """uses: task -> list of words of its program"""
    n = Counter(); [n.update(set(u)) for u in uses.values()]
    full = sum(all(n[w] > 1 for w in set(u)) for u in uses.values())
    one = sum(sum(n[w] == 1 for w in set(u)) <= 1 for u in uses.values())
    parts = sum(n[w] > 1 for u in uses.values() for w in u) / sum(len(u) for u in uses.values())
    rng = random.Random(0); ks = sorted(uses); got = []; gp = []
    for _ in range(50):
        rng.shuffle(ks); a = set(w for k in ks[100:] for w in uses[k])
        got.append(st.mean(all(w in a for w in uses[k]) for k in ks[:100])); gp.append(sum(w in a for k in ks[:100] for w in uses[k]) / sum(len(uses[k]) for k in ks[:100]))
    ln = [len(u) for u in uses.values()]
    print(f'{name:34s} words {len(n):5d}  in 2+ tasks {sum(v > 1 for v in n.values()):4d} | length median {st.median(ln):5.1f} p90 {sorted(ln)[int(.9*len(ln))]:3d} max {max(ln):3d} | leave one out: steps {100*parts:5.1f} tasks {100*full/len(uses):5.1f} (at most one new {100*one/len(uses):5.1f}) | 300 tasks write 100 others: steps {100*st.mean(gp):5.1f} tasks {100*st.mean(got):5.1f}')
    return n
n0 = cover('DSL functions', {k: list(w.elements()) for k, w in W.items()})
n1 = cover('data steps, constants open', {k: [r[1] for r in g] for k, g in G.items()})
n2 = cover('data steps, constants fixed', {k: [r[2] for r in g] for k, g in G.items()})
cover('whole solution', {k: [' ; '.join(r[1] for r in g)] for k, g in G.items()})
def table(x): c = Counter(x); return ' '.join(f'{a}:{b}' for a, b in sorted(c.items()))
print('pictures kept at once beside the input and the current one, tasks:', table(v[0] for v in L.values()))
print('numbers, pairs, yes/no kept at once, tasks:', table(v[1] for v in L.values()))
print('things a step reads:', table(len(r[3]) for g in G.values() for r in g))
print('DSL calls inside a data step:', table(min(r[4], 15) for g in G.values() for r in g))
print('kinds of what a step writes:', Counter(tasks[k][1].get(r[0]) for k, g in G.items() for r in g).most_common())
print('most common data steps'); [print(v, w[:150]) for w, v in n1.most_common(40)]

