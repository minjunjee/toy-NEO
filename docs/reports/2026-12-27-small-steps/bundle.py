"""Small words always stay; frequent neighbours are bundled into one more word. How short do programs of UNSEEN training tasks get?"""
import ast, random, statistics as st, sys
from collections import Counter

D = '/data/minjun_dev/toy-NEO/arc/re-arc'; sys.path.insert(0, D)
import dsl
CONST = {n for n in dir(dsl) if n.isupper()}
GLUE = {'compose', 'chain', 'rbind', 'lbind', 'fork', 'matcher', 'identity', 'power'}
progs = {}
for f in ast.parse(open(D + '/verifiers.py').read()).body:
    if not (isinstance(f, ast.FunctionDef) and f.name.startswith('verify_')): continue
    lab, kids, var = {}, {}, {'I': None}; c = [0]
    def add(e):
        if isinstance(e, ast.Name):
            if e.id in var: return var[e.id]
            if e.id in CONST: return None
            i = c[0]; c[0] += 1; lab[i] = e.id; kids[i] = []; return i
        if isinstance(e, ast.Call):
            if isinstance(e.func, ast.Name) and e.func.id not in var:
                a = [add(x) for x in e.args]; i = c[0]; c[0] += 1; lab[i] = e.func.id; kids[i] = a; return i
            a = [add(e.func)] + [add(x) for x in e.args]; i = c[0]; c[0] += 1; lab[i] = 'CALL'; kids[i] = a; return i
        return None
    for s in f.body:
        if isinstance(s, ast.Return): root = var.get(getattr(s.value, 'id', None)); continue
        var[s.targets[0].id] = add(s.value)
    seen, stack = set(), [root]
    while stack:
        x = stack.pop()
        if x is None or x in seen: continue
        seen.add(x); stack += kids[x]
    progs[f.name[7:]] = ({i: lab[i] for i in seen}, {i: kids[i] for i in seen}, root)
def uses(k):
    c = Counter(); [c.update(x for x in v if x is not None) for v in k.values()]; return c
def pairs(p):
    l, k, r = p; u = uses(k)
    return [(i, n, x) for i, v in k.items() for n, x in enumerate(v) if x is not None and u[x] == 1 and x != r]
def merge(p, key, new):
    l, k, r = dict(p[0]), {i: list(v) for i, v in p[1].items()}, p[2]
    while True:
        for i, n, x in pairs((l, k, r)):
            if (l[i], n, l[x]) == key:
                l[i] = new; k[i] = k[i][:n] + k[x] + k[i][n + 1:]; del l[x], k[x]; break
        else: return l, k, r
rows = {}
for seed in range(3):
    ks = sorted(progs); random.Random(seed).shuffle(ks); test, train = ks[:100], ks[100:]
    now = dict(progs)
    def say(m):
        L = [len(now[k][0]) for k in test]; T = [len(now[k][0]) for k in train]
        rows.setdefault(m, []).append((st.median(L), sorted(L)[90], sum(x <= 4 for x in L), sum(x <= 8 for x in L), sum(x <= 12 for x in L), st.median(T)))
    say(0)
    for m in range(1, 401):
        c = Counter()
        for k in train: c.update({(now[k][0][i], n, now[k][0][x]) for i, n, x in pairs(now[k])})
        key, v = c.most_common(1)[0]
        if v < 2: break
        new = f'({key[0]}.{key[1]}.{key[2]})'
        if seed == 0 and m <= 12: print(m, v, new)
        for k in ks: now[k] = merge(now[k], key, new)
        if m in (25, 50, 100, 200, 400): say(m)
g = [sum(1 for v in p[0].values() if v not in GLUE and v != 'CALL') for p in progs.values()]
print('words without glue (compose, fork, ...): median', st.median(g), 'p90', sorted(g)[360])
t = Counter(); [t.update(set(p[0].values())) for p in progs.values()]
print('functions by number of tasks that hold them:', {f'{a}+': sum(v >= a for v in t.values()) for a in (1, 2, 3, 5, 10, 20, 50)}, 'rare:', [w for w, v in t.items() if v <= 3])
for m, r in rows.items(): print('bundles', m, 'unseen 100 tasks: median length %.1f p90 %.1f, tasks of <=4 / <=8 / <=12 steps %.1f %.1f %.1f | seen 300 median %.1f' % tuple(st.mean(x) for x in zip(*r)))
