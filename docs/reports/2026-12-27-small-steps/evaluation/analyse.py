"""MEASUREMENT ONLY. Counts the 40 evaluation programs next to the 400 hand-written solutions of the TRAINING tasks
(re-arc/verifiers.py). Nothing here goes into any training, and no word is added because of it.

Same definitions as the lead's grain.py (words, data steps, live values) and bundle.py (tree size, glue).
Writes counts.json and programs_flat.py (the 40 programs, one call a line, in the way of verifiers.py).
"""
import ast, json, os, random, statistics as st, sys
from collections import Counter
from math import comb
H = os.path.dirname(os.path.abspath(__file__)); D = '/data/minjun_dev/toy-NEO/arc/re-arc'
sys.path[:0] = [H, D]; sys.dont_write_bytecode = True
import dsl, verifiers, check
sys.setrecursionlimit(20000)
CONST = {n for n in dir(dsl) if n.isupper()}
GLUE = {'compose', 'chain', 'rbind', 'lbind', 'fork', 'matcher', 'identity', 'power'}
LOOP = {'apply', 'mapply', 'sfilter', 'mfilter', 'extract', 'argmax', 'argmin', 'valmax', 'valmin', 'order', 'rapply', 'papply', 'mpapply', 'prapply'}
FN = {n for n in check.ALLOWED if n not in CONST}

def flat(f):
    """nested calls to lines with one call each"""
    out, ren = [], {'I': 'I'}
    def go(e):
        if isinstance(e, ast.Name): return ast.Name(ren.get(e.id, e.id), ast.Load())
        c = ast.Call(go(e.func), [go(a) for a in e.args], [])
        n = f'x{len(out)}'; out.append((n, c)); return ast.Name(n, ast.Load())
    ret = None
    for s in f.body:
        if isinstance(s, ast.Expr): continue
        v = go(s.value)
        if isinstance(s, ast.Return): ret = v.id
        else: ren[s.targets[0].id] = v.id
    return out, ret

def kind(v):  # the lead's
    if callable(v): return 'fn'
    if isinstance(v, bool): return 'yes/no'
    if isinstance(v, int): return 'number'
    if isinstance(v, tuple):
        if v and isinstance(v[0], tuple) and v[0] and all(isinstance(r, tuple) and r and isinstance(r[0], int) for r in v) and len({len(r) for r in v}) == 1: return 'grid'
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
def values(lines, grids):
    kinds = {'I': 'grid'}
    for g in grids:
        env = dict(vars(verifiers)); env['I'] = g
        try:
            for n, e in lines:
                env[n] = eval(compile(ast.fix_missing_locations(ast.Expression(e)), 'v', 'eval'), env)
                t = kind(env[n])
                if kinds.get(n) in (None, 'set', 'list'): kinds[n] = t
        except Exception: continue
    return kinds
def words(lines): return Counter(a.id for _, e in lines for a in ast.walk(e) if isinstance(a, ast.Name) and a.id in FN)
def steps(lines, kinds, out):
    fn = {n: e for n, e in lines if kinds.get(n) == 'fn'}; rows = []
    def text(e, args, konst):
        if isinstance(e, ast.Name):
            if e.id in fn: return text(fn[e.id], args, konst)
            if e.id == 'I' or (e.id.startswith('x') and e.id[1:].isdigit()):
                if e.id not in args: args.append(e.id)
                return f'<{kinds.get(e.id)}{args.index(e.id)}>'
            if e.id in CONST: return '#' + kind(getattr(dsl, e.id)) if konst else e.id
            return e.id
        return text(e.func, args, konst) + '(' + ','.join(text(a, args, konst) for a in e.args) + ')'
    def names(e):
        if isinstance(e, ast.Name): return names(fn[e.id]) if e.id in fn else ([e.id] if e.id in FN else [])
        return names(e.func) + [n for a in e.args for n in names(a)]
    for n, e in lines:
        if n in fn: continue
        a = []; rows.append((n, text(e, a, True), text(e, [], False), a, names(e)))
    need, keep = {out}, []
    for r in reversed(rows):
        if r[0] in need: keep.append(r); need.update(r[3])
    return keep[::-1]
def live(rows, kinds, out):
    last = {a: i for i, r in enumerate(rows) for a in r[3]}; last[out] = len(rows)
    big = lambda n: kinds.get(n) in ('grid', 'thing', 'things', 'cells', 'set', 'list')
    m = ms = 0; have = set()
    for i, r in enumerate(rows):
        have = {h for h in have | {r[0]} if last.get(h, -1) > i}
        m = max(m, sum(big(h) for h in have)); ms = max(ms, sum(not big(h) for h in have))
    return m, ms

train, evalu = {}, {}
for f in ast.parse(open(D + '/verifiers.py').read()).body:
    if isinstance(f, ast.FunctionDef) and f.name.startswith('verify_'):
        k = f.name[7:]; l = [(s.targets[0].id, s.value) for s in f.body if isinstance(s, ast.Assign)]
        ex = [tuple(map(tuple, q['input'])) for q in json.load(open(f'{D}/re_arc/tasks/{k}.json'))[:4]]
        train[k] = (l, values(l, ex), f.body[-1].value.id)
P, _ = check.load(); T = json.load(open(H + '/sample40.json')); T.pop('_note')
head = '"""MEASUREMENT ONLY. The 40 programs of programs.py, one call a line. Hand-written for evaluation tasks: into NO training, NO word is added because of them."""\nfrom dsl import *\n'
for k in T:
    l, r = flat(P[k]); evalu[k] = (l, values(l, [tuple(map(tuple, p['input'])) for p in T[k]['train']]), r)
    head += f'\n\ndef solve_{k}(I):\n' + ''.join(f'    {n} = {ast.unparse(e)}\n' for n, e in l) + f'    return {r}\n'
    env = dict(vars(dsl)); exec(head.split('from dsl import *\n')[1].split(f'def solve_{k}')[1].join([f'def solve_{k}', '']), env)
    assert all(env['solve_' + k](tuple(map(tuple, p['input']))) == tuple(map(tuple, p['output'])) for p in T[k]['train'])
open(H + '/programs_flat.py', 'w').write(head)

WT, WE = ({k: words(v[0]) for k, v in s.items()} for s in (train, evalu))
GT, GE = ({k: steps(*v) for k, v in s.items()} for s in (train, evalu))
q = lambda x, p: sorted(x)[min(len(x) - 1, int(p * len(x)))]
def line(name, a, b): print(f'{name:58s} training 400: median {st.median(a):5.1f} mean {st.mean(a):5.1f} p90 {q(a,.9):3d} max {max(a):3d} | evaluation 40: median {st.median(b):5.1f} mean {st.mean(b):5.1f} p90 {q(b,.9):3d} max {max(b):3d}')
line('function names in a program, with glue', [sum(w.values()) for w in WT.values()], [sum(w.values()) for w in WE.values()])
ng = lambda w: sum(v for n, v in w.items() if n not in GLUE)
line('function names in a program, without glue', [ng(w) for w in WT.values()], [ng(w) for w in WE.values()])
line('lines (one call each)', [len(v[0]) for v in train.values()], [len(v[0]) for v in evalu.values()])
line('different functions in a program', [len(w) for w in WT.values()], [len(w) for w in WE.values()])
line('data steps', [len(g) for g in GT.values()], [len(g) for g in GE.values()])
LT, LE = ({k: live(G[k], s[k][1], s[k][2]) for k in s} for G, s in ((GT, train), (GE, evalu)))
line('papers with pictures/things alive at once', [v[0] for v in LT.values()], [v[0] for v in LE.values()])
line('numbers/pairs/yes-no alive at once', [v[1] for v in LT.values()], [v[1] for v in LE.values()])

n = Counter(); [n.update(set(w)) for w in WT.values()]
e = Counter(); [e.update(set(w)) for w in WE.values()]
print('\nfunctions of the DSL', len(FN), 'used by the training solutions', len(n), 'by the 40', len(e), '| by the 40 and never by a training solution:', [w for w in e if w not in n])
print('function: programs of the 40 that hold it / training solutions that hold it'); print('  ' + ', '.join(f'{w} {c}/{n[w]}' for w, c in e.most_common()))
print('rarest function of each program (training solutions that hold it):'); rare = {k: min((n[w], w) for w in WE[k]) for k in WE}
print('  ' + ', '.join(f'{k}:{w} {c}' for k, (c, w) in sorted(rare.items(), key=lambda x: x[1])))
for t in (1, 2, 3, 5, 10, 20, 50): a = {w for w in n if n[w] >= t}; print(f'  only functions that stand in {t}+ training solutions: {len(a):3d} words write {sum(set(w) <= a for w in WE.values()):2d} of 40')
rng = random.Random(0); ks = sorted(WT)
for m in (100, 200, 300, 400):
    got, wn = [], []
    for _ in range(50):
        a = set(w for k in rng.sample(ks, m) for w in WT[k]); wn.append(len(a)); got.append(sum(set(w) <= a for w in WE.values()))
    print(f'  words of {m} random training solutions (50 draws): {st.mean(wn):5.1f} words write {st.mean(got):4.1f} of 40 (min {min(got)})')
for name, i in (('data steps, constants open', 1), ('data steps, constants fixed', 2)):
    a = {r[i] for g in GT.values() for r in g}; hit = {k: [r[i] in a for r in g] for k, g in GE.items()}
    print(f'{name}: {len(a)} words from 400 training solutions; steps of the 40 that are among them {100*sum(map(sum, hit.values()))/sum(map(len, hit.values())):.1f}%, programs fully written {sum(all(h) for h in hit.values())} of 40; new steps in a program: median {st.median(sum(not x for x in h) for h in hit.values())}, table {sorted(Counter(sum(not x for x in h) for h in hit.values()).items())}')
new = Counter(r[1] for g in GE.values() for r in g if r[1] not in {r[1] for g in GT.values() for r in g})
print('kinds of the new steps: with a function as argument', sum(v for t, v in new.items() if any(w + '(' in t for w in GLUE) or any(f'{w}(' in t for w in LOOP)), 'plain', [t for t in new if not (any(w + '(' in t for w in GLUE) or any(f'{w}(' in t for w in LOOP))])
for name, G in (('training', GT), ('evaluation', GE)):
    inner = [sum(max(0, len([w for w in r[4] if w not in GLUE]) - 1) for r in g) for g in G.values()]; tot = [sum(len([w for w in r[4] if w not in GLUE]) for r in g) for g in G.values()]
    nest = [max([sum(w in LOOP for w in r[4]) for r in g] or [0]) for g in G.values()]
    print(f'{name}: small steps without glue that stand INSIDE a function argument (for each, where): {100*sum(inner)/sum(tot):.1f}% ; most "for each/where" words in one data step, programs: {sorted(Counter(nest).items())}; data step reads: {sorted(Counter(len(r[3]) for g in G.values() for r in g).items())}')
print('what a data step writes, 40 programs:', Counter(evalu[k][1].get(r[0]) for k, g in GE.items() for r in g).most_common())

N = 40; good = 40
low2 = .025 ** (1 / N); low1 = .05 ** (1 / N)
def least(alpha):
    for K in range(400, 39, -1):
        if comb(K, 40) / comb(400, 40) < alpha: return K + 1
print(f'\n40 of 40: Clopper-Pearson two-sided 95% [{100*low2:.1f}, 100], one-sided 95% from {100*low1:.1f}; over the finite 400: at least {least(.025)} of 400 (two-sided), {least(.05)} (one-sided)')
print('tasks needed without a single failure to say 99.9% at one-sided 95%:', next(m for m in range(1, 9999) if .999 ** m < .05))
json.dump({'_note': 'MEASUREMENT ONLY. Evaluation tasks: this goes into NO training, and NO word is added to any list because of it.'} | {k: {'names': sum(WE[k].values()), 'names_no_glue': ng(WE[k]), 'lines': len(evalu[k][0]), 'data_steps': len(GE[k]), 'alive': LE[k], 'functions': dict(WE[k]), 'rarest': rare[k]} for k in WE}, open(H + '/counts.json', 'w'), indent=1)
