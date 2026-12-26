"""MEASUREMENT ONLY. Goes into no training, and no word is added because of it.

Can the programs be written WITHOUT functions as values? All glue (compose, chain, fork, rbind, lbind, matcher, power,
identity) is worked out by hand of the machine; what is left are steps that take papers and put down a paper, and
"for each" lines over a set. A step's level = number of "for each" variables it depends on (0: once on the bench,
1: once for each thing, 2: once for each pair of things or of a thing and its part). The function-free form is
executed on the demonstrations (evaluation) or RE-ARC examples (training) and must give the same answers.
"""
import ast, itertools, json, os, statistics as st, sys
from collections import Counter
H = os.path.dirname(os.path.abspath(__file__)); D = '/data/minjun_dev/toy-NEO/arc/re-arc'
sys.path[:0] = [H, D]; sys.dont_write_bytecode = True
import dsl, check
sys.setrecursionlimit(50000)
CONST = {n for n in dir(dsl) if n.isupper()}
ARITY = {n: getattr(dsl, n).__code__.co_argcount for n in check.ALLOWED if n not in CONST}
class No(Exception): pass
class Node:
    __slots__ = ('op', 'args', 'var', 'extra', 'deps', 'key')
    def __init__(s, op, args=(), var=None, extra=None):
        s.op, s.args, s.var, s.extra = op, args, var, extra
        s.key = (op, tuple(a.key for a in args), var, (type(extra).__name__, extra))
TABLE, ids = {}, itertools.count()
def mk(op, args=(), var=None, extra=None):
    n = Node(op, args, var, extra)
    if n.key in TABLE: return TABLE[n.key]
    if op == 'var': n.deps = frozenset({extra[0]}) | frozenset().union(*(a.deps for a in args))
    elif var is not None: n.deps = frozenset().union(*(a.deps for a in args)) - set(var)
    else: n.deps = frozenset().union(*(a.deps for a in args)) if args else frozenset()
    n.key = ('#', next(ids)); TABLE[(op, tuple(a.key for a in args), var, (type(extra).__name__, extra))] = n
    return n
class Fun:
    def __init__(s, f, n): s.f, s.n = f, n
    def __call__(s, *a):
        if len(a) != s.n: raise No('arity')
        return s.f(*a)
def data(x):
    if isinstance(x, Node): return x
    if isinstance(x, tuple): return mk('list', tuple(data(v) for v in x))
    raise No('function as data')
OPEN, VARS = [0], {}
def newvar(c, tag=0):
    """equal loops (same set, same number of open loops around) share one variable, so equal steps are counted once"""
    k = (c.key, tag, OPEN[0])
    if k not in VARS: VARS[k] = mk('var', (c,), extra=(next(ids), tag))
    return VARS[k]
def within(f, *vs):
    OPEN[0] += 1
    try: return data(f(*vs))
    finally: OPEN[0] -= 1
isf = lambda x: isinstance(x, Fun)
hasf = lambda x: isf(x) or isinstance(x, tuple)
def loop(op, f, *cs):
    cs = [data(c) for c in cs]; vs = [newvar(c, i) for i, c in enumerate(cs)]
    b = within(f, *vs); return mk('each:' + op, tuple(cs) + (b,), var=tuple(v.extra[0] for v in vs), extra=len(cs))
def call(name, a):
    g = lambda i: a[i] if isf(a[i]) else (_ for _ in ()).throw(No(name + ' of no function'))
    if name == 'identity': return a[0]
    if name == 'compose': o, i = g(0), g(1); return Fun(lambda *x: o(i(*x)), i.n)
    if name == 'chain': h, k, i = g(0), g(1), g(2); return Fun(lambda *x: h(k(i(*x))), i.n)
    if name == 'fork': o, p, q = g(0), g(1), g(2); return Fun(lambda x: o(p(x), q(x)), 1)
    if name == 'matcher': f, t = g(0), a[1]; return Fun(lambda x: call('equality', (f(x), t)), 1)
    if name == 'rbind': f, v = g(0), a[1]; return Fun(lambda *x: f(*x, v), f.n - 1)
    if name == 'lbind': f, v = g(0), a[1]; return Fun(lambda *x: f(v, *x), f.n - 1)
    if name == 'power':
        f, n = g(0), data(a[1])
        def rep(x):
            x = data(x); v = newvar(x); b = within(f, v); return mk('each:repeat', (x, n, b), var=(v.extra[0],), extra=2)
        return Fun(rep, 1)
    if name == 'branch' and (hasf(a[1]) or hasf(a[2])):
        c = data(a[0])
        if isf(a[1]) and isf(a[2]): return Fun(lambda *x: call('branch', (c, a[1](*x), a[2](*x))), a[1].n)
        raise No('branch between lists of functions')
    if any(hasf(x) for x in a):
        if name == 'astuple': return (a[0], a[1])
        if name == 'initset': return (a[0],)
        if name == 'combine' and isinstance(a[0], tuple) and isinstance(a[1], tuple): return a[0] + a[1]
        if name == 'insert' and isinstance(a[1], tuple): return (a[0],) + a[1]
        if name in ('first', 'last') and isinstance(a[0], tuple): return a[0][0 if name == 'first' else -1]
        if name == 'totuple' and isinstance(a[0], tuple): return a[0]
        if name == 'repeat' and isf(a[0]) and a[1].op == 'const': return (a[0],) * a[1].extra
        if name == 'apply' and isinstance(a[1], tuple): return tuple(g(0)(x) for x in a[1])
        if name == 'mapply' and isinstance(a[1], tuple): return call('merge', (data(tuple(g(0)(x) for x in a[1])),))
        if name == 'rapply' and isinstance(a[0], tuple): return data(tuple(f(a[1]) for f in a[0]))
        if name in ('apply', 'mapply') and isf(a[0]): return loop(name, a[0], a[1])
        if name in ('sfilter', 'mfilter', 'extract', 'argmax', 'argmin', 'valmax', 'valmin', 'order') and isf(a[1]) and not hasf(a[0]): return loop(name, a[1], a[0])
        if name in ('papply', 'mpapply', 'prapply') and isf(a[0]) and not hasf(a[1]) and not hasf(a[2]): return loop(name, a[0], a[1], a[2])
        a = tuple(data(x) for x in a)
    return mk('op:' + name, tuple(a))
def reduce_(body):
    env = {'I': mk('I')}
    def go(e):
        if isinstance(e, ast.Name):
            if e.id in env: return env[e.id]
            if e.id in CONST: return mk('const', extra=getattr(dsl, e.id))
            return Fun(lambda *x, n=e.id: call(n, x), ARITY[e.id])
        a = [go(x) for x in e.args]
        if isinstance(e.func, ast.Name) and e.func.id not in env: return call(e.func.id, a)
        f = go(e.func)
        if not isf(f): raise No('call of data')
        return f(*a)
    for s in body:
        if isinstance(s, ast.Expr): continue
        if isinstance(s, ast.Return): return data(go(s.value))
        env[s.targets[0].id] = go(s.value)
def value(n, I):
    memo = {}
    def ev(n, env):
        k = (n.key, tuple(sorted((v, env[v][1]) for v in n.deps)))
        if k in memo: return memo[k]
        memo[k] = r = ev_(n, env); return r
    cnt = itertools.count()
    def ev_(n, env):
        if n.op == 'I': return I
        if n.op == 'const': return n.extra
        if n.op == 'var': return env[n.extra[0]][0]
        if n.op == 'list': return tuple(ev(a, env) for a in n.args)
        if n.op == 'op:branch': return ev(n.args[1], env) if ev(n.args[0], env) else ev(n.args[2], env)
        if n.op.startswith('op:'): return getattr(dsl, n.op[3:])(*(ev(a, env) for a in n.args))
        name, m, body = n.op[5:], n.extra, n.args[-1]
        cs = [ev(a, env) for a in n.args[:m]]
        def f(*x):
            e2 = dict(env); [e2.__setitem__(v, (y, next(cnt))) for v, y in zip(n.var, x)]; return ev(body, e2)
        if name == 'repeat':
            x = cs[0]
            for _ in range(cs[1]): x = f(x)
            return x
        if name in ('apply', 'mapply', 'papply', 'mpapply', 'prapply'): return getattr(dsl, name)(f, *cs)
        return getattr(dsl, name)(cs[0], f)
    return ev(n, {})
def allnodes(root):
    seen, stack = {}, [root]
    while stack:
        n = stack.pop()
        if n.key in seen: continue
        seen[n.key] = n; stack += n.args
    return [n for n in seen.values() if n.op not in ('I', 'const', 'var', 'list')]
G = lambda g: tuple(map(tuple, g))
def study(progs, examples, name):
    rows, why, wrong = {}, Counter(), []
    for k, body in progs.items():
        try: root = reduce_(body)
        except (No, AttributeError, TypeError, IndexError) as ex: why[repr(ex)[:60]] += 1; continue
        ok = 0; ex = examples(k)
        for a, b in ex:
            try: ok += value(root, G(a)) == G(b)
            except Exception as e: why['run ' + repr(e)[:50]] += 1; break
        if ok < len(ex): wrong.append(k); continue
        ns = allnodes(root); lv = [len(n.deps) for n in ns]
        reads = [len({a.key for a in n.args if a.op != 'const'}) for n in ns if n.op.startswith('op:')]
        rows[k] = {'steps': len(ns), 'levels': Counter(lv), 'top': max(lv, default=0), 'words': {n.op for n in ns}, 'reads': Counter(reads), 'repeat': any(n.op == 'each:repeat' for n in ns)}
    q = lambda x, p: sorted(x)[min(len(x) - 1, int(p * len(x)))]; s = [r['steps'] for r in rows.values()]
    lv = sum((r['levels'] for r in rows.values()), Counter()); rd = sum((r['reads'] for r in rows.values()), Counter())
    print(f'{name}: function-free and giving the same answers {len(rows)} of {len(progs)}; not reduced or not run {dict(why)}; wrong {wrong}')
    print(f'  steps in a program: median {st.median(s)} mean {st.mean(s):.1f} p90 {q(s,.9)} max {max(s)}; steps by level {[(a, b, f"{100*b/sum(lv.values()):.0f}%") for a, b in sorted(lv.items())]}')
    print(f'  highest level a program needs: {sorted(Counter(r["top"] for r in rows.values()).items())}; papers read by a step {sorted(rd.items())}; words {len(set().union(*(r["words"] for r in rows.values())))}; programs with "repeat" {sum(r["repeat"] for r in rows.values())}')
    return rows
if __name__ == '__main__':
    T = json.load(open(H + '/sample40.json')); T.pop('_note'); P, _ = check.load()
    ev = study({k: P[k].body for k in T}, lambda k: [(p['input'], p['output']) for p in T[k]['train']], 'evaluation')
    tr = {f.name[7:]: f.body for f in ast.parse(open(D + '/verifiers.py').read()).body if isinstance(f, ast.FunctionDef) and f.name.startswith('verify_')}
    import verifiers
    def ex(k):  # what the hand-written solution itself says: it differs from the original demonstration in a few tasks
        return [(p['input'], getattr(verifiers, 'verify_' + k)(G(p['input']))) for p in json.load(open(f'/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training/{k}.json'))['train'][:2]]
    trr = study(tr, ex, 'training')
    n = Counter(w for r in trr.values() for w in r['words'])
    print('evaluation programs written with function-free words of the training solutions:', sum(r['words'] <= set(n) for r in ev.values()), 'of', len(ev), '| missing', {k: sorted(r['words'] - set(n)) for k, r in ev.items() if not r['words'] <= set(n)})
    for t in (3, 5, 10, 20): a = {w for w in n if n[w] >= t}; print(f'  words in {t}+ training solutions: {len(a)}; write {sum(r["words"] <= a for r in ev.values())} of {len(ev)}')
    print('programs that need level 2 or more:', sorted((k, r['top']) for k, r in ev.items() if r['top'] > 1))
    json.dump({'_note': 'MEASUREMENT ONLY. Evaluation tasks: this goes into NO training, and NO word is added to any list because of it.'} | {k: {**{a: b for a, b in r.items() if a not in ('words', 'levels', 'reads')}, 'levels': dict(r['levels']), 'words': sorted(r['words'])} for k, r in ev.items()}, open(H + '/bench_form.json', 'w'), indent=1)
