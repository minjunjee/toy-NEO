"""MEASUREMENT ONLY. These programs go into no training, and no word is added because of them.

python -B check.py [task ...]    runs the programs of programs.py on the demonstrations and the test INPUTS.
Every changed text of a program that is run is one try, logged in tries.jsonl.
Only names of dsl.py (functions, constants) and the program's own variables are allowed.
"""
import ast, hashlib, json, os, subprocess, sys, time, traceback
H = os.path.dirname(os.path.abspath(__file__))
D = '/data/minjun_dev/toy-NEO/arc/re-arc'
sys.path.insert(0, D); sys.dont_write_bytecode = True
import dsl
sys.setrecursionlimit(20000)
TYPES = {'Boolean', 'Integer', 'IntegerTuple', 'Numerical', 'IntegerSet', 'Grid', 'Cell', 'Object', 'Objects', 'Indices', 'IndicesSet', 'Patch', 'Element', 'Piece', 'TupleTuple', 'ContainerContainer', 'List', 'Union', 'Tuple', 'Any', 'Container', 'Callable', 'FrozenSet', 'Iterable'}
ALLOWED = {n for n in vars(dsl) if not n.startswith('_')} - TYPES
def load():
    src = open(H + '/programs.py').read()
    return {f.name[6:]: f for f in ast.parse(src).body if isinstance(f, ast.FunctionDef) and f.name.startswith('solve_')}, src
def legal(f):
    own = {'I'}
    for s in f.body:
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant): continue  # docstring
        e = s.value
        for a in ast.walk(e):
            assert isinstance(a, (ast.Call, ast.Name, ast.Load)), f'{f.name}: {type(a).__name__} not allowed'
            if isinstance(a, ast.Name): assert a.id in own or a.id in ALLOWED, f'{f.name}: name {a.id}'
            if isinstance(a, ast.Call): assert not a.keywords
        if isinstance(s, ast.Return): return
        assert isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
        assert s.targets[0].id not in ALLOWED, f'{f.name}: {s.targets[0].id} hides a DSL name'
        own.add(s.targets[0].id)
def show(a, b=None):
    def c(v): return '.' if v == 0 else str(v) if v is not None else '?'
    for i, r in enumerate(a):
        line = ''.join(c(v) for v in r)
        if b is not None and i < len(b): line += '   ' + ''.join(c(v) for v in b[i]) + '   ' + ''.join('x' if j >= len(b[i]) or v != b[i][j] else ' ' for j, v in enumerate(r))
        print(line)
def isgrid(g): return isinstance(g, tuple) and len(g) > 0 and all(isinstance(r, tuple) and len(r) == len(g[0]) > 0 and all(isinstance(v, int) and 0 <= v <= 9 for v in r) for r in g)
def run(f, grid):
    env = {n: getattr(dsl, n) for n in ALLOWED}
    exec(compile(ast.Module([f], []), f.name, 'exec'), env)
    return env[f.name](grid)
def main():
    T = json.load(open(H + '/sample40.json')); T.pop('_note'); P, src = load()
    log = H + '/tries.jsonl'; seen = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
    names = [a for a in sys.argv[1:] if not a.startswith('-')] or list(P); quiet = '-q' in sys.argv; verbose = '-t' in sys.argv
    good = []
    for k in names:
        f = P[k]; legal(f)
        h = hashlib.md5(ast.dump(ast.Module([f], [])).encode()).hexdigest()[:10]
        res = []; bad = None
        G = lambda g: tuple(map(tuple, g))
        for i, p in enumerate(T[k]['train']):
            try: o = run(f, G(p['input']))
            except Exception as ex: res.append(False); bad = bad or (i, traceback.format_exc().splitlines()[-1]); continue
            ok = o == G(p['output']); res.append(ok)
            if not ok and bad is None: bad = (i, (o, G(p['output'])))
        tests = []
        for g in T[k]['test_inputs']:
            try: o = run(f, G(g)); tests.append(isgrid(o)); 
            except Exception as ex: tests.append(False); print('  test input fails:', repr(ex)[:200]); continue
            if verbose and isgrid(o): print(k, 'program on test input'); show(o, G(g))
        ok = all(res) and all(tests); good += [k] if ok else []
        if not any(s['task'] == k and s['hash'] == h for s in seen):
            row = {'task': k, 'hash': h, 'demos': res, 'tests_run': tests, 'ok': ok}; seen.append(row); open(log, 'a').write(json.dumps(row) + '\n')
        n = sum(s['task'] == k for s in seen)
        print(k, 'OK ' if ok else 'BAD', 'demos', sum(res), '/', len(res), 'test runs', tests, 'tries', n)
        if bad and not quiet:
            if isinstance(bad[1], str): print('  demo', bad[0], bad[1])
            else:
                print('  demo', bad[0], '(program | wanted | difference)')
                o, w = bad[1]
                if isgrid(o): show(o, w)
                else: print('  not a grid:', repr(o)[:300])
    print('written', len(good), 'of', len(names))
if __name__ == '__main__': main()
