"""MEASUREMENT ONLY. Goes into no training, and no word is added because of it.
Writes function_free.txt: the 40 programs as steps on papers, with "for each" lines instead of functions."""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import bench_form as B, check
def lines(root):
    out, name, vars_ = [], {}, {}
    def nm(n):
        if n.op == 'I': return 'I'
        if n.op == 'const': return next((c for c in B.CONST if getattr(B.dsl, c) == n.extra and type(getattr(B.dsl, c)) is type(n.extra)), repr(n.extra))
        if n.op == 'var': return vars_[n.extra[0]]
        if n.op == 'list': return '[' + ', '.join(nm(a) for a in n.args) + ']'
        return name[n.key]
    def emit(n, ind):
        if n.key in name or n.op in ('I', 'const', 'var'): return
        if n.op == 'list': [emit(a, ind) for a in n.args]; return
        if n.op.startswith('op:'):
            [emit(a, ind) for a in n.args]; r = f'p{len(name) + 1}'; name[n.key] = r
            out.append('    ' * ind + f'{r} = {n.op[3:]}({", ".join(nm(a) for a in n.args)})'); return
        m = n.extra; [emit(a, ind) for a in n.args[:m]]; hoist(n.args[-1], n.var, ind)
        vs = [vars_.get(v) or f't{len(vars_) + i + 1}' for i, v in enumerate(n.var)]; vars_.update(zip(n.var, vs))
        what = n.op[5:]
        out.append('    ' * ind + (f'repeat {nm(n.args[1])} times, {vs[0]} starting as {nm(n.args[0])}:' if what == 'repeat' else f'for each {", ".join(vs)} of {", ".join(nm(a) for a in n.args[:m])}:'))
        emit(n.args[-1], ind + 1); r = f'p{len(name) + 1}'; name[n.key] = r
        end = {'apply': 'the results', 'mapply': 'the results put together', 'sfilter': 'those with yes', 'mfilter': 'those with yes, put together', 'extract': 'the first with yes', 'argmax': 'the one with the largest', 'argmin': 'the one with the smallest', 'order': 'put in order of', 'valmax': 'the largest', 'valmin': 'the smallest', 'papply': 'the results', 'mpapply': 'the results put together', 'prapply': 'the results', 'repeat': 'the last'}[what]
        out.append('    ' * ind + f'{r} = {end}' + f' ({nm(n.args[-1])})')
    def hoist(n, own, ind):
        """steps inside a loop that do not depend on its variable are done once before it"""
        seen, stack, todo = set(), [n], []
        while stack:
            x = stack.pop()
            if x.key in seen: continue
            seen.add(x.key)
            if x.op in ('I', 'const', 'var'): continue
            free = all(v in vars_ for v in x.deps)
            if free and x.op != 'list': todo.append(x); continue
            stack += x.args
        for x in todo[::-1]: emit(x, ind)
    emit(root, 0); return out + [f'answer = {nm(root)}']
if __name__ == '__main__':
    T = json.load(open(H + '/sample40.json')); T.pop('_note'); P, _ = check.load()
    with open(H + '/function_free.txt', 'w') as f:
        f.write('MEASUREMENT ONLY. Hand-written programs of 40 evaluation tasks: into NO training, NO word is added because of them.\n')
        for k in T:
            r = B.reduce_(P[k].body); f.write(f'\n== {k}: {P[k].body[0].value.value}\n' + '\n'.join(lines(r)) + '\n')
