"""python show.py TASK [general|short] [pair]: the program carried out on one of the task's own pairs, with every paper drawn"""
import sys, json, bench
def draw(v, h, w):
    if isinstance(v, bench._Err): return ['(nothing)']
    if isinstance(v, bool): return ['yes' if v else 'no']
    if isinstance(v, int) or v is None: return [repr(v)]
    if bench.ispic(v): return [''.join(map(str, r)) for r in v]
    k = bench.seen(v)
    if k in ('marks', 'marks or picture') and isinstance(v, frozenset):
        c = {(e[1] if isinstance(e[1], tuple) else e): (str(e[0]) if isinstance(e[1], tuple) else '#') for e in v}; H, W = max([h - 1] + [p[0] for p in c]), max([w - 1] + [p[1] for p in c])
        return [''.join(c.get((i, j), '.') for j in range(W + 1)) for i in range(H + 1)] if all(min(p) >= 0 for p in c) else [str(sorted(c))]
    if isinstance(v, frozenset): v = tuple(bench.reading(v))
    if len(v) == 0: return ['(empty)']
    if k == 'pair' or not isinstance(v[0], (tuple, frozenset)): return [str(v)]
    D = [draw(x, h, w) for x in v[:7]]; m = max(map(len, D)); return ['   '.join(d[i] if i < len(d) else ' ' * max(map(len, d)) for d in D) + (f'   ... {len(v)} in all' if len(v) > 7 and i == 0 else '') for i in range(m)]
def show(k, use='short', pair=0):
    G = json.load(open(f'/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training/{k}.json')); x = (G['train'] + G['test'])[pair]; p = bench.load()[k][use]; r = bench.run(p, x['input']); L = [l for l in bench.text(p).split('\n')]; S = {}
    for s in bench.steps(r): S.setdefault(s['step'], []).append(s)
    print(f'task {k}, {use} program, {len(p)} steps'); h, w = len(x['input']), len(x['input'][0]); print('the input'); [print('     ' + ''.join(map(str, a))) for a in x['input']]
    for l, n in zip(L, [n for n in p.nodes if n.op not in bench.FREE or n.op == 'loop']):
        print(l)
        for s in S.get(n.id, [])[:2]:
            v = s['puts']; [print('     ' + a) for a in (draw(v[0], h, w) if not n.fv else draw(tuple(v), h, w) if v else ['(no rows)'])]
    print('right' if r.answer == tuple(map(tuple, x['output'])) else 'WRONG')
if __name__ == '__main__': show(sys.argv[1], *(sys.argv[2:3] or ['short']), int((sys.argv[3:] or [0])[0]))
