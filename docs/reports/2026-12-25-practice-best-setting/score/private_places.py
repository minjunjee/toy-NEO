"""Training tasks, new grids: is the answer behind a private rest worth the second place? By its share of the 16 views and by whether several first steps agree"""
import collections, json
from pathlib import Path
from pooled import *
from nice import act
from rule import believed
import numpy as np
P, W = load('private-training'), {r['task']: r for f in ('training', 'rest') for r in load(f'whole-{f}')}; F = load('found-training'); G = json.loads(next(Path("/home/minjun_dev/toy-NEO/scripts/arc/lists/cache").glob("grids-base-*.json")).read_text())["unseen"]
by = collections.defaultdict(list); rows = []
for r in P: by[r['task']].append(r)
for t, rs in by.items():
    if t not in W: continue
    for g in range(4):
        y = text(G[t][g]['output']); V = [(text(z), n) for z, n in W[t]['votes'][g]]; c = collections.Counter(); k = collections.Counter()
        for r in rs:
            for z, n in r['votes'][g]: c[text(z)] += n; k[text(z)] = max(k[text(z)], n)
        steps = [act(json.loads(r['name'])).split()[0] for r in rs]
        if not c: continue
        a = c.most_common(1)[0][0]; rows.append(dict(t=t, list=bool(believed('training', t, F[t])), total=c[a] / 16 / len(rs), best=k[a] / 16, right=a == y, first=V[:1] and V[0][0] == y, second=V[1:] and V[1][0] == y, differ=not V or V[0][0] != a, is_second=len(V) > 1 and V[1][0] == a, vs=V[1][1] / 80 if len(V) > 1 else 0, v1=V[0][1] / 80 if V else 0, only=all(s in ('turn', 'move', 'exchange') for s in steps)))
print(len({r['t'] for r in rows}), 'tasks', len(rows), 'grids')
for name, R in (('all', rows), ('no list', [r for r in rows if not r['list']])):
    D = [r for r in R if r['differ'] and not r['is_second']]; print(name, 'the rest says neither of the two:', len(D), 'right', sum(r['right'] for r in D), 'vote second right', sum(bool(r['second']) for r in D), 'first', sum(bool(r['first']) for r in D))
    for lo in (0, .2, .4, .5, .6, .7, .8, .9):
        S = [r for r in D if r['total'] >= lo]; U = [r for r in S if r['vs'] < .1]; print('   share at least', lo, len({r['t'] for r in S}), 'tasks', len(S), 'rest right', sum(r['right'] for r in S), 'second right', sum(bool(r['second']) for r in S), '| and the second has under 10% of the votes', len(U), sum(r['right'] for r in U), sum(bool(r['second']) for r in U), '| only turns, moves, exchanges', sum(r['only'] for r in S), sum(r['only'] and r['right'] for r in S))
    print('   whole vote first', sum(bool(r['first']) for r in R), 'two', sum(bool(r['first'] or r['second']) for r in R), 'rest', sum(r['right'] for r in R), 'of', len(R))
