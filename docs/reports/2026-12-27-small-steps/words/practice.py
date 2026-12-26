"""Practice questions from the real papers of the programs: "here are n times that one word was done; do it once more on this paper".

    from practice import Practice
    pr = Practice(tasks, pairs=range(100, 200))          # runs the programs of these tasks on these RE-ARC pairs and keeps their steps
    q = pr.question(rng, shown=3)                        # every word equally often; {'word', 'op', 'choice', 'constants', 'kinds', 'shown': [(papers, result)], 'asked': papers, 'answer', 'told'}

'told' is True if every word (with every constant and every order of the papers) that agrees with the shown examples gives the same answer: only then the question is fair.
A state whose result changes with the order of a set is never used. Only training tasks; leave held-out tasks out by not naming them."""
import collections, itertools, json, random, sys
import bench
from bench import ERR, FREE, ROWS, WORDS, READING, reading
D = json.load(open(bench.HERE + '/programs.json'))
MIX = [(bench.mixed(s), bench.table(bench.mixed(s))) for s in (1, 2)]
def coarse(k): return 'list' if k.startswith('list') or k == 'empty' else 'pair' if k.startswith('(') else 'marks' if k == 'coloured cell' else k
def dd(n): return n.data if n.op in ('things', 'cross') else None
def uses(programs):
    """every way a word is used: (op, choices, for each place None (a paper) or the kind of a constant) -> the kinds of its papers, the constants"""
    P = {}
    for v in programs.values():
        for q in v.values():
            p = bench.Program(q['rows']); ck = {tuple(map(int, a.split(','))): b for a, b in q['constant_kinds'].items()}
            for n in p.nodes:
                if n.op in FREE: continue
                pat = (n.op, dd(n), tuple(None if a.op != 'const' else ck.get((n.id, i), 'number') for i, a in enumerate(n.args))); e = P.setdefault(pat, (set(), set()))
                e[0].add(tuple(coarse(q['kinds'][a.id]) for a in n.args if a.op != 'const')); e[1].add(tuple((type(a.data).__name__, a.data) for a in n.args if a.op == 'const'))
    return P
def others(P):
    """{kinds of the papers: every (op, choices, places, constants, order of the papers) that could have been done with them}"""
    val = {}; H = collections.defaultdict(dict)
    for (op, d, pl), (ks, cs) in P.items():
        for c in cs:
            for kd, x in zip([y for y in pl if y], c): val.setdefault(kd, {})[x] = x[1]
    val['colour'] = {('int', c): c for c in range(10)}
    for (op, d, pl), (ks, cs) in P.items():
        ck = [y for y in pl if y]; free = len(ck) == 1 or len(ck) == 2 and all(k in ('colour', 'yes/no', 'view') for k in ck)
        C = list(itertools.product(*[val[k].values() for k in ck])) if free or not ck else [tuple(x[1] for x in c) for c in cs]; m = sum(y is None for y in pl)
        for kinds in ks:
            for c in C:
                for o in itertools.permutations(range(m)):
                    key = [None] * m
                    for i, j in enumerate(o): key[j] = kinds[i]          # place i of the word takes paper j
                    H[tuple(key)][op, d, pl, repr(c), o] = (op, d, pl, c, o)
    return {k: list(v.values()) for k, v in H.items()}
def carry(h, papers, funcs=READING, seq=reading):
    """one word done on papers; h = (op, choices, places, constants, order)"""
    op, d, pl, c, o = h; ci, pi = iter(c), iter(o); a = [papers[next(pi)] if y is None else next(ci) for y in pl]
    try:
        if op in ROWS:
            C, b = a
            if not isinstance(C, (tuple, frozenset)) or not isinstance(b, tuple): return ERR
            el = list(reading(C))
            if len(el) != len(b): return ERR
            if seq is not reading and isinstance(C, frozenset): y = dict(zip(el, b)); el = list(seq(C)); b = tuple(y[e] for e in el)
            return ROWS[op](C, el, b)
        if op == 'choose': return a[1] if a[0] else a[2]
        f = funcs[op]; return f(*a) if d is None else f(*a, d) if op == 'cross' else f(*a, *d)
    except Exception: return ERR
def same(a, b): return type(a) is type(b) and a == b if isinstance(a, (int, bench.Fn)) or isinstance(b, (int, bench.Fn)) else a == b
def states(task, use='general', pairs=range(100), rows=30, rng=random):
    """every step of the task's program on these RE-ARC pairs as (use of the word, papers, result); at most `rows` rows of a "for each"."""
    name = D['tasks'][task]['use'][use]
    if not name: return
    q = D['programs'][task][name]; p = bench.Program(q['rows']); G = json.load(open(f'{bench.RE}/re_arc/tasks/{task}.json')); info = {}
    for n in p.nodes:
        if n.op not in FREE and any(a.op != 'const' for a in n.args):
            var = tuple(i for i, a in enumerate(n.args) if a.op != 'const'); info[n.id] = (var, (n.op, dd(n), tuple(None if a.op != 'const' else 'c' for a in n.args), tuple(a.data for a in n.args if a.op == 'const'), tuple(range(len(var)))), tuple(coarse(q['kinds'][n.args[i].id]) for i in var))
    for i in pairs:
        if i >= len(G): break
        for s in bench.steps(bench.run(p, G[i]['input'])):
            if s['step'] not in info: continue
            var, h, kinds = info[s['step']]; t = list(zip(s['takes'], s['puts']))
            for tk, pt in rng.sample(t, rows) if len(t) > rows else t:
                if isinstance(pt, bench._Err) or any(isinstance(y, bench._Err) for y in tk): continue
                if h[0] in ROWS and len(tk[0]) != len(tk[1]): continue                    # a list beside a longer one: not a fair paper
                yield h, kinds, ((tk[0], tuple(tk[1])) if h[0] in ROWS else tuple(tk[j] for j in var)), pt
class Practice:
    def __init__(s, tasks, pairs=range(100), use='general', rows=4, seed=0, H=None):
        rng = random.Random(seed); s.pool = collections.defaultdict(dict); s.H = H or others(uses({k: D['programs'][k] for k in tasks}))
        for k in tasks:
            for h, kinds, papers, res in states(k, use, pairs, rows, rng): s.pool[h[0], h[1], h[2], repr(h[3]), kinds].setdefault('h', h); s.pool[h[0], h[1], h[2], repr(h[3]), kinds].setdefault(papers, res)
        s.by = collections.defaultdict(list)
        for key, d in s.pool.items():
            h = d.pop('h'); l = list(d.items())
            if len(l) > 1: s.by[WORDS[key[0]][0]].append((h, key[4], l))
        s.words = sorted(s.by)
    def question(s, rng, shown=3, word=None, check=True):
        while True:
            w = word or rng.choice(s.words); h, kinds, l = rng.choice(s.by[w]); L = rng.sample(l, min(len(l), shown + 1))
            if any(not same(carry(h, pp, F, sq), pt) for pp, pt in L for sq, F in MIX): continue       # hangs on the order of a set
            q = dict(word=w, op=h[0], choice=WORDS[h[0]][1] or h[1] or '', constants=h[3], kinds=kinds, shown=L[:-1], asked=L[-1][0], answer=L[-1][1])
            if check:
                left = s.H.get(kinds, [])
                for pp, pt in L[:-1]: left = [x for x in left if same(carry(x, pp), pt)]
                q['told'] = all(same(carry(x, L[-1][0]), L[-1][1]) for x in left)
            return q
