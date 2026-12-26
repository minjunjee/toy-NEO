"""Do a few shown examples tell which word was done? For every step of the programs: up to 3 shown states of that step (from different pairs of the task) and one asked state;
every word that takes the same kinds of papers is tried, with every constant seen in the programs (all ten colours) and with the papers in every order.
Also: how many different real states there are for every word, and how often the result hangs on the order of a set (ties)."""
import sys, json, multiprocessing, collections, itertools, random, pickle
sys.path.insert(0, __file__.rsplit('/', 2)[0]); sys.path.insert(1, __file__.rsplit('/', 1)[0])
import bench
from bench import ERR, FREE, ROWS, WORDS, READING, reading
from t_run0 import pairs
D = json.load(open(bench.HERE + '/programs.json'))
MIX = [(bench.mixed(s), bench.table(bench.mixed(s))) for s in (1, 2, 3)]
def coarse(k): return 'list' if k.startswith('list') or k == 'empty' else 'pair' if k.startswith('(') else 'marks' if k == 'coloured cell' else k
def dd(n): return n.data if n.op in ('things', 'cross') else None
def uses():
    """every way a word is used: (op, choices, for each place None (a paper) or a constant), and the kinds of its papers"""
    P = {}
    for k, v in D['programs'].items():
        for q in v.values():
            p = bench.Program(q['rows']); ck = {tuple(map(int, a.split(','))) if isinstance(a, str) else tuple(a): b for a, b in (q['constant_kinds'].items() if isinstance(q['constant_kinds'], dict) else q['constant_kinds'])}
            for n in p.nodes:
                if n.op in FREE: continue
                pat = (n.op, dd(n), tuple(None if a.op != 'const' else ck.get((n.id, i), 'number') for i, a in enumerate(n.args))); kinds = tuple(coarse(q['kinds'][a.id]) for a in n.args if a.op != 'const')
                e = P.setdefault(pat, (set(), set())); e[0].add(kinds); e[1].add(tuple((type(a.data).__name__, a.data) for a in n.args if a.op == 'const'))
    return P
P = uses(); COL = list(range(10)); val = {}
for (op, d, pl), (ks, cs) in P.items():
    for c in cs:
        for kd, x in zip([y for y in pl if y], c): val.setdefault(kd, {})[x] = x[1]
val['colour'] = {('int', c): c for c in COL}
def hyps():
    """by kinds of the papers: (op, choices, constants by place, order of the papers)"""
    H = collections.defaultdict(list)
    for (op, d, pl), (ks, cs) in P.items():
        ck = [y for y in pl if y]; tab = {tuple(x[1] for x in c): c for c in cs}
        if len(ck) == 1: C = [(v,) for v in val[ck[0]].values()]
        elif len(ck) == 2 and all(k in ('colour', 'yes/no', 'view') for k in ck): C = list(itertools.product(*[val[k].values() for k in ck]))
        elif ck: C = {repr(c): tuple(x[1] for x in c) for c in cs}.values()
        else: C = [()]
        m = sum(y is None for y in pl)
        for kinds in ks:
            for c in C:
                for o in itertools.permutations(range(m)):
                    key = [None] * m
                    for i, j in enumerate(o): key[j] = kinds[i]         # place i of the word takes paper j
                    H[tuple(key)].append((op, d, pl, c, o))
    return {k: list(dict.fromkeys(map(lambda h: h, v))) for k, v in H.items()}
H = hyps()
def carry(h, papers, funcs=READING, seq=reading):
    op, d, pl, c, o = h; ci = iter(c); pi = iter(o); a = [papers[next(pi)] if y is None else next(ci) for y in pl]
    try:
        if op in ROWS:
            C, b = a
            if not isinstance(C, (tuple, frozenset)) or not isinstance(b, tuple): return ERR
            el = list(reading(C)); 
            if len(el) != len(b): return ERR
            if seq is not reading and isinstance(C, frozenset): z = {id(e): x for e, x in zip(el, b)}; el = list(seq(frozenset(el))); y = {e: x for e, x in zip(reading(C), b)}; b = tuple(y[e] for e in el)
            return ROWS[op](C, el, b)
        if op == 'choose': return a[1] if a[0] else a[2]
        f = funcs[op]; return f(*a) if d is None else f(*a, d) if op == 'cross' else f(*a, *d)
    except Exception: return ERR
def same(a, b): return type(a) is type(b) and a == b if isinstance(a, (int, bench.Fn)) or isinstance(b, (int, bench.Fn)) else a == b
def small(h): return (h[0], h[1], h[3])
def job(a):
    k, use, npairs, whole = a; name = D['tasks'][k]['use'][use]
    if not name: return None
    q = D['programs'][k][name]; p = bench.Program(q['rows']); own, new = pairs(k); rng = random.Random(hash((k, use)) % 9973 if False else int(k, 16)); st = collections.defaultdict(list); nst = collections.defaultdict(set); ties = collections.Counter(); seen_ = collections.Counter()
    for x, _ in own + new[:npairs]:
        by = collections.defaultdict(list)
        for s in bench.steps(bench.run(p, x)):
            n = s['node']; var = [i for i, a in enumerate(n.args) if a.op != 'const']
            if not var: continue
            t = list(zip(s['takes'], s['puts'])); t = rng.sample(t, 60) if len(t) > 60 else t
            for tk, pt in t:
                if isinstance(pt, bench._Err) or any(isinstance(y, bench._Err) for y in tk): continue
                if n.op in ROWS: papers = (tk[0], tuple(tk[1])); key = (tk[0], tuple(tk[1]))
                else: papers = tuple(tk[i] for i in var); key = tuple(tk)
                nst[n.op].add(hash((dd(n), key))); by[n.id].append((papers, pt))
        for i, l in by.items(): st[i].append(rng.sample(l, min(len(l), 30)) if whole else [rng.choice(l)])
    out = []
    for i, l in st.items():
        n = p.nodes[i]; pl = tuple(None if a.op != 'const' else 'c' for a in n.args); kinds = tuple(coarse(q['kinds'][a.id]) for a in n.args if a.op != 'const'); c = tuple(a.data for a in n.args if a.op == 'const')
        me = lambda pp, F, sq: carry((n.op, dd(n), pl, c, tuple(range(len(kinds)))), pp, F, sq); good = []
        for ex in l:
            keep = []
            for pp, pt in ex:
                seen_[n.op] += 1; tie = any(not same(me(pp, F, sq), pt) for sq, F in MIX); ties[n.op] += tie
                if not tie and same(me(pp, READING, reading), pt): keep.append((pp, pt))
            if keep: good.append(tuple(dict.fromkeys(keep)))
        u = {}                                      # different states only
        for ex in good: u.setdefault(frozenset(ex), ex)
        g = list(u.values()); rng.shuffle(g)
        if len(g) < 4: out.append((n.op, dd(n), kinds, c, len(g), None)); continue
        left = H.get(kinds, []); r = []; first = None
        for e in range(3):
            left = [h for h in left if all(same(carry(h, pp), pt) for pp, pt in g[e])]; others = [h for h in left if not all(same(carry(h, pp), pt) for pp, pt in g[3])]
            r.append((not others, all(h[0] == n.op or WORDS[h[0]] == WORDS[n.op] for h in left), len(others) / max(1, len(left)), collections.Counter(h[0] for h in others) if e in (0, 2) else None))
        out.append((n.op, dd(n), kinds, c, len(g), r))
    return k, use, out, {o: len(v) for o, v in nst.items()}, ties, seen_
if __name__ == '__main__':
    print('ways of using a word', len(P), 'hypotheses by kinds', {' '.join(k): len(v) for k, v in sorted(H.items(), key=lambda t: -len(t[1]))[:14]}, 'constants', {k: len(v) for k, v in val.items()}, flush=True)
    whole = 'whole' in sys.argv; todo = [(k, u, 24, whole) for k in sorted(D['tasks']) for u in ('general', 'short')]
    with multiprocessing.Pool(40) as p: R = [x for x in p.imap_unordered(job, todo, chunksize=1) if x]
    pickle.dump(R, open(bench.HERE + ('/told_whole.pkl' if whole else '/told.pkl'), 'wb'))
