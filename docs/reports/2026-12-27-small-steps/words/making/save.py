"""programs_raw.pkl -> programs.json (read by bench.py) and programs.txt; then every program is run again with bench.py and compared"""
import sys, json, pickle, multiprocessing, time, statistics as st
sys.path.insert(0, __file__.rsplit('/', 2)[0]); sys.path.insert(1, __file__.rsplit('/', 1)[0])
import bench
from t_run0 import pairs
HERE = __file__.rsplit('/', 2)[0]
def job(a):
    k, n, rows, own, new = a; p = bench.Program(json.loads(json.dumps(rows))); o, m = pairs(k); t = time.perf_counter(); r = []
    for x, y in o + m: r.append(bench.run(p, x).answer == y)
    t = time.perf_counter() - t; return k, n, r == own + new, sum(map(int, r[:len(o)])), len(o), sum(map(int, r[len(o):])), t / len(r), len(p), bench.text(p)
if __name__ == '__main__':
    R = pickle.load(open(HERE + '/programs_raw.pkl', 'rb'))
    with multiprocessing.Pool(40) as p: L = p.map(job, [(k, n, x['rows'], x['own'], x['new']) for (k, n), x in sorted(R.items())], chunksize=2)
    print('programs', len(L), 'bench.py gives the same as before', sum(x[2] for x in L)); info = {(x[0], x[1]): x for x in L}; src = {'v': 'verifier', 's': 'solver'}; D = {'programs': {}, 'tasks': {}}; txt = []
    for k in sorted({x[0] for x in L}):
        D['programs'][k] = {src[n]: dict(rows=R[k, n]['rows'], kinds=R[k, n]['kinds'], constant_kinds=R[k, n]['ck'], own=[info[k, n][3], info[k, n][4]], new=[info[k, n][5], 100], steps=info[k, n][7]) for n in 'vs' if (k, n) in R}
        ok = {n: info[k, n] for n in 'vs' if (k, n) in R}; full = [n for n in ok if ok[n][3] == ok[n][4] and ok[n][5] >= 95]; new = [n for n in ok if ok[n][5] >= 95]; own = [n for n in ok if ok[n][3] == ok[n][4]]
        best = lambda c: src[min(c, key=lambda n: ok[n][7])] if c else None
        D['tasks'][k] = {'use': {'general': best(full) or best(new), 'short': best(own)}}
        for n, u in D['tasks'][k]['use'].items():
            if u: s = info[k, u[0]]; txt.append(f'== {k} {n} ({u}, {s[7]} steps, own pairs {s[3]} of {s[4]}, new pairs {s[5]} of 100)\n{s[8]}\n')
    json.dump(D, open(HERE + '/programs.json', 'w')); open(HERE + '/programs.txt', 'w').write('\n'.join(txt)); g = [D['programs'][k][v['use']['general']]['steps'] for k, v in D['tasks'].items() if v['use']['general']]; s = [D['programs'][k][v['use']['short']]['steps'] for k, v in D['tasks'].items() if v['use']['short']]
    print('general', len(g), 'median', st.median(g), 'p90', sorted(g)[int(.9 * len(g))], '| short', len(s), 'median', st.median(s), 'p90', sorted(s)[int(.9 * len(s))], 'no short', [k for k, v in D['tasks'].items() if not v['use']['short']])
    t = sorted((x[6], x[0], x[1]) for x in L); print('seconds a run: median', t[len(t) // 2], 'mean', st.mean(x[0] for x in t), 'slowest', t[-6:])
