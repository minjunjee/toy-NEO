"""Do longer rules fall more for one kind of network than for another? 40 drawn evaluation tasks with a program (measurement only), final scores of finished runs."""
import json, sys; sys.path.insert(0, 'scripts/arc'); import numpy as np  # run from the repository's root
from mdl_paired import by_task, submission_of, SOLUTIONS
sol = json.loads(SOLUTIONS.read_text()); K = 'docs/reports/2026-12-27-small-steps/evaluation/'
c = json.load(open(K + 'counts.json')); b = json.load(open(K + 'bench_form.json')); T = sorted(k for k in c if not k.startswith('_'))
G = {g: r.split(',') for g, r in (a.split('=') for a in sys.argv[1:])}; M = {}
for g, rs in G.items():
    v = []
    for r in rs:
        s = json.loads(submission_of(r).read_text()); n = sorted(s); v.append(dict(zip(n, by_task(s, sol))))
    M[g] = {t: np.mean([x[t] for x in v]) for t in v[0]}; print(g, len(rs), 'runs: 400 tasks', round(100 * np.mean(list(M[g].values())), 1), '| the 40', round(100 * np.mean([M[g][t] for t in T]), 1))
for name, L in (('steps without functions', {t: b[t]['steps'] for t in T}), ('calls without glue', {t: c[t]['names_no_glue'] for t in T})):
    o = sorted(T, key=lambda t: L[t]); parts = [o[:13], o[13:27], o[27:]]; print(name, [f'{L[p[0]]}-{L[p[-1]]} ({len(p)})' for p in parts])
    for g in M:
        a = np.array([M[g][t] for t in T]); l = np.array([L[t] for t in T], float); rk = lambda x: np.argsort(np.argsort(x, kind='stable')).astype(float)
        rng = np.random.default_rng(0); d = [np.corrcoef(rk(l[i]), a[i])[0, 1] for i in rng.integers(0, 40, (4000, 40)) if a[i].std() > 0]
        print(f'  {g:12s}', [round(float(100 * np.mean([M[g][t] for t in p])), 1) for p in parts], 'rank correlation with length', round(np.corrcoef(rk(l), a)[0, 1], 2), np.percentile(d, [2.5, 97.5]).round(2))
