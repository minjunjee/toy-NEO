"""python test_bench.py [pairs]: 1 every program against the answers and the original verifier, 2 every step done again by itself from the papers it took, 3 the questions are what they say, 4 speed with 40 processes"""
import sys, json, time, random, multiprocessing, collections, statistics as st
import bench, practice
from practice import D, carry, same, Practice, WORDS
sys.path.insert(0, bench.RE); import verifiers
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
def one(k):
    G = json.load(open(f'{bench.RE}/re_arc/tasks/{k}.json'))[100:100 + N]; q = D['programs'][k][D['tasks'][k]['use']['general']]; p = bench.Program(q['rows']); right = orig = 0
    for x in G:
        a = bench.run(p, x['input']).answer; right += a == tuple(map(tuple, x['output'])); orig += a == getattr(verifiers, 'verify_' + k)(tuple(map(tuple, x['input'])))
    n = bad = 0
    for h, kinds, papers, res in practice.states(k, 'general', range(100, 103), 5): n += 1; bad += not same(carry(h, papers), res)
    return k, right, orig, n, bad
def runs(ks):
    t = time.time(); n = s = r = 0
    while time.time() - t < 10:
        for k in ks:
            for x in GR[k]:
                R = bench.run(PR[k], x); n += 1
                for y in bench.steps(R): s += 1; r += len(y['puts'])
            if time.time() - t > 10: break
    return n, s, r, time.time() - t
def ask(a):
    ks, seed = a; t0 = time.time(); pr = Practice(ks, range(100, 110), H=HALL); t1 = time.time(); rng = random.Random(seed); n = told = 0; C = collections.Counter()
    while time.time() - t1 < 10: q = pr.question(rng); n += 1; told += q['told']; C[q['word']] += 1
    t2 = time.time(); m = 0
    while time.time() - t2 < 5: pr.question(rng, check=False); m += 1
    return n / 10, m / 5, told / n, t1 - t0, sum(len(l) for v in pr.by.values() for _, _, l in v), len(C)
def load_(ks):
    for k in ks: PR[k] = bench.Program(D['programs'][k][D['tasks'][k]['use']['general']]['rows']); GR[k] = [x['input'] for x in json.load(open(f'{bench.RE}/re_arc/tasks/{k}.json'))[100:110]]
PR, GR = {}, {}
if __name__ == '__main__':
    ks = sorted(D['tasks']); HALL = practice.others(practice.uses(D['programs'])); load_(ks)
    with multiprocessing.Pool(40) as p: R = p.map(one, ks, chunksize=2)
    print('1 pairs', 400 * N, 'right', sum(r[1] for r in R), 'same as the original verifier', sum(r[2] for r in R), 'tasks with every pair right', sum(r[1] == N for r in R), 'worst', sorted((r[1], r[0]) for r in R)[:5]); print('2 steps done again by themselves', sum(r[3] for r in R), 'another result', sum(r[4] for r in R), [r[0] for r in R if r[4]][:10])
    pr = Practice(ks[:60], range(100, 104)); rng = random.Random(1); ok = 0
    for _ in range(500): q = pr.question(rng); ok += len(q['shown']) >= 1 and q['asked'] not in [a for a, _ in q['shown']]
    print('3 questions whose asked paper is not among the shown ones', ok, 'of 500, words', len(pr.words))
    parts = [ks[i::40] for i in range(40)]
    with multiprocessing.Pool(40) as p:
        r = p.map(runs, parts, chunksize=1); print('4 with 40 processes: whole programs a second', round(sum(x[0] / x[3] for x in r)), 'steps a second', round(sum(x[1] / x[3] for x in r)), 'papers a second', round(sum(x[2] / x[3] for x in r)))
        r = p.map(ask, [(x, i) for i, x in enumerate(parts)], chunksize=1); print('  checked questions a second', round(sum(x[0] for x in r)), 'unchecked', round(sum(x[1] for x in r)), 'told by 3 examples', round(st.mean(x[2] for x in r), 3), 'seconds to fill a pool from 10 tasks x 10 pairs', round(st.mean(x[3] for x in r), 1), 'states in it', round(st.mean(x[4] for x in r)), 'words in a pool of 10 tasks', st.mean(x[5] for x in r))
