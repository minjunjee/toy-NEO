import sys, pickle, collections, json
sys.path.insert(0, __file__.rsplit('/', 2)[0])
import bench
from bench import WORDS
R = pickle.load(open(bench.HERE + ('/told_whole.pkl' if 'whole' in sys.argv else '/told.pkl'), 'rb'))
W = lambda op: WORDS[op][0]
steps, tasks, st, tie, seen, few = (collections.Counter() for _ in range(6)); taskset = collections.defaultdict(set); res = collections.defaultdict(list); conf = collections.Counter(); conf3 = collections.Counter()
for k, use, out, ns, ti, se in R:
    for o, v in ns.items(): st[W(o)] += v
    for o, v in ti.items(): tie[W(o)] += v
    for o, v in se.items(): seen[W(o)] += v
    for op, d, kinds, c, g, r in out:
        steps[W(op)] += 1; taskset[W(op)].add(k)
        if r is None: few[W(op)] += 1; continue
        res[W(op)].append(r)
        for a, b in (r[0][3] or {}).items(): conf[W(op) + ' <- ' + W(a)] += 1
        for a, b in (r[2][3] or {}).items(): conf3[W(op) + ' <- ' + W(a)] += 1
print(f'{"word":24s} tasks steps states  tie%  | asked answer told after 1 2 3 | only this word left after 1 2 3 | steps with fewer than 4 different states')
tot = []
for w in sorted(steps, key=lambda w: -len(taskset[w])):
    r = res[w]; m = max(1, len(r)); tot += r
    print(f'{w:24s} {len(taskset[w]):4d} {steps[w]:5d} {st[w]:7d} {100 * tie[w] / max(1, seen[w]):5.1f} | ' + ' '.join(f'{100 * sum(x[e][0] for x in r) / m:5.0f}' for e in range(3)) + ' | ' + ' '.join(f'{100 * sum(x[e][1] for x in r) / m:5.0f}' for e in range(3)) + f' | {few[w]}')
m = len(tot); print('all steps', m, 'told', [round(100 * sum(x[e][0] for x in tot) / m, 1) for e in range(3)], 'only this word', [round(100 * sum(x[e][1] for x in tot) / m, 1) for e in range(3)], 'mean share of other answers among what is left', [round(100 * sum(x[e][2] for x in tot) / m, 1) for e in range(3)], 'steps with fewer than 4 different states', sum(few.values()))
w = [([100 * sum(x[e][0] for x in res[w]) / len(res[w]) for e in range(3)]) for w in res if res[w]]; print('mean over words', [round(sum(x[e] for x in w) / len(w), 1) for e in range(3)], 'states', sum(st.values()), 'smallest', st.most_common()[-8:]); print('ties', sum(tie.values()) / sum(seen.values()))
print('mixed up after one', conf.most_common(30)); print('after three', conf3.most_common(30))
never = [w for w in {x[0] for x in WORDS.values()} if w not in steps]; print('never', never, len(steps))
