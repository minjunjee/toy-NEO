"""MEASUREMENT ONLY. Nothing in this folder goes into any training, and no word is added because of it.

Take 40 of the 400 ARC-AGI-1 evaluation tasks: random.Random(0).sample over the sorted names.
Writes sample40.json with demonstrations and test INPUTS only. The test outputs are dropped here,
unseen (never printed), and nothing else in this folder opens the original files.
"""
import json, os, random
D = '/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation'
names = sorted(f[:-5] for f in os.listdir(D) if f.endswith('.json'))
assert len(names) == 400
pick = random.Random(0).sample(names, 40)
out = {'_note': 'MEASUREMENT ONLY. Evaluation tasks: this goes into NO training, and NO word is added to any list because of it.'}
for k in pick:
    t = json.load(open(f'{D}/{k}.json'))
    out[k] = {'train': t['train'], 'test_inputs': [q['input'] for q in t['test']]}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sample40.json'), 'w'))
print(len(out) - 1); print(' '.join(pick))
