"""MEASUREMENT ONLY. Shows demonstrations and test inputs of sampled tasks as text (0 is a dot)."""
import json, sys, os
H = os.path.dirname(os.path.abspath(__file__))
t = json.load(open(H + '/sample40.json')); t.pop('_note')
def s(g): return ['' .join('.' if v == 0 else str(v) for v in r) for r in g]
def side(a, b):
    a, b = s(a), s(b); w = len(a[0])
    for i in range(max(len(a), len(b))):
        print((a[i] if i < len(a) else ' ' * w) + '   ' + (b[i] if i < len(b) else ''))
for k in sys.argv[1:]:
    print('=====', k)
    for i, p in enumerate(t[k]['train']):
        print(f'-- demo {i} {len(p["input"])}x{len(p["input"][0])} -> {len(p["output"])}x{len(p["output"][0])}'); side(p['input'], p['output'])
    for i, g in enumerate(t[k]['test_inputs']):
        print(f'-- test input {i} {len(g)}x{len(g[0])}'); print('\n'.join(s(g)))
