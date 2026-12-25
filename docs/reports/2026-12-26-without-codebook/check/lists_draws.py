import json
from pathlib import Path
S=Path(__file__).resolve().parents[1]; B=S.parent; R=Path('/home/minjun_dev/toy-NEO/docs/reports/neo-on-arc'); N='neo_on_arc_base_spliced_off_bank_all6_'
F={'NEO s42, reported':R/f'lists-{N}s42-all.json','NEO s43, reported':R/f'lists-{N}s43-all.json','NEO s42, draw 6':S/f'results/draw6/lists-{N}s42-all.json','no codebook, reported':B/f'results/lists-{N}vectors_s42-all.json','no codebook, draw 6':S/f'results/draw6/lists-{N}vectors_s42-all.json','no codebook, draw 7':S/f'results/draw7/lists-{N}vectors_s42-all.json','no codebook, 24 readings':S/f'results/draw24/lists-{N}vectors_s42-all.json'}
near={}
import re
t=Path('/home/minjun_dev/toy-NEO/scripts/arc/mdl_edit_list.py').read_text()
for g in re.search(r'SAME_RULE = """(.*?)"""',t,re.S)[1].split(','):
    g=g.split()
    for o in g[1:]: near.setdefault(g[0],set()).add(o); near.setdefault(o,set()).add(g[0])
def family(t):
    got,new={t},{t}
    while new: new=set().union(*(near.get(x,set()) for x in new))-got; got|=new
    return got
for k,f in F.items():
    if not f.exists(): continue
    d=json.loads(f.read_text()); T=d['tasks']; s=d['all']['lists of two or more, strict']; w=d['all']['lists of two or more']; ok={t:v['accepted'][0] for t,v in T.items() if v['accepted'] and not v.get('doubt')}
    both=[t for t,a in ok.items() if len(a['numbers'])>1 and a['measure']>=4 and any(n!='private' and any(n in b['numbers'] for u,b in ok.items() if u not in family(t)) for n in a['numbers'])]
    print(f"{k:26} asked {len(T)} | strict: accepted {s['accepted']}, right {s['right on 4 of 8 measuring grids']}, shared {s['with a shared program']}, BOTH {s['both']} (same number in both tasks {len(both)}) | first way BOTH {w['both']} | not tried {d['work']['lists not tried']}, fitting but not judged {d['work']['lists that fit, not judged']} | {sorted((t,ok[t]['measure'],T[t]['plain'][1]) for t in both)}")
