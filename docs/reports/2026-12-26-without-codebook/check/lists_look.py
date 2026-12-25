import json
from pathlib import Path
R=Path('/home/minjun_dev/toy-NEO/docs/reports/neo-on-arc'); S=Path(__file__).resolve().parents[2]; N='neo_on_arc_base_spliced_off_bank_all6_'
F={'neo42':R/f'lists-{N}s42-all.json','neo43':R/f'lists-{N}s43-all.json','vec':S/f'results/lists-{N}vectors_s42-all.json'}
for k,f in F.items():
    d=json.loads(f.read_text()); print('=====',k,{x:d[x] for x in ('programs','undone','limits','work','GiB','seconds a question')}); print(json.dumps(d['all']['lists of two or more, strict']),json.dumps(d['all']['lists of two or more']))
    for t,v in d['tasks'].items():
        if v['accepted'] and len(v['accepted'][0]['numbers'])>1:
            c=v['accepted'][0]; print('  ',t,v['kind'],c['numbers'],'judge',c['judge'],'without',c['without'],'measure',c['measure'],'| one piece',v['plain'],'| accepted',len(v['accepted']),v.get('doubt'))
