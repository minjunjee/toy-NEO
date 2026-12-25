import json
from pathlib import Path
S=Path(__file__).resolve().parents[1]; B=S.parent; R=Path('/home/minjun_dev/toy-NEO/docs/reports/neo-on-arc'); N='neo_on_arc_base_spliced_off_bank_all6_'
exec((S/'work/lists_draws.py').read_text().split("near={}")[0].split("F={")[0]); src=(S/'work/lists_draws.py').read_text(); exec(src[src.index('F={'):src.index('for k,f in F.items()')])
M={'NEO s42, reported':'rewrite-neo42','NEO s42, draw 6':'rewrite-neo42-6','NEO s43, reported':'rewrite-neo43','no codebook, reported':'rewrite-vec','no codebook, draw 6':'rewrite-vec-6','no codebook, draw 7':'rewrite-vec-7','no codebook, 24 readings':'rewrite-vec-24'}
for k,m in M.items():
    f=S/f'results/{m}.json'
    if not f.exists() or not F[k].exists(): continue
    T=json.loads(F[k].read_text())['tasks']; W=json.loads(f.read_text()); ok={t:v['accepted'][0] for t,v in T.items() if v['accepted'] and not v.get('doubt')}
    sh=[t for t,a in ok.items() if len(a['numbers'])>1 and any(n!='private' and any(n in b['numbers'] for u,b in ok.items() if u not in family(t)) for n in a['numbers'])]; s=lambda t,w,g:sum(W[t][w].get(g,[]))
    mine=[t for t in sh if s(t,'list','16')>=0 and sum(W[t]['list']['16'][8:])>=4]; good=[t for t in sh if s(t,'list','fresh')>=20]; need=[t for t in good if s(t,'one piece','fresh')<20]
    print(f"{k:26} shared lists {len(sh)} | right on 4 of 8 (mine) {len(mine)} | on half of 40 new grids {len(good)} | and the one-piece program is not {len(need)} | {({t:(s(t,'list','fresh'),s(t,'one piece','fresh')) for t in sh})}")
