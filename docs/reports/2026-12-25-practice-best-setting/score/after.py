"""After the score was read, to explain it; nothing here changes the rule"""
import sys; sys.argv=['x','none']; sys.dont_write_bytecode=True
import json
from pathlib import Path
from pooled import *
from rule import *
from nice import act
RUN=Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_s42"); OLD=json.loads(next(RUN.glob("runs/*/evals/final/submission.json")).read_text()); Y={t:[text(g) for g in v] for t,v in json.loads((RUN/'assets/solutions.json').read_text()).items()}; F=load('found-evaluation')
for least in range(1,9):
    n=new=g=l=0
    for t,v in F.items():
        ls=[x for x in v['lists'] if right_ways(x)>=least]
        if not ls: continue
        n+=1
        for k,a in enumerate(OLD[t]):
            h=[text(a['attempt_1']),text(a['attempt_2'])]; s=lists_say({'lists':ls},k,least=least)['answer']; z=two(*h,s); y=Y[t][k]; new+=s not in h; g+=(y in z)>(y in h); l+=(y in z)<(y in h)
    print('at least',least,'ways:',n,'tasks, new answers',new,'grids gained',g,'lost',l)
for t,v in F.items():
    if v['lists'] and max(map(right_ways,v['lists']))<5: print('left out',t,[(' > '.join(map(act,l['acts'])),right_ways(l)) for l in v['lists']][:3],'vote',[y in (text(a['attempt_1']),text(a['attempt_2'])) for y,a in zip(Y[t],OLD[t])],'some list right',[any(a[k] and text(a[k])==y for l in v['lists'] for a in l['answers']) for k,y in enumerate(Y[t])])
solved=[t for t in OLD if all(y in (text(a['attempt_1']),text(a['attempt_2'])) for y,a in zip(Y[t],OLD[t]))]; print('tasks the vote does not fully solve',400-len(solved),'of them with a list that counts',[t for t in F if t not in solved and believed('evaluation',t,F[t])])
for n in (1,2): x=[y for v in F.values() for y in v['tried'] if y[0]==n and y[2]]; print('length',n,'lists that give the smallest demonstration',len(x),'all',sum(y[1]==y[2] for y in x))
