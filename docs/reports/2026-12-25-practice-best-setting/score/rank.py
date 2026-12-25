import json,collections,itertools,sys
from pathlib import Path
from pooled import *
from nice import act
F=json.loads((OUT/'acts.json').read_text())['families']
found,whole=load('found-training'),{r['task']:r for r in load('whole-training')}; G=json.loads(next(Path("/home/minjun_dev/toy-NEO/scripts/arc/lists/cache").glob("grids-base-*.json")).read_text())["unseen"]
ARC=Path('/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training')
named=lambda l: sum(len(a[1]) if isinstance(a[1],list) else 0 for a in l['acts'])
swap=lambda t,l: any(a[0]!='alone' and F[a[0]]['either'] and len(a[1])==2 and not all(c in {x for p in json.loads((ARC/f'{t}.json').read_text())['train'] for r in p['input'] for x in r} for c in a[1]) for a in l['acts'][:1])
keys={'length':lambda t,l:len(l['acts']),'length+colours':lambda t,l:len(l['acts'])+named(l),'length, then colours':lambda t,l:(len(l['acts']),named(l)),'length, untested swap':lambda t,l:(len(l['acts']),swap(t,l)),'length, colours, untested swap':lambda t,l:(len(l['acts']),named(l),swap(t,l)),'length+colours, untested swap':lambda t,l:(len(l['acts'])+named(l),swap(t,l)),'colours only':lambda t,l:named(l),'nothing':lambda t,l:0}
for least in (1,5,6,7,8):
  for k,f in keys.items():
    lists=right=8*0; votes=collections.Counter(); T=set(); tr=0
    for t,v in found.items():
        ls=[l for l in v['lists'] if right_ways(l)>=least]
        if not ls: continue
        T.add(t); b=min(f(t,l) for l in ls); ls=[l for l in ls if f(t,l)==b]
        for g in range(8):
            c=collections.Counter(text(a[g]) for l in ls for a,s in zip(l['answers'],l['shown']) if all(s) and a[g]); z=c.most_common(1)[0][0] if c else None; y=text(G[t][g]['output']); right+=z==y; lists+=1
            if g<4:
                vs=[text(q) for q,_ in whole[t]['votes'][g]][:2]; votes['two']+=y in vs; votes['with list']+=y in vs[:1]+[z] if z and z not in vs else y in vs; votes['n']+=1
    print(least,k,'| tasks',len(T),'list right',right,'of',lists,'| two answers',votes['two'],'with the list as second',votes['with list'],'of',votes['n'])
