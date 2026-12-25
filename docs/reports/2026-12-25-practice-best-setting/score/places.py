"""Training tasks: which two of (vote first, vote second, list first, list second) are best to hand in?"""
import sys; sys.argv=['x','training']
from weigh import *
import re
ARC=Path('/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training'); FAM=json.loads((OUT/'acts.json').read_text())['families']
def swap(t,l):
    "an exchange as first step of two colours of which one is in no demonstration input"
    seen={x for p in json.loads((ARC/f'{t}.json').read_text())['train'] for r in p['input'] for x in r}; a=l['acts'][0]; return a[0]!='alone' and FAM[a[0]]['either'] and len(a[1])==2 and not set(a[1])<=seen
for least in (1,3,5,6,7,8):
    c=collections.Counter(); ev=collections.Counter(); T=set()
    for t,v in found.items():
        if t not in whole: continue
        keep=[l for l in v['lists'] if right_ways(l)>=least]; keep=[l for l in keep if not swap(t,l)] or keep
        if not keep: continue
        T.add(t)
        for g in range(4):
            y=text(G[t][g]['output']); R=lists_say({'lists':keep},g,least=least)['ranked']; L=[a for a,_ in R]; V=[text(z) for z,_ in whole[t]['votes'][g]]+[None,None]
            c['n']+=1; c['vote']+=y in V[:2]
            pick=lambda *o:list(dict.fromkeys(x for x in o if x))[:2]
            c['vote1,list1,vote2']+=y in pick(V[0],*L[:1],V[1]); c['vote1,list1,list2,vote2']+=y in pick(V[0],*L[:2],V[1]); c['list1,list2,vote1']+=y in pick(*L[:2],V[0]); c['list1,vote1 only where lists agree in all voices, else vote1,vote2']+=y in (pick(V[0],*L[:1],V[1]) if len(L)==1 else V[:2])
            if L and L[0]==V[0]: ev['same first']+=1; ev['  right']+=y==V[0]; ev['  vote second right']+=y==V[1]; ev['  list second right']+=len(L)>1 and y==L[1]
            elif L: ev['differ']+=1; ev['  d list']+=y==L[0]; ev['  d vote first']+=y==V[0]; ev['  d vote second']+=y==V[1]; ev['  d list second']+=len(L)>1 and y==L[1]
    print(least,len(T),dict(c),dict(ev))
# halves of the tasks: the library was read from the grids of one of them
sys.path.insert(0,'/home/minjun_dev/toy-NEO/scripts/arc')
import random
half=lambda t: random.Random(f"half {t}").random()<.5
for h in (True,False):
    n=a=b=0; gain=[];ls=ones=0
    for t,v in found.items():
        keep=[l for l in v['lists'] if right_ways(l)>=5]; keep=[l for l in keep if not swap(t,l)] or keep
        if not keep or half(t)!=h: continue
        x=0
        for g in range(4):
            y=text(G[t][g]['output']); L=lists_say({'lists':keep},g,least=5)['answer']; V=[text(z) for z,_ in whole[t]['votes'][g]]; n+=1; a+=y in V[:2]; b+=y in list(dict.fromkeys(x for x in (V[:1]+[L]+V[1:2]) if x))[:2]; ls+=L==y; o=whole[t]['one'][g]; ones+=o is not None and text(o)==y
    print('tasks whose grids made the library' if h else 'the other tasks',n//4,'tasks; two vote answers',a,'with the list',b,'of',n,'list alone',ls,'one piece',ones)
