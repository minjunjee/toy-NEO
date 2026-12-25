"""Every accepted list of a run written again with own.py: on the 8 judging and 8 measuring grids, and on 40 new RE-ARC grids; also every step left out, and the task's one-piece program."""
import json, sys, time
from own import *
run,lists,vectors,out,names=sys.argv[1:6]; S=Path(__file__).resolve().parents[2]; t0=time.time(); o=Own(run)
L=json.loads(Path(lists).read_text())['tasks']; G=json.loads((S/'lists/cache/grids-base-5e1ca03e.json').read_text()); F=json.loads((S/'check/work/fresh.json').read_text())
if vectors!='-': z=np.load(vectors); at={int(n):v for n,v in zip(z['numbers'],z['vectors'])}; prog=lambda rows:np.stack([[at[i] for i in r] for r in rows])
else: prog=lambda rows:np.array(rows)
H=Hand(); K={} if names=='-' else names_of(names); print(len(K),'names, known operations',sum(v in H.OP for v in K.values())); jobs,keys,res,does=[],[],{},[]
for t,v in L.items():
    if not v['accepted'] or os.environ.get('LONG') and len(v['accepted'][0]['steps'])<2: continue
    a=v['accepted'][0]; steps=[(prog(rows),ends) for rows,ends in a['steps']]; own=[(tup(p['input']),tup(p['output'])) for p in G['own'][t]]
    sets={'16':[(tup(p['input']),tup(p['output'])) for p in G['unseen'][t]],'fresh':[(tup(x),tup(y)) for x,y in F.get(t,[])]}; vec,num=o.read(own); one=(num if num is not None else vec); ends=[(len(y[0]),len(y)-1) for _,y in own]
    ways={'list':steps,'one piece':[(one,ends)],**({f'without {k}':steps[:k]+steps[k+1:] for k in range(len(steps))} if len(steps)>1 else {})}
    nm=[K.get(k) for k in a['numbers']]
    for w,l in ways.items():
        d=nm if w=='list' else [None] if w=='one piece' else [n for i,n in enumerate(nm) if i!=int(w.split()[1])]
        for name,ps in sets.items():
            if w.startswith('without') and name=='fresh': continue
            for i,(x,y) in enumerate(ps): jobs.append((x,l)); keys.append((t,w,name,i,y)); does.append(d)
print(len(jobs),'jobs',round(time.time()-t0),'s',flush=True)
for (t,w,name,i,y),z in zip(keys,o.run(jobs,lambda i,k,g:(H(does[i][k],g) if does[i][k] else None) or (keys[i][4] if k==len(jobs[i][1])-1 else None))): res.setdefault(t,{}).setdefault(w,{}).setdefault(name,[]).append(int(z==y))
Path(out).write_text(json.dumps(res)); same=diff=0
for t,r in res.items():
    a=L[t]['accepted'][0]; j,m=sum(r['list']['16'][:8]),sum(r['list']['16'][8:]); w=[sum(r[f'without {k}']['16'][:8]) for k in range(len(a['steps']))] if len(a['steps'])>1 else None; ok=(j,m)==(a['judge'],a['measure']); same+=ok; f=r['list']['fresh']; g=r['one piece']['fresh']
    if len(a['steps'])>1 or not ok: print(t,a['numbers'],'tool',a['judge'],a['without'],a['measure'],'| mine',j,w,m,'| fresh',f'{sum(f)}/{len(f)}','| one piece tool',L[t]['plain'],'mine',[sum(r['one piece']['16'][:8]),sum(r['one piece']['16'][8:])],'fresh',f'{sum(g)}/{len(g)}',L[t].get('doubt'))
print('lists with the same counts',same,'of',len(res),round(time.time()-t0),'s GiB',round(torch.cuda.max_memory_reserved()/2**30,2))
