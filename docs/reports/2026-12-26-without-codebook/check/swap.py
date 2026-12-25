"""Does a library step carry the operation only, or the task it was read on? Own code.
1. In every accepted list of two or more library steps, each step (and all of them) is replaced by readings of the same operation from pairs of OTHER tasks (not the asked one, not the library's own reading); right on 56 new grids.
2. Every library program of an accepted list is run on new inputs of the very task its pair came from, where that task's rule and the operation give different answers: which of the two does it write? And on grids of other tasks."""
import json, sys, time, collections, random
from own import *
run,lists,vectors,names,pool,out=sys.argv[1:7]; S=Path(__file__).resolve().parents[2]; t0=time.time(); o=Own(run); H=Hand()
L=json.loads(Path(lists).read_text())['tasks']; G=json.loads((S/'lists/cache/grids-base-5e1ca03e.json').read_text()); F=json.loads((S/'check/work/fresh.json').read_text()); K=json.loads(Path(names).read_text()); Z=np.load(pool); num=len(Z['numbers'])>0
if vectors!='-': z=np.load(vectors); at={int(n):v for n,v in zip(z['numbers'],z['vectors'])}; prog=lambda rows:np.stack([[at[i] for i in r] for r in rows])
else: prog=lambda rows:np.array(rows)
do=H
row=lambda j:Z['numbers'][j] if num else Z['vectors'][j]
res={'swap':{},'source':{}}; jobs,keys,does=[],[],[]
for t,v in L.items():
    if not v['accepted']: continue
    a=v['accepted'][0]
    if len(a['numbers'])<2 or 'private' in a['numbers'] or v.get('doubt'): continue
    steps=[(prog(r),e) for r,e in a['steps']]; ps=[(tup(p['input']),tup(p['output'])) for p in G['unseen'][t]]+[(tup(x),tup(y)) for x,y in F[t]]; res['swap'][t]={'numbers':a['numbers'],'does':[K[str(k)]['does'][0][0] for k in a['numbers']],'grids':len(ps)}
    alt=[]
    for k in a['numbers']:
        name=K[str(k)]['does'][0][0]; js=[int(j) for j in np.flatnonzero(Z['op']==name) if j!=Z['who'][k] and Z['task'][j]!=t]; alt.append(js[:8])
    res['swap'][t]['readings']=[[str(Z['task'][j]) for j in js] for js in alt]; res['swap'][t]['different from the library program']=[int(sum(not np.array_equal(row(j),steps[i][0][0]) if num else float(row(j).ravel()@steps[i][0][0].ravel())/6<.9999 for j in js)) for i,js in enumerate(alt)]
    ways=[('list',-1,steps)]+[(f'step {i}',j,steps[:i]+[(row(j)[None],None)]+steps[i+1:]) for i,js in enumerate(alt) for j in js]+[('all',n,[(row(js[n])[None],None) for js in alt]) for n in range(min(map(len,alt)))]
    for w,j,l in ways:
        for x,y in ps: jobs.append((x,l)); keys.append((t,w,j,y)); does.append([K[str(k)]['does'][0][0] for k in a['numbers']])
print(len(jobs),'swap jobs',round(time.time()-t0),'s',flush=True); c=collections.defaultdict(lambda:collections.defaultdict(list))
for (t,w,j,y),z in zip(keys,o.run(jobs,lambda i,k,g:H(does[i][k],g))): c[t][w,j].append(z==y)
for t,d in c.items():
    n=res['swap'][t]['grids']; r=res['swap'][t]; r['right']={}
    for (w,j),v in d.items(): r['right'].setdefault(w,[]).append(int(sum(v)))
    print(t,r['numbers'],r['does'],'of',n,'|',{w:(v if w=='list' else (round(float(np.mean(v)),1),v)) for w,v in r['right'].items()},'different readings',r['different from the library program'],flush=True)
# 2. on the task it came from
used=sorted({k for v in L.values() if v['accepted'] for k in v['accepted'][0]['numbers'] if k!='private'}); lib=np.load(sys.argv[7]).reshape(-1,6,32) if not num else np.array(json.loads(Path(sys.argv[7]).read_text())); rng=random.Random(8); jobs,keys=[],[]; T=sorted(G['unseen'])
for k in used:
    name=K[str(k)]['does'][0][0]; src=str(Z['task'][Z['who'][k]])
    for where,ts in (('its source task',[(src,i) for i in range(16)]),('other tasks',[(u,rng.randrange(8)) for u in rng.sample([u for u in T if u!=src],60)])):
        for u,i in ts:
            p=G['unseen'][u][i]; x,y=tup(p['input']),tup(p['output'])
            if len(x)*len(x[0])>200: continue
            n=np.bincount(np.array(x).ravel(),minlength=10)
            if (n==n.max()).sum()!=1: continue
            w=do(name,x)
            if w is None or w==x or len(w)*len(w[0])>400: continue
            jobs.append((x,[(lib[k][None],None)])); keys.append((k,where,u,w,y))
c=collections.defaultdict(lambda:[0,0,0,0])
for (k,where,u,w,y),z in zip(keys,o.run(jobs,lambda i,k,g:keys[i][3])):
    r=c[where]; r[0]+=1; r[1]+=z==w; r[2]+=w!=y; r[3]+=(z==y and w!=y); q=res['source'].setdefault(str(k),{'does':K[str(k)]['does'][0][0],'source':str(Z['task'][Z['who'][k]]),'its source task':[0,0,0],'other tasks':[0,0,0]})[where]; q[0]+=1; q[1]+=int(z==w); q[2]+=int(z==y and w!=y)
for w,r in c.items(): print(w,'| grids',r[0],'| wrote the operation',r[1],'| where the task has another answer',r[2],'| wrote the task answer',r[3])
res['summary']={k:list(map(int,v)) for k,v in c.items()}; Path(out).write_text(json.dumps(res)); print(round(time.time()-t0),'s')
