import gzip, json, collections
import numpy as np
from pathlib import Path
S=Path(__file__).resolve().parents[1]; B=S.parent; N='neo_on_arc_base_spliced_off_bank_all6_'
G=json.loads((B.parent/'colour/acts/lists-new.json').read_text()); A={}
for r in ('s42','vectors_s42'):
    d=collections.defaultdict(list)
    for t,n,a,*_ in json.loads(gzip.open(B/f'cost/answers-{N}{r}.json.gz').read()): d[t].append(a==G['unseen'][t][n]['output'])
    A[r]=d
T=sorted(A['s42']); x=np.array([np.mean(A['vectors_s42'][t])-np.mean(A['s42'][t]) for t in T]); g=np.random.default_rng(3); b=100*x[g.integers(0,len(x),(10000,len(x)))].mean(1)
print('new grids of the training tasks: NEO',round(100*np.mean([np.mean(A['s42'][t]) for t in T]),1),'vec',round(100*np.mean([np.mean(A['vectors_s42'][t]) for t in T]),1),'diff',round(100*x.mean(),1),np.percentile(b,(2.5,97.5)).round(1),{len(v) for v in A['s42'].values()})
q=lambda f,name:{(t,n,k):ok for t,n,s,k,op,h,ok in json.loads(Path(f).read_text()) if s==name and h=='its own fixed program'}
for name in ('practised kinds','turns 1, 3, 6, 7'):
    a=q(S/'results/opsnone/operations-neo_on_arc_base_spliced_off_vectors_s42-questions.json',name); c=q(S/f'results/ops/operations-{N}vectors_s42-questions.json',name); ts=sorted({k[0] for k in a}); at={t:i for i,t in enumerate(ts)}; n=np.zeros((3,len(ts)))
    for k in a.keys()&c.keys(): n[:,at[k[0]]]+=(a[k],c[k],1)
    w=g.multinomial(len(ts),np.ones(len(ts))/len(ts),10000); d=100*(w@n[1]-w@n[0])/(w@n[2]); print(name,'no codebook: without practice',round(100*n[0].sum()/n[2].sum(),1),'with',round(100*n[1].sum()/n[2].sum(),1),'diff',round(100*(n[1]-n[0]).sum()/n[2].sum(),1),np.percentile(d,(2.5,97.5)).round(1),int(n[2].sum()),'questions',len(ts),'tasks')
