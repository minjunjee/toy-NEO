"""Question 1 with other draws of the up to 8 readings, both runs on the same questions."""
import json, sys
import numpy as np
from pathlib import Path
S=Path(__file__).resolve().parents[1]; N='neo_on_arc_base_spliced_off_bank_all6_'
def load(d,r,how,name='practised kinds'): 
    f=S/f'results/ops{d}/operations-{N}{r}-questions.json'
    return {(t,n,k):ok for t,n,s,k,op,h,ok in json.loads(f.read_text()) if s==name and h==how} if f.exists() else None
def boot(a,b,B=10000):
    ts=sorted({k[0] for k in a}); at={t:i for i,t in enumerate(ts)}; w=np.random.default_rng(1).multinomial(len(ts),np.ones(len(ts))/len(ts),B); n=np.zeros((3,len(ts)))
    for k in a.keys()&b.keys(): n[:,at[k[0]]]+=(a[k],b[k],1)
    d=100*(w@n[1]-w@n[0])/(w@n[2]); return [round(float(x),1) for x in np.percentile(d,(2.5,97.5))]
m=lambda d:round(100*np.mean(list(d.values())),1)
for name in ('practised kinds','turns 1, 3, 6, 7','kinds held out','new combinations of practised parts','exchange','turns 2, 4, 5'):
    for how in ('its own fixed program','the first read, not chosen','the one most like the others','their mean','read fresh from one pair'):
        r=[]
        for d in ('','a','b'):
            a,b=load(d,'s42',how,name),load(d,'vectors_s42',how,name)
            if a and b: r.append(f"draw {d or '0'}: NEO {m(a)} vec {m(b)} {m(b)-m(a):+.1f} {boot(a,b)} n {len(a.keys()&b.keys())}")
        print(name,'|',how,'|',' || '.join(r))
