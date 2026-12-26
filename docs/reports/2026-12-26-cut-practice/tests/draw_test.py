"""Can every practised operation be drawn, is nothing kept back ever shown, and how quick is a draw?"""
import sys, collections, time; sys.dont_write_bytecode=True
J=str(__import__("pathlib").Path(__file__).resolve().parents[1]); sys.path[:0]=[J+"/src","/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42/src"]
import bank_practice as B, numpy as np, torch
assert B.__file__.startswith(J); t0=time.time(); p=B.Practice(True); print("loaded",round(time.time()-t0,1),"s;",len(B.DRAWN),"practised, kept back",len(B.KEPT_BACK))
c=collections.Counter(); at=collections.defaultdict(set); tk=collections.defaultdict(set); n=20000; t0=time.time(); back=np.array([i for k in B.KEPT_BACK for i in p.every[k]]); bad=0
w=B.shares(B.counts())
for s in range(n):
    q=p.draw(s,weights=w); c[q["kind"]]+=1; tab=p.bank.table; 
    for g in (*q["shown"],q["asked"]): at[q["kind"]].add(g); tk[q["kind"]].add(p.task[g]); bad+=bool((tab[g,back]==tab[g,q["op"]]).any()); assert not B.never(q["kind"],p.task[g]); pair=p.pair(g,q["op"]); assert pair["input"]!=pair["output"]
print("ms a draw",round(1000*(time.time()-t0)/n,2),"| pairs that a kept-back operation would make too",bad,"| kinds drawn",len(c),"least",c.most_common()[-6:],"most",c.most_common(3)); print("fewest different grids",sorted((len(v),str(k)[:50]) for k,v in at.items())[:8]); print("fewest tasks",sorted((len(v),str(k)[:50]) for k,v in tk.items())[:8])
k=B.counts(); k[1]+=100; k[0]+=95; k[0,-3:]=0; x=B.shares(k); print("three unlearned: their share",[round(v*len(x),2) for v in x[-3:]],"times the mean, the learned",round(x[0]*len(x),2),"sum",round(sum(x),3))
