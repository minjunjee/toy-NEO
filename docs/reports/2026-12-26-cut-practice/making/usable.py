"""What each piece does on the foreign grids: how many it changes, of how many tasks, how steady it is under other colours, how many lines it has -> rows.pkl"""
from places import *
import pickle, collections, json, numpy as np
import kinds
from bank import _OPS
P=pickle.load(open("wide.pkl","rb")); R,users,same=P["R"],P["users"],P["same"]; task=np.array(P["task"]); lib=pickle.load(open("library.pkl","rb"))
T=np.load(SRC/"bank_pool.npz")["table"][P["pick"]].astype(np.int64)
import re
from cut import NUM
named=lambda s: sorted({NUM[n] for n in re.findall(r"\b[A-Z_]+\b",s) if n in NUM and 0<=NUM[n]<=9} - {0,1,2,3})  # rough
H=(T!=0)&(T!=same[:,None])
kind=[kinds.general(o) for o in _OPS]
rows=[]
for s,(o,sec) in R.items():
    m,st=o[:,0],o[:,1]; ch=(m!=0)&(m!=same); good=ch&(st==1)
    # hand op that does the same on steady changed grids
    n=good.sum(); best=("",0)
    if n>=20:
        eq=(T[good]==m[good][:,None]).mean(0); j=int(eq.argmax()); best=(kind[j],round(float(eq[j]),2),_OPS[j])
    rows.append(dict(s=s,lines=s.count("\n")+1,use=len(users.get(s,())),changed=int(ch.sum()),good=int(n),tasks=len(set(task[good])),steady=round(float(good.sum()/max(1,ch.sum())),2),hand=best,sec=sec,ver=len(lib["tasks"][s])))
rows.sort(key=lambda r:(-r["use"],-r["ver"]))
print("pieces",len(rows)); 
C=[r for r in rows if r["use"]>=2]
print("settled",len(C),"| usable (>=40 grids of >=25 tasks, steady>=.5):",sum(r["good"]>=40 and r["tasks"]>=25 and r["steady"]>=.5 for r in C))
print("too few grids:",sum(not(r["good"]>=40 and r["tasks"]>=25) for r in C),"unsteady <.5:",sum(r["steady"]<.5 for r in C))
print("same as a hand op (>=.9):",sum(r["hand"][1]>=.9 for r in C))
import bank_practice as BP
DR=set(BP.DRAWN)
print("  of these one of the 27 practised kinds:",collections.Counter(str(r["hand"][0]) for r in C if r["hand"][1]>=.9 and r["hand"][0] in DR))
print("  others:",collections.Counter(str(r["hand"][0]) for r in C if r["hand"][1]>=.9 and r["hand"][0] not in DR))
for r in rows[:75]: print(r["use"],r["ver"],"lines",r["lines"],"chg",r["changed"],"good",r["good"],"tasks",r["tasks"],"st",r["steady"],"hand",r["hand"][:2],"|",r["s"].replace("\n","; ")[:110])
pickle.dump(rows,open("rows.pkl","wb"))
