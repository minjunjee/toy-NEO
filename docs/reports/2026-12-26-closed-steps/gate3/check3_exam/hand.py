import sys, pickle, random, collections, numpy as np
sys.dont_write_bytecode=True; sys.path.insert(0,"/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src"); import bank, ops
Q=pickle.load(open("../../final/arc/squares.pkl","rb")); T=Q["tasks"]; keys=sorted(T,key=str); random.Random(1).shuffle(keys); keys=keys[:600]
def cells(x,s):
    v=ops.View(x); t=v.which(s)
    if t is None: return None
    c=np.zeros(v.g.size,bool); [c.__setitem__(z.cells,True) for z in t]; return c
c=collections.Counter(); ex=[]
for k in keys:
    a,d=Q["names"][k]; ok=[(v:=cells(x,a)) is not None and (v==m.ravel()).all() for x,_,m in T[k]]; c[all(ok)]+=1; c["deed "+str(d[0]),all(ok)]+=1
    if not all(ok) and len(ex)<2: ex.append((k,a,d,ok,T[k][0]))
print(c)
for k,a,d,ok,(x,y,m) in ex: print(k,a,d,ok); print(x); print(y); print(m.astype(int)); print(cells(x,a).reshape(x.shape).astype(int))
