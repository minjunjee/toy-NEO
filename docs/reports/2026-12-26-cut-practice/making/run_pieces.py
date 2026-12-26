"""The wide bank: pieces cut from the verifiers that two or more training tasks can use in a list right on new RE-ARC grids, run on foreign grids of the pool of bank_pool.py. -> wide.pkl"""
from places import *
import collections, pickle, random, time, multiprocessing, numpy as np
from cut import run, tup, recolour, DSL, NUM, TASKS
import re
from bank import mark
from count27 import kinds
from best import settle
A=pickle.load(open("found_train.pkl","rb")); C=pickle.load(open("found_core.pkl","rb")); lib=pickle.load(open("library.pkl","rb"))
own=collections.defaultdict(list)
for X in (A,C):
    for t,(n,res,d,m,s) in X.items():
        for l,ok in res:
            if m and ok>=.9*m: own[t].append({g for g,_,_ in l})
keep=settle(own); users=collections.defaultdict(set)
for t,ls in keep.items():
    for l in ls:
        for g in l: users[g].add(t)
CAND=[g for g in users if g[0]!="hand"] if True else []
# text pieces that stand in two verifiers though no strict list was found with them
also=[g for g,ts in lib["tasks"].items() if len(ts)>=2 and g not in users]
d=np.load(SRC/"bank_pool.npz"); ends=np.cumsum(d["shape"].prod(1)); cells=np.split(d["cells"],ends[:-1]); G=[(str(t),c.reshape(s)) for t,s,c in zip(d["task"],d["shape"],cells)]
r=random.Random(1); by=collections.defaultdict(list)
for i,(t,g) in enumerate(G): by[t].append(i)
PICK=sorted(i for t in by for i in r.sample(by[t],min(5,len(by[t]))))
def job(s):
    named={NUM[n] for n in re.findall(r"\b[A-Z_]+\b",s) if n in NUM and 0<=NUM[n]<=9}; free=[c for c in range(1,10) if c not in named]; rng=random.Random(s); out=[]; t0=time.time(); slow=0
    for i in PICK:
        if slow>40: out.append((0,0)); continue
        g=tup(G[i][1].tolist()); t1=time.time(); y=run(s,g,.2); slow+=time.time()-t1>.15
        if y is None or len(y)*len(y[0])>400: out.append((0,0)); continue
        m=mark(np.array(y,np.int8)); st=1
        for _ in range(2):
            p=free[:]; rng.shuffle(p); to={c:c for c in range(10)}|dict(zip(free,p)); z=run(s,recolour(g,to),.2)
            if z!=recolour(y,to): st=0; break
        out.append((m,st))
    return s,out,time.time()-t0
if __name__=="__main__":
    print(len(CAND),"candidate groups used in strict lists of two tasks or more;",len(also),"more stand in two verifiers;",len(PICK),"grids of",len(by),"tasks",flush=True)
    with multiprocessing.Pool(72) as p: R={s:(np.array(o,np.int64),sec) for s,o,sec in p.imap_unordered(job,CAND+also)}
    pickle.dump({"R":R,"pick":PICK,"users":dict(users),"cand":CAND,"also":also,"task":[G[i][0] for i in PICK],"same":np.array([mark(G[i][1]) for i in PICK])},open("wide.pkl","wb")); print("done")
