"""Classes of pieces: the same up to the colours they name AND up to a turn or a mirror image, because training shows every question in all eight views. -> classes.pkl, and the ceilings with classes as the unit"""
from places import *
import pickle, collections, json, itertools, multiprocessing, numpy as np
from cut import run, under, swap, tup, h, CANON
import kinds, ops
from bank import _OPS, result
from best import *
import bank_practice as BP
P=pickle.load(open("wide.pkl","rb")); lib=pickle.load(open("library.pkl","rb")); PR=pickle.load(open("pieces.pkl","rb"))["probes"]
def view(g,k): a=np.array(g); a=np.rot90(a,k%4); a=a[:,::-1] if k>=4 else a; return tup(a.tolist())
def back(g,k): a=np.array(g); a=a[:,::-1] if k>=4 else a; return tup(np.rot90(a,-(k%4)).tolist())
def job(s):
    cs=lib["colours"][s]; rows=[]
    for order in itertools.permutations(cs) if len(cs)<=3 else [()]:
        to=swap(list(zip(order,CANON)))
        for k in range(8):
            r=[]
            for g in PR[:110]:
                y=under(s,back(g,k),to,.2); r.append(h(view(y,k)) if y is not None else 0)
            rows.append(r)
    return s,np.array(rows,np.int64)
def hand(o):
    r=[]
    for g in PR[:110]: y=result(ops.View(np.array(g,np.int8)),o); r.append(h(tup(y.tolist())) if y is not None else 0)
    return o,np.array(r,np.int64)
if __name__=="__main__":
    S_=list(P["R"]); HO=[o for o in _OPS if kinds.general(o) in set(BP.DRAWN+BP.HELD_OUT)]
    with multiprocessing.Pool(72) as p: V=dict(p.map(job,S_,chunksize=1)); HV=dict(p.map(hand,HO,chunksize=8))
    x=np.array([h(g) for g in PR[:110]]); users=P["users"]
    def same(a,b):
        both=(a>0)&(b>0); some=both&((a!=x)|(b!=x)); return some.sum()>=8 and both.sum()>=.5*((a>0)|(b>0)).sum() and (a==b)[some].mean()>=.9
    order=sorted(S_,key=lambda s:(-len(users.get(s,())),-len(lib["tasks"][s]),s.count("\n"),len(s))); cls={}; lead=[]
    # hand kinds first: does a piece do what an operation of the 27 practised or 5 held-out kinds does?
    hk={}
    HM=np.stack([HV[o] for o in HO]); HK=[kinds.general(o) for o in HO]
    for s in order:
        hit=None
        for r in V[s]:
            for j,q in enumerate(HM):
                if (q==r).mean()>.3 and same(q,r): hit=HK[j]; break
            if hit: break
        if hit: hk[s]=hit
    for s in order:
        if s in hk: cls[s]=("hand",hk[s]); continue
        for L in lead:
            if len(lib["colours"][L])!=len(lib["colours"][s]): continue
            if any(same(V[L][0],r) for r in V[s]): cls[s]=L; break
        else: lead.append(s); cls[s]=s
    pickle.dump({"cls":cls,"hk":hk,"lead":lead},open("classes.pkl","wb"))
    print(len(S_),"pieces ->",len(lead),"new classes;",len(hk),"do what a hand kind does:",dict(collections.Counter(map(str,hk.values()))))
    print("of the 27 practised kinds found by the cut:",len({k for k in hk.values() if k in BP.DRAWN}),"| of the 5 held out",len({k for k in hk.values() if k in BP.HELD_OUT}))
