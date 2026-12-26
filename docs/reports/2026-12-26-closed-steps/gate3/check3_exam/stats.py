import sys, pickle, collections, numpy as np, os, json, random
G=pickle.load(open("../../final/arc/gate_held.pkl","rb")); Q=pickle.load(open("../../final/arc/squares.pkl","rb")); P=pickle.load(open("practice.pkl","rb")); held=set(P["held"]); own,hfit=pickle.load(open("hand_own.pkl","rb"))
wd=lambda s:"a colour" if "=" in s else (s.split("|",1)[1] if s[0] in "om" else s)
fit=[{wd(z) for z in f} for f in G["fit"]]; free=np.array([i for i in range(402) if "a colour" not in fit[i]]); prac=[w for w in P["words"] if w not in held and w!="a colour"]
T=np.array([[w in fit[i] for w in prac] for i in free]); H_=np.array([[w in fit[i] for w in held] for i in free]); com=(T.astype(int)@T.T)>0; hcom=(H_.astype(int)@H_.T)>0; n=len(free); lo=np.tril(np.ones((n,n),bool),-1); none=~com&~hcom; rng=np.random.default_rng(0)
big=[k for k in range(len(prac)) if T[:,k].sum()>=8]
def stat(c,com_code=None):
    S=c[:,None]==c[None]; a=100*S[lo&com].mean(); z=100*S[lo&none].mean(); per={prac[k]:100*S[lo&(T[:,k][:,None]&T[:,k][None])].mean() for k in big}; o=dict(b=a,nothing=z,mean_over_words=np.mean(list(per.values())),median=np.median(list(per.values())),words_at_15=sum(v>=15 for v in per.values()),words=len(big))
    drop=[]
    for k in range(len(prac)): t=~T[:,k]; w=lo&com&t[:,None]&t[None]; drop.append((100*S[w].mean(),prac[k]))
    o["lowest without one word"]=min(drop)
    if com_code is not None:
        cc=np.array([com_code[w] for w in prac]); hit=c[:,None]==cc[None]; q=T.any(1); any_=[(hit[i]&T[i]).any() for i in range(n) if q[i]]; lot=[]
        for i in range(n):
            if q[i]:
                other=np.flatnonzero(~T[i]); lot.append(np.mean([hit[i][rng.choice(other,min(T[i].sum(),len(other)),replace=False)].any() for _ in range(50)]))
        o["reads the practised code of one of its words"]=100*np.mean(any_); o["of as many others"]=100*np.mean(lot)
    return o
def boot(c,B=400):
    S=c[:,None]==c[None]; A=[]
    for _ in range(B): w=np.bincount(rng.integers(0,n,n),minlength=n); W=np.outer(w,w)*lo; A.append(100*(W*S)[com].sum()/W[com].sum())
    return np.percentile(A,(2.5,97.5)).round(1),np.std(A).round(1)
f=lambda o:{k:(round(float(v),1) if not isinstance(v,tuple) else (round(float(v[0]),1),v[1])) for k,v in o.items()}
if __name__=="__main__":
    for name in ("few1855","few3000","colour3000"):
        if not os.path.exists(f"codes_{name}.pkl"): continue
        O=pickle.load(open(f"codes_{name}.pkl","rb")); c=O["held"][0][free,0]%256; print(name,f(stat(c,O["com"])),"| by lot of the tasks 95%",boot(c))
        h=O["hand"][0][:,0]%256; ok=O["hand"][1]; N=[Q["names"][k] for k in O["keys"]]; w=[wd(a) for a,_ in N]; r=collections.defaultdict(list)
        for i in range(600):
            for j in range(i):
                if O["keys"][i][0]==O["keys"][j][0] or N[i][1]==N[j][1] or "a colour" in (w[i],w[j]): continue
                r["same" if w[i]==w[j] else "other","both show the choice's marks" if own[i] and own[j] else "not"].append(h[i]==h[j])
        print("   3b by whether the marks shown are the choice's",{k:(len(v),round(100*np.mean(v),1)) for k,v in r.items()},"marks right of tasks that show the choice",round(100*ok[own].mean(),1),"others",round(100*ok[~own].mean(),1))
    codeof={w:900+k for k,w in enumerate(prac)}; r=np.random.default_rng(1); cnt=T.sum(0)
    def rd(pick,rest): return np.array([pick(i) if T[i].any() and pick(i) is not None else rest(i) for i in range(n)])
    uniq=lambda i:5000+i; spread=lambda i:int(r.integers(1000,1062))
    # words alone, the rest of the tasks spread over the other 63 codes
    for ws in (["*|all but largest"],["*|all but largest","cells|*|rare"]):
        g=lambda i,ws=ws:next((codeof[w] for w in ws if T[i,prac.index(w)]),None); print("ONLY",ws,"shared, the rest over 62 other codes by lot",f(stat(rd(g,spread),codeof)))
    for nm,pick in (("one of its words by lot",lambda i:codeof[prac[r.choice(np.flatnonzero(T[i]))]]),("its commonest",lambda i:codeof[prac[max(np.flatnonzero(T[i]),key=lambda k:cnt[k])]]),("its rarest",lambda i:codeof[prac[min(np.flatnonzero(T[i]),key=lambda k:cnt[k])]])):
        c=np.array([pick(i) if T[i].any() else uniq(i) for i in range(n)]); print("PERFECT, reads",nm,f(stat(c,codeof)))
    # as gate 2's finished network, and beside it one word shared
