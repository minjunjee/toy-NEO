"""written.py <name=checkpoint> ..   does the MODEL write those tasks as lists of fixed programs? One program for every step, read from one picture of another task (chosen among 8 on 8 pictures of others). The list is handed over (from the count).
Of up to 4 lists the best on 6 own pairs is kept and judged on 12 others. A list is right when every step writes its grid exactly, each step given the right grid before it: the same as running it through, but for lucky repairs. Beside it: in one go from three own pairs."""
import sys; A_=sys.argv[1:]; sys.argv=sys.argv[:1]
from remeasure import *
Z=pickle.load(open("out/written.pkl","rb")); RES={}
def pr(s,row): return C(*row) if len(row)==2 else A(*row)
def ask(m,items):
    """[(step, demonstration row, asked row)] -> right?"""
    z=out(m,[([pr(s,d)],pr(s,a)) for s,d,a in items]); return [bool(torch.equal(*told(l,t,a[0]))) if s[0]=="mark" else bool((l.argmax(-1)==t).all()) for (l,t),(s,d,a) in zip(z,items)]
for a in A_:
    name,path=a.split("=",1); m=model(path); F={}; sc={}
    for s,v in Z["examples"].items():
        if len(v)<10: continue
        k=min(8,len(v)//2); ok=ask(m,[(s,d,e) for d in v[:k] for e in v[k:]]); n=len(v)-k; w=[sum(ok[i*n:(i+1)*n]) for i in range(k)]; b=max(range(k),key=lambda i:(w[i],-i)); F[s]=v[b]; sc[s]=w[b]/n
    res={}
    for t,ls,rows,own in Z["tasks"]:
        best=None
        for l,rs in zip(ls,rows):
            if any(s not in F for s in l): continue
            items=[(i,(s,F[s],r)) for i,q in enumerate(rs) if q for s,r in zip(l,q)]; ok=ask(m,[x for _,x in items]); right=[q is not None for q in rs]
            for (i,_),o in zip(items,ok): right[i]&=o
            v=(sum(right[:6]),round(float(np.mean(right[6:])),2),len(l),[round(sc[s],2) for s in l]); best=v if best is None or v[0]>best[0] else best
        q=exact(m,[([C(*p) for p in own[:3]],C(*p)) for p in own[6:]]); res[t]=dict(list=best,one_go=round(float(np.mean(q)),2))
    RES[name]=res; print(name,"lists right on 80% of 12 pairs",sum(bool(v["list"]) and v["list"][1]>=.8 for v in res.values()),"of",len(res),"on half",sum(bool(v["list"]) and v["list"][1]>=.5 for v in res.values()),"| one go, 80%",sum(v["one_go"]>=.8 for v in res.values()),"| either",sum(v["one_go"]>=.8 or bool(v["list"]) and v["list"][1]>=.8 for v in res.values())); [print("  ",t,v) for t,v in res.items()]; sys.stdout.flush(); del m; torch.cuda.empty_cache()
json.dump(RES,open("out/written.json","w"))
