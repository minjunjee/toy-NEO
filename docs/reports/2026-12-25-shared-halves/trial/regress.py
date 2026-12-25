"""found afterwards, not an experiment: how much of 'shared' is left in arm C (and in the stopped run) when lines, kind, bank form and 'must compare' are held equal? Least squares over classes, intervals by drawing classes again."""
import json,sys,collections,numpy as np
from posthoc import kind
I=json.load(open("made/arms.json"))["parts"]; rng=np.random.default_rng(3)
def users(f):
    u=collections.defaultdict(set)
    for q in I[f]: u[q["class"]].update(q["tasks"])
    return u
for n in ("C","long100"):
    M=json.load(open(f"out/{n}.measure.json"))["rows"]
    for f in ("choice","act"):
        u=users(f); g=collections.defaultdict(list)
        for p in "ABR":
            for h,(r,t) in M[f"{p} {f} alone"]["each half"].items(): q=I[f][int(h)]; g[q["class"]].append((r,t,q,p))
        X,y,w=[],[],[]
        for c,v in g.items():
            q=v[0][2]; X.append([1,float(v[0][3]=="A"),q["lines"],float("in the bank as" in q),float(q["kind"]=="object"),float(q["kind"]=="objects"),float(bool(q.get("paints"))) if f=="act" else float(kind(q).startswith("compares"))]); y.append(sum(a for a,*_ in v)/sum(b for _,b,*_ in v))
        X,y=np.array(X),np.array(y); fit=lambda i:np.linalg.lstsq(X[i],y[i],rcond=None)[0]; b=fit(np.arange(len(y))); B=np.array([fit(rng.integers(len(y),size=len(y))) for _ in range(2000)])
        print(n,f,"classes",len(y),"plain difference shared - private",round(100*(y[X[:,1]==1].mean()-y[X[:,1]==0].mean())),"held equal",{k:(round(100*b[i]),[round(100*float(np.quantile(B[:,i],q))) for q in (.025,.975)]) for i,k in ((1,"shared"),(2,"a line more"),(3,"bank form"),(6,"only paints" if f=="act" else "must compare"))})
