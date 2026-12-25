"""How often is a list that fits only three pairs also right on others? Training tasks, three own pairs shown (as an ARC task shows), judged on 12 others: for the share of evaluation lists that are accidents."""
import sys, json, random; N=int(sys.argv[1]); sys.argv=["x","1","training"]
from multiprocessing import Pool
import lists2 as L, mine as M
def job(t):
    v=[p for p in M.pictures(t) if len(p[0])*len(p[0][0])<=300]; random.Random("three "+t).shuffle(v); r=L.job((t,v[:3])) if len(v)>=9 else dict(one=[],two=[]); test=v[3:15]; old=lambda h:h[0]=="old"
    def share(g): return sum((z:=(L.does(g[0],x) if len(g)==2 else x)) is not None and L.does(g[-1],z)==y for x,y in test)/max(1,len(test))
    o=[[tuple(h)] for h in r["one"]]+[[tuple(a),tuple(b)] for a,b in r["two"]]; base=[g for g in o if all(old(h) for h in g)]; new=[g for g in o if not all(old(h) for h in g)]
    return t,bool(base),(max(map(share,new[:12])),sum(map(share,new[:12]))/len(new[:12])) if new else None
if __name__=="__main__":
    T=sorted(M.PROG)
    with Pool(N) as p: R=p.map(job,T,chunksize=1)
    q=[r for r in R if r[2] and not r[1]]; print("400 training tasks, three pairs shown: tasks with a list that needs a shared half and none of old operations",len(q),"| best of up to 12 lists right on 80% of 12 other pairs",sum(r[2][0]>=.8 for r in q),"| a list picked blindly is right on",round(100*sum(r[2][1] for r in q)/max(1,len(q))),"% of other pairs",[(r[0],round(r[2][0],2)) for r in q])
