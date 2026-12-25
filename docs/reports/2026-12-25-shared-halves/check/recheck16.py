"""CPU. For each of the 16 tasks: over ALL lists found, the best share right on 100 other pairs, any size and small only."""
import sys, json, random; sys.argv=["x","1","training"]
from multiprocessing import Pool
import lists2 as L, mine as M
T={t["name"]:t for t in json.load(open("out/lists2_training.json"))["tasks"]}
NEW="0b148d64 1f85a75f 23b5c85d 39a8645d 44d8ac46 5582e5ca be94b721 c1d99e64 1c786137 25d8a9c8 7b6016b9 7f4411dc 91714a58 928ad970 b9b7f026".split()
def go(l,x):
    for h in l:
        x=L.does(h,x)
        if x is None: return None
    return x
def f(t):
    r=T[t]; cand=[[tuple(h)] for h in r["one"]]+[[tuple(a),tuple(b)] for a,b in r["two"]]; ps=M.pictures(t); random.Random("recheck "+t).shuffle(ps); ps=ps[:300]; res={}
    size=lambda p:max(len(p[0])*len(p[0][0]),len(p[1])*len(p[1][0]))
    sm=[p for p in ps if size(p)<=250][:100]; al=ps[:100]
    for n,v in (("any",al),("small",sm)):
        s=sorted(((sum(go(l,x)==y for x,y in v)/max(1,len(v)),str(l)) for l in cand),reverse=True); res[n]=(len(v),[round(q,2) for q,_ in s[:3]],s[0][1] if s else None)
    return t,len(r["one"]),len(r["two"]),res
if __name__=="__main__":
    with Pool(15) as p:
        for r in p.imap(f,NEW,chunksize=1): print(*r,flush=True)
