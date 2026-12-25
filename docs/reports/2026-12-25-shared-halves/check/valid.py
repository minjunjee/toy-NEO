"""Do the lists found by lists.py hold on 40 other own RE-ARC pairs (up to 900 cells)? And the colleague's tasks that my twelve pictures missed.   valid.py <processes>"""
import sys, json, random, ast; procs=int(sys.argv[1]); sys.argv=["lists.py","1","training"]
from multiprocessing import Pool
import lists as L, mine as M
d=json.load(open("out/lists_training.json")); old=lambda h:h[0]=="old"
def big(h,x):
    if not old(h): return L.does(h,x)
    try: z=L.ops.do(L.ops.View(L.np.asarray(x,L.np.int8)),L.OLD[h[1]])
    except Exception: return None
    return None if z is None or z.size==0 else tuple(map(tuple,z.tolist()))
def job(t):
    n=t["name"]; used={p[0] for p in L.own(n)}; ps=[p for p in M.pictures(n) if p[0] not in used]; random.Random("valid"+n).shuffle(ps); ps=ps[:40]; out={}
    def share(f): return sum(f(x)==y for x,y in ps)/len(ps)
    def two(a,b,x): z=big(a,x); return None if z is None else big(b,z)
    one=[tuple(h) for h in t["one"]]
    for k,v in (("one old",[h for h in one if old(h)]),("one shared",[h for h in one if not old(h)])):
        if v: out[k]=max(share(lambda x:big(h,x)) for h in v[:12])
    tw=[(tuple(a),tuple(b)) for a,b in t["two"]]
    for k,v in (("two old",[g for g in tw if old(g[0]) and old(g[1])]),("two with shared",[g for g in tw if not(old(g[0]) and old(g[1]))])):
        if v: out[k]=max(share(lambda x:two(*g,x)) for g in v[:12])
    return n,out
if __name__=="__main__":
    T=[t for t in d["tasks"] if t["one"] or t["two"]]
    with Pool(procs) as p: R=dict(p.map(job,T,chunksize=1))
    json.dump(R,open("out/valid.json","w")); print("choices, acts of A:",len(L.CS),len(L.BS))
    base={n for n,o in R.items() if max(o.get("one old",0),o.get("two old",0))>=.8}; a1={n for n,o in R.items() if o.get("one shared",0)>=.8}; a2={n for n,o in R.items() if o.get("two with shared",0)>=.8}
    print("hold on 80% of 40 other pairs: old operations alone, one or two",len(base),"| one shared step",len(a1),"new",len(a1-base),sorted(a1-base),"| two steps with a shared one",len(a2),"new, beyond both",len(a2-a1-base),sorted(a2-a1-base))
    for n,o in sorted(R.items()):
        if n not in base: print(n,{k:round(v,2) for k,v in o.items()})
