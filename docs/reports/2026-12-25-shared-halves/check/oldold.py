"""For the tasks that only the shared halves seem to add: does a list of two OLD operations write them after all? Every pair of old operations, no cap."""
import sys, json; N=sys.argv[1]; WH=sys.argv[2]; sys.argv=["x","1",WH]
from multiprocessing import Pool
import lists2 as L, mine as M
def job(q):
    n,ps=q; ps=sorted(ps,key=lambda p:len(p[0])*len(p[0][0])); x,y=ps[len(ps)//3]; first={}
    for i in range(len(L.OLD)):
        z=L.does(("old",i),x)
        if z is not None: first.setdefault(z,[]).append(i)
    out=[]
    for z,a in first.items():
        for k in range(len(L.OLD)):
            if L.does(("old",k),z)==y:
                for i in a:
                    if all((w:=L.does(("old",i),p[0])) is not None and L.does(("old",k),w)==p[1] for p in ps): out.append((L.OLD[i],L.OLD[k]))
    return n,out[:3]
if __name__=="__main__":
    d=json.load(open(f"out/lists2_{WH}.json"))["tasks"]; old=lambda h:h[0]=="old"
    T=[t["name"] for t in d if (t["one"] or t["two"]) and not any(old(h) for h in t["one"]) and not any(old(a) and old(b) for a,b in t["two"])]
    if WH=="training": Q=[(t,L.own(t)) for t in T]
    else: Q=[(t,[(tuple(map(tuple,p["input"])),tuple(map(tuple,p["output"]))) for p in json.loads(M.Path(f"/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation/{t}.json").read_text())["train"]]) for t in T]
    with Pool(int(N)) as p: R=p.map(job,Q,chunksize=1)
    for n,o in R: print(n,o[:1])
    print("asked",len(R),"written by two old operations after all",[n for n,o in R if o])
