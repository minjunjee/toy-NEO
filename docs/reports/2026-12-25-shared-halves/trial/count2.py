import json,collections,pickle,numpy as np,random
d=json.load(open("made/count.json")); R=d["rows"]; S={t:v for t,v in d["single"].items() if v[0]}
T=json.load(open("../parts/plan/made/parts_test.json")); P=T["parts"]
print("single-operation tasks",len(S)); 
bank=set(d["names22"]); print("of the 22 kinds:",sum(any(k in bank for k in v[1]) for v in S.values()),"turns or exchanges:",sum(not any(k in bank for k in v[1]) for v in S.values()))
# shared exact
two=[r for r in R if r["ft"]>1 and r["bt"]>1]; tb=collections.defaultdict(list); [tb[r["task"]].append(r) for r in two]
print("== tasks with a cut whose choice AND act are both shared (exact):",len(tb))
for t,v in sorted(tb.items()):
    for r in v: print(t,"single" if t in S else "      ",r["ft"],r["bt"],"|",r["choice"][:90],"||",r["act"][:110])
def best(f): return {r["task"] for r in R if f(r)}
any1=best(lambda r:(r["ft"]>1)!=(r["bt"]>1)); print("tasks with a cut with exactly one shared half",len(any1),"not counting tasks above",len(any1-set(tb)))
for name,f,size in (("choice shared, act private",lambda r:r["ft"]>1 and r["bt"]==1,"bl"),("act shared, choice private",lambda r:r["ft"]==1 and r["bt"]>1,"fl")):
    q=collections.defaultdict(list); [q[r["task"]].append((r[size],r["fl"],r["bl"])) for r in R if f(r)]; v=[min(x)[0] for x in q.values()]; print(name,"tasks",len(q),"smallest private half, lines: quartiles",np.quantile(v,(.25,.5,.75)) if v else None,{k:sum(x<=k for x in v) for k in (2,3,4,6,8,12)})
q=collections.defaultdict(list)
for r in R:
    if r["ft"]>1 and r["bt"]==1: q[r["task"]].append((r["bl"],r["fl"],"act private",r))
    if r["bt"]>1 and r["ft"]==1: q[r["task"]].append((r["fl"],r["bl"],"choice private",r))
b={t:min(v,key=lambda z:z[:2]) for t,v in q.items() if t not in tb}; v=[x[0] for x in b.values()]; w=[x[1] for x in b.values()]
print("one shared one private (and no cut with both shared):",len(b),"private half smallest over cuts, lines, median",np.median(v),np.quantile(v,(.25,.75)),"shared half lines median",np.median(w),"private<=4 lines",sum(x<=4 for x in v),"<=8",sum(x<=8 for x in v))
triv=[f for f,n in collections.Counter(r["front"] for r in R if r["ft"]>1).most_common(1)]
print("commonest choice",[r["choice"] for r in R if r["front"]==triv[0]][0],[r["ft"] for r in R if r["front"]==triv[0]][0])
