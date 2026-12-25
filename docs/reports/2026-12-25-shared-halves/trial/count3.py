import json,collections,numpy as np
d=json.load(open("made/count.json")); R=d["rows"]; S={t:v for t,v in d["single"].items() if v[0]}; X=json.load(open("made/reach.json")); T=json.load(open("../parts/plan/made/parts_test.json")); P=T["parts"]
for i,f,b in X["strict"]: R[i]["F"],R[i]["B"]=f or [],b or []
for r in R: r.setdefault("F",[]); r.setdefault("B",[])
bank=set(d["names22"]); kinds22={t for t,v in S.items() if any(k in bank for k in v[1])}
tasks={r["task"] for r in R}
two=collections.defaultdict(list); [two[r["task"]].append(r) for r in R if r["F"] and r["B"]]
print("STRICT both halves shared, same cut:",len(two),"of them single operations",sorted(t for t in two if t in S))
for t,v in sorted(two.items()): r=min(v,key=lambda r:r["fl"]+r["bl"]); print("  ",t,t in S,"lines",r["fl"],r["bl"],"with",r["F"][:3],r["B"][:3],r["choice"][:80],"||",r["act"][:90])
both8=[t for t,v in two.items() if any(r["fl"]<=8 and r["bl"]<=8 for r in v)]; print("both <=8 lines",len(both8))
one=collections.defaultdict(list)
for r in R:
    if bool(r["F"])!=bool(r["B"]): one[r["task"]].append((r["bl"],r["fl"],"act private") if r["F"] else (r["fl"],r["bl"],"choice private"))
for lab,keep in (("all",lambda t:True),("without tasks above",lambda t:t not in two)):
    v={t:min(z) for t,z in one.items() if keep(t)}; q=[z[0] for z in v.values()]; print("one shared, one private",lab,len(v),collections.Counter(z[2] for z in v.values()),"private lines quartiles",np.quantile(q,(.25,.5,.75)),"<=2,4,8:",[sum(x<=k for x in q) for k in (2,4,8)],"shared half median lines",np.median([z[1] for z in v.values()]))
sh=lambda s:{r["task"] for r in R if r[s]}
print("tasks with a shared choice",len(sh("F")),"with a shared act",len(sh("B")),"either",len(sh("F")|sh("B")),"no shared half but come apart",len(tasks-sh("F")-sh("B")),"do not come apart",400-len(tasks))
# without the trivial choice 'everything not ground'
tr=max(collections.Counter(r["front"] for r in R).items(),key=lambda k:k[1])[0]
print("without the commonest choice: shared choice",len({r["task"] for r in R if r["F"] and r["front"]!=tr}))
Y={w:{t:v for t,k,v in X["reach"] if k==w and v} for w in ("A","all")}
print("WRITTEN by two halves of A:",len(Y["A"]),"already one operation:",len([t for t in Y["A"] if t in S]),"of the 22 kinds",len([t for t in Y["A"] if t in kinds22]))
for t,v in Y["A"].items(): print("  ",t,"one operation "+S[t][1][0] if t in S else "NEW",len(v),v[:2])
print("written by any two practised-library halves",len(Y["all"]),"already one operation",len([t for t in Y["all"] if t in S]))
Ac={t for p in P["choice"] if len(p["tasks"])>1 for t in p["tasks"]}; Ab={t for p in P["act"] if len(p["tasks"])>1 for t in p["tasks"]}
print("tasks behind A: choices",len(Ac),"acts",len(Ab),"together",len(Ac|Ab),"without the commonest choice",len({t for p in P["choice"] if 1<len(p["tasks"])<111 for t in p["tasks"]}|Ab),"| single operations of the 22 kinds among them",len((Ac|Ab)&kinds22),"any single operation",len((Ac|Ab)&set(S)))
print("acts A: tasks",len(Ab),"single 22",len(Ab&kinds22),"| choices A single 22",len(Ac&kinds22)); print("22-kind tasks",sorted(kinds22))
