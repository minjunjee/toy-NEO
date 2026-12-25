import json,collections,pickle,numpy as np
d=json.load(open("made/count.json")); R=d["rows"]; S={t for t,v in d["single"].items() if v[0]}; X=json.load(open("made/reach.json")); P=pickle.load(open("made/parts.pkl","rb"))
for r in R: r["F"]=r["B"]=False
for i,f,b in X["strict"]: R[i]["F"],R[i]["B"]=bool(f),bool(b)
cls={}
for s,k in (("choice","front"),("act","back")):
    h={(r["task"],r["value"]):r[k] for r in R}; users=collections.defaultdict(set); of={}
    for p in P[s]: q=h.get((p["task"],p["value"])); of[q]=p["class"]; users[p["class"]].update(p["tasks"])
    for r in R:
        c=of.get(r[k]); r[k+"c"]= c is not None and len(users[c])>1
for r in R: r["f"]=r["F"] or r["frontc"]; r["b"]=r["B"] or r["backc"]
two=collections.defaultdict(list); [two[r["task"]].append((r["fl"],r["bl"])) for r in R if r["f"] and r["b"]]
print("both halves shared, same up to a turn or a colour allowed:",len(two),"already one operation",len(set(two)&S),"both at most 8 lines",sum(any(a<=8 and b<=8 for a,b in v) for v in two.values()),sorted(two))
one=collections.defaultdict(list); [one[r["task"]].append(r["bl"] if r["f"] else r["fl"]) for r in R if r["f"]!=r["b"] and r["task"] not in two]; v=[min(x) for x in one.values()]
print("one shared one private",len(one),"private lines",np.quantile(v,(.25,.5,.75)),"<=2,4,8",[sum(q<=k for q in v) for k in (2,4,8)])
