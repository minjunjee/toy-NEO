import json,numpy as np,collections
T=json.load(open("../parts/plan/made/parts_test.json")); P=T["parts"]; t=np.load("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_parts/src/parts_table.npz")
asked={"choice":t["choice_asked"],"act":t["joined"].any(0)}; cl={"choice":t["choice_class"],"act":t["act_class"]}
for s in P:
    un=collections.defaultdict(set); [un[int(cl[s][i])].update(p["tasks"]) for i,p in enumerate(P[s])]
    print("=====",s,len(P[s]),"practised",int(asked[s].sum()))
    for i in sorted(range(len(P[s])),key=lambda i:-len(P[s][i]["tasks"])):
        p=P[s][i]
        if len(p["tasks"])>1 or len(un[int(cl[s][i])])>1: print(i,"cl",int(cl[s][i]),"tasks",len(p["tasks"]),"class tasks",len(un[int(cl[s][i])]),"practised",bool(asked[s][i]),"lines",p["lines"],p["kind"],"bank:",p.get("in the bank as"),"ground" if p.get("ground") else "","paints" if p.get("paints") else "","size" if p.get("size only") else "","|",p["text"].strip().replace("\n"," ; ")[:170])
print({k:(t[k].shape,t[k].dtype) for k in t.files if t[k].ndim})
