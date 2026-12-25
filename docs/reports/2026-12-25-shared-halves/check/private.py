"""One half shared, one private: how many tasks, how long is the private half, and how often is the shared half only 'everything that is not ground' or 'paint the marked cells'?"""
import json, collections, numpy as np, sys
sys.dont_write_bytecode=True
from recount2 import R, front
from recount1 import own
D=json.load(open("out/shared.json")); S=D["sign"]; F,B=collections.defaultdict(set),collections.defaultdict(set)
for i,(f,b) in enumerate(S):
    if f: F[f].add(R[i]["task"])
    if b: B[b].add(R[i]["task"])
big=max(F,key=lambda k:len(F[k])); print("commonest choice is in",len(F[big]),"tasks:",next(R[i] for i in range(len(R)) if S[i][0]==big)["kind"])
for label,pr in (("same on common probes",True),("does the job on this task's pictures",False)):
    one,both,triv={},set(),{}
    for q in D["tasks"]:
        t=q["task"]
        for i,fs,bs in q["cuts"]:
            f=[k for k in fs if not pr or S[k][0] and S[k][0]==S[i][0]]; b=[k for k in bs if not pr or S[k][1] and S[k][1]==S[i][1]]
            if f and b: both.add(t)
            elif f or b:
                v=(R[i]["bl"],R[i]["fl"]) if f else (R[i]["fl"],R[i]["bl"]); tr=bool(f) and any(S[k][0]==big for k in [i]+f)
                if t not in one or v<one[t]: one[t]=v
                if not tr and (t not in triv or v<triv[t]): triv[t]=v
    apart={q["task"] for q in D["tasks"] if q["cuts"]}
    for l,d in (("",one),(" (shared half not 'everything not ground')",triv)):
        v={t:x for t,x in d.items() if t not in both}; p=np.array([x[0] for x in v.values()]); print(label+l,": both",len(both),"| one shared",len(v),"private half lines, quartiles",np.quantile(p,(.25,.5,.75)),"at most 4 / 8",(p<=4).sum(),(p<=8).sum(),"shared half median",np.median([x[1] for x in v.values()]))
    print("   come apart",len(apart),"no shared half",len(apart-both-set(one)))
