"""The largest set of training tasks written by a choice and an act where every half used serves tasks of at least two different RULES, judged by what it does on the tasks' own pictures (not by equality on foreign probes).
Two tasks are one rule when one task's program (its own choice and act) writes the other. Halves that differ only in a named colour are one. From out/shared.json + my own cuts."""
import json, re, sys, collections
sys.dont_write_bytecode=True
import mine as M
from recount2 import plain, R
D=json.load(open("out/shared.json")); single={t for t,v in json.load(open("../made/count.json"))["single"].items() if v[0]}
NUM="ZERO|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE"
name=lambda i,back:(R[i]["kind"],re.sub(rf"\b({NUM})\b","COLOUR",plain(R[i]["task"],R[i]["var"],back)))
FN=[name(i,False) for i in range(len(R))]; BN=[name(i,True) for i in range(len(R))]
ways=collections.defaultdict(list); root={t:t for t in M.PROG}
def find(t):
    while root[t]!=t: t=root[t]
    return t
for q in D["tasks"]:
    t=q["task"]
    for i,fs,bs in q["cuts"]: ways[t].append(([i]+fs,[i]+bs))
    for fs,bs in q["others"]: ways[t].append((fs,bs))
    for fs,bs in ways[t]:
        for p in ({R[i]["task"] for i in fs}&{R[i]["task"] for i in bs})-{t}: root[find(p)]=find(t)
rules=len({find(t) for t in ways}); print("tasks that come apart or are written by others",len(ways),"rules",rules)
for short in (None,8):
    W={t:[({FN[i] for i in fs if not short or R[i]["fl"]<=short},{BN[i] for i in bs if not short or R[i]["bl"]<=short}) for fs,bs in v] for t,v in ways.items()}
    keepF,keepB=None,None
    while True:
        TF,TB=collections.defaultdict(set),collections.defaultdict(set); alive=set()
        for t,v in W.items():
            for f,b in v:
                f=f if keepF is None else f&keepF; b=b if keepB is None else b&keepB
                if f and b: alive.add(t); [TF[x].add(find(t)) for x in f]; [TB[x].add(find(t)) for x in b]
        nF,nB={x for x,v in TF.items() if len(v)>1},{x for x,v in TB.items() if len(v)>1}
        if nF==keepF and nB==keepB: break
        keepF,keepB=nF,nB
    print("halves of at most",short,"lines:" if short else "(any length):","tasks",len(alive),"rules",len({find(t) for t in alive}),"already one old operation",len(alive&single),"new",len(alive-single),"| usable shared choices",len(keepF),"acts",len(keepB))
    # a small library: greedy, every half paid once
    lib=set(); done=[]; left=set(alive)
    while left:
        best=None
        for t in left:
            for f,b in W[t]:
                for x in f&keepF:
                    for y in b&keepB:
                        c=(("f",x) not in lib)+(("b",y) not in lib); g=(c,-len(TF[x])-len(TB[y]))
                        if best is None or g<best[0]: best=(g,t,x,y)
        _,t,x,y=best; lib|={("f",x),("b",y)}; now={u for u in left if any(any(("f",x_) in lib for x_ in f) and any(("b",y_) in lib for y_ in b) for f,b in W[u])}; left-=now; done.append((len([1 for s,_ in lib if s=="f"]),len([1 for s,_ in lib if s=="b"]),len(alive)-len(left),t))
    print("   greedy library (choices, acts, tasks written):",[d[:3] for d in done if d[2]%5<2 or not left][-14:]); print("  ",sorted(alive-single))
    c=collections.Counter(); [c.update([y[1].replace("\n"," ; ")[:90]]*len(TB[y])) for y in keepB]; print("   commonest acts",c.most_common(12))
    c=collections.Counter(); [c.update([y[1].replace("\n"," ; ")[:90]]*len(TF[y])) for y in keepF]; print("   commonest choices",c.most_common(8))
