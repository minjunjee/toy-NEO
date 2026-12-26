"""The unit of a list (one operation: colours and directions free), which lists count, and the most tasks whose operations are all used by two tasks or more -> chosen.pkl, settled.pkl"""
from places import *
import pickle, collections, json, random, statistics, numpy as np
import kinds
from best import *
import bank_practice as BP
C=pickle.load(open("classes.pkl","rb")); cls=C["cls"]; rows={r["s"]:r for r in pickle.load(open("rows.pkl","rb"))}
A=pickle.load(open("found_train.pkl","rb")); K0=pickle.load(open("found_core.pkl","rb")); K=pickle.load(open("g27.pkl","rb"))
twins=json.load(open(TWINS))["twins"]; tw={t:i for i,g in enumerate(twins) for t in g}
DR=set(BP.DRAWN); HO=set(BP.HELD_OUT)
def usable(s): r=rows[s]; return r["good"]>=40 and r["tasks"]>=25 and r["steady"]>=.5
def unit(g):
    if g[0]=="hand": return g if g[1] in DR|HO else None          # another hand-made operation is not allowed
    if g not in cls: return None
    return cls[g]
def lists(most=4,ok=lambda s:True,hand=True,cut=True,src=False):
    out=collections.defaultdict(list)
    for X in ((A,K0) if cut else ()):
        for t,(n,res,d,m,s) in X.items():
            for l,k in res:
                if len(l)<=most and m and k>=.9*m:
                    u=[unit(g) for g,_,_ in l]
                    if None in u or any(not (isinstance(v,tuple) or (usable(v) and ok(v))) for v in u): continue
                    out[t].append(set(u))
    if hand:
        for t,v in K.items():
            for l,n,m in v:
                if m and n>=.9*m: out[t].append({("hand",kinds.general(o)) for o in l})
    return out
def report(name,o):
    n,m,ch,ok=best(o,None,seconds=15); by=collections.defaultdict(set)
    for t,l in ch.items():
        for g in l: by[g].add(t)
    real={g for g,ts in by.items() if len({tw.get(t,t) for t in ts})>=2}
    print(f"{name}: {n} tasks with {m} operations ({sum(isinstance(g,tuple) for g in by)} of our kinds){'' if ok else ' +'} | 3+ tasks: {sum(len(v)>=3 for v in by.values())} ops, {sum(any(len(by[g])>=3 for g in l) for l in ch.values())} tasks | without twins {sum(all(g in real for g in l) for l in ch.values())} | lengths {dict(sorted(collections.Counter(len(l) for l in ch.values()).items()))}",flush=True); return ch,by
report("27 (+5) kinds",lists(cut=False))
ch,by=report("ours + cut classes, usable",lists())
c1,_=report("  cut alone (no hand search)",lists(hand=False))
report("  one step",lists(1)); report("  pieces of at most 10 lines",lists(ok=lambda s:rows[s]["lines"]<=10)); report("  at most 5 lines",lists(ok=lambda s:rows[s]["lines"]<=5))
report("  at most 20 lines",lists(ok=lambda s:rows[s]["lines"]<=20))
if __name__=="__main__": pickle.dump((ch,dict(by)),open("chosen.pkl","wb"))
# settle set
kp=settle(lists()); us=collections.defaultdict(set)
for t,ls in kp.items():
    for l in ls:
        for g in l: us[g].add(t)
new=[g for g in us if not isinstance(g,tuple)]
print("classes that can serve two tasks or more:",len(new),"new +",len(us)-len(new),"ours; tasks",len(kp))
print("lines of the chosen new classes:",sorted(rows[g]["lines"] for g in by if not isinstance(g,tuple)))
print("foreign grids of the chosen new:",sorted(rows[g]["good"] for g in by if not isinstance(g,tuple)))
# forecast half and half
o=lists(); T=sorted(A); rng=random.Random(0); a_=[];b_=[]
o27=lists(cut=False); a27=[];b27=[]
for _ in range(30):
    rng.shuffle(T); x,y=T[:200],T[200:]
    for oo,aa,bb in ((o,a_,b_),(o27,a27,b27)):
        k=settle({t:oo[t] for t in x if t in oo}); have={g for ls in k.values() for l in ls for g in l}; aa.append(len(k)/2); bb.append(sum(any(l<=have for l in oo.get(t,())) for t in y)/2)
if __name__=="__main__": print("half and half, % known half / other half: ours+cut",round(statistics.mean(a_),1),round(statistics.mean(b_),1),"| ours",round(statistics.mean(a27),1),round(statistics.mean(b27),1))
if __name__=="__main__": pickle.dump((new,{g:us[g] for g in us}),open("settled.pkl","wb"))
