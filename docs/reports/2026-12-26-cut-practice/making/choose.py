"""The choice. The lists of all searches, but only with operations that the cut finds by itself, each of use to two training tasks or more; then integer programming for the most tasks. Two operations that one pair cannot tell from a colour
exchange or a flip (pieces 4 and 21) are out. And how near the left-over pieces are to the chosen ones. -> final_list.pkl"""
from places import *
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): from ceiling import *
d=np.load(MADE/"pieces.npz"); src=d["source"].tolist(); held=set(d["held"].tolist())|{4,21}
found={v for v in cls.values() if isinstance(v,tuple)}
allk=lists(); pure={t:[l for l in ls if all(not isinstance(g,tuple) or g in found for g in l)] for t,ls in allk.items()}; pure={t:l for t,l in pure.items() if l}
kp=settle(pure); us=collections.defaultdict(set)
for t,ls in kp.items():
    for l in ls:
        for g in l: us[g].add(t)
kin=[g for g in us if isinstance(g,tuple)]; new=[g for g in us if not isinstance(g,tuple)]
def go(name,o,k=None):
    n,m,ch,ok=best(o,k,seconds=20); by=collections.defaultdict(set)
    for t,l in ch.items():
        for g in l: by[g].add(t)
    real={g for g,ts in by.items() if len({tw.get(t,t) for t in ts})>=2}
    print(f"{name}: {n} tasks {m} operations, {sum(isinstance(g,tuple) for g in by)} kinds {'' if ok else '+'} | without twins {sum(all(g in real for g in l) for l in ch.values())} | 3+ {sum(any(len(by[g])>=3 for g in l) for l in ch.values())} | lengths {dict(collections.Counter(len(l) for l in ch.values()))}",flush=True); return ch,by
pid={s:n for n,s in enumerate(src)}; J2=[("join","flip along"),("join four","mirrors")]
ok=lambda g: isinstance(g,tuple) or pid[g] not in (4,21)
P2={t:[l for l in ls if all(ok(g) for g in l)] for t,ls in settle(pure).items()}; P2={t:l for t,l in P2.items() if l}; P2=settle(P2)
ch,by=go("pure without the two untellable",P2)
for k in (25,30,35,40): go(f"at most {k}",P2,k)
sm={t:[l for l in ls if all(isinstance(g,tuple) or rows[g]["lines"]<=10 for g in l)] for t,ls in P2.items()}; go("pieces of at most 10 lines",{t:l for t,l in sm.items() if l})
kin=sorted((g[1] for g in by if isinstance(g,tuple)),key=str); print("kinds of ours that are needed:",kin)
allk2=set(g for ls in P2.values() for l in ls for g in l); print("found kinds not needed:",sorted((g[1] for g in allk2 if isinstance(g,tuple) and g not in by),key=str))
need=sorted(pid[g] for g in by if not isinstance(g,tuple)); rest=[n for n in range(len(src)) if n>1 and n not in need and n not in (4,21)]
T,Y=d["table"],d["steady"]; print("needed",need,"rest",rest)
from bank import mark
b=np.load(SRC/"bank_pool.npz"); ends=np.cumsum(b["shape"].prod(1)); cells=np.split(b["cells"],ends[:-1]); G=[c.reshape(s) for s,c in zip(b["shape"],cells)]; same=np.array([mark(g) for g in G],np.uint32)
import bank_practice as BP0
p=BP0.Practice(True); kindops={k:p.every[k] for k in BP0.DRAWN}; tab=p.bank.table; assert len(tab)==len(T)
A=[T[:,n] for n in need]+[tab[:,o] for k in kin if k in kindops for o in kindops[k]]+[T[:,J2.index(k)] for k in kin if k in J2]; lab=[("piece",n) for n in need]+[k for k in kin if k in kindops for o in kindops[k]]+[k for k in kin if k in J2]
A=np.stack(A,1); near={}
for n in rest+[0,1]:
    y=T[:,n]; w=Y[:,n]; hit=(A[w]==y[w][:,None]); j=int(hit.mean(0).argmax()); near[n]=(round(float(hit.mean(0).max()),2),round(float(hit.any(1).mean()),2),str(lab[j])[:40],rows[src[n]]["lines"] if src[n] in rows else None)
for n,v in near.items(): print(n,v)
pickle.dump(dict(need=need,kin=kin,rest=rest,near=near,ch=ch,by=dict(by),lists=P2),open("final_list.pkl","wb"))
