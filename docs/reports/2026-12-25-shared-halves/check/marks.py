"""The marks again from the raw per-half numbers in out/*.measure.json: long run only on halves it practised; A minus B paired by the matching; leaving out groups."""
import json, numpy as np, collections
S=".."; I=json.load(open(S+"/made/arms.json")); T=I["parts"]; rng=np.random.default_rng(5)
old=np.load("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_parts/src/parts_table.npz"); done={"choice":old["choice_asked"],"act":old["joined"].any(0)}
M={n:json.load(open(f"{S}/out/{n}.measure.json"))["rows"] for n in ("A","A2","B","C","long100")}
def by(n,p,f,keep=lambda h:True):
    g=collections.defaultdict(lambda:[0,0])
    for h,(r,t) in M[n][f"{p} {f} alone"]["each half"].items():
        if keep(int(h)): c=T[f][int(h)]["class"]; g[c][0]+=r; g[c][1]+=t
    return {c:a/b for c,(a,b) in g.items()}
def ci(v): v=np.array(list(v)); return f"{100*v.mean():.1f} [{100*np.quantile(d:=rng.choice(v,(5000,len(v))).mean(1),.025):.1f}, {100*np.quantile(d,.975):.1f}] n={len(v)}"
for f in ("choice","act"):
    un=[h for h in I["A"][f] if not done[f][h]]
    print(f,"A halves never practised by the long run:",un,"classes",sorted({T[f][h]['class'] for h in un}))
    print("  long run on A's halves, all:",ci(by("long100","A",f).values()),"| practised ones only:",ci(by("long100","A",f,lambda h:done[f][h]).values()),"| not practised:",ci(by("long100","A",f,lambda h:not done[f][h]).values()))
    print("  arm A on the same practised ones:",ci(by("A","A",f,lambda h:done[f][h]).values()), "arm C", ci(by("C","A",f,lambda h:done[f][h]).values()))
    a,b=by("A","A",f),by("B","B",f); a2=by("A2","A",f); m=I["match"][f]; d=np.array([a[x["cls"]]-b[y["cls"]] for x,y in m]); print("  A minus B, matched pairs:",ci(d)); 
    w=[(x,y) for x,y in m if not x["bank"] and not y["bank"]]; print("  ... pairs where neither is known to the bank:",ci([a[x["cls"]]-b[y["cls"]] for x,y in w]))
    w=[(x,y) for x,y in m if not x["ground"]]; print("  ... without 'everything not ground':",ci([a[x["cls"]]-b[y["cls"]] for x,y in w]))
    if f=="act": w=[(x,y) for x,y in m if not x["paints"] and not y["paints"]]; print("  ... that do more than paint:",ci([a[x["cls"]]-b[y["cls"]] for x,y in w]), [ (x['cls'],round(a[x['cls']],2),y['cls'],round(b[y['cls']],2)) for x,y in m])
    print("  arm A",ci(a.values()),"A2",ci(a2.values()),"B",ci(b.values()))
    # matched pairs already apart before practice: arm C not practised? long run
    c1,c2=by("C","A",f),by("C","B",f); print("  arm C, A's minus B's halves, matched pairs",ci([c1[x["cls"]]-c2[y["cls"]] for x,y in m]))
    b_on_a,a_on_b=None,None
for n in ("A","B"):
    print(n,[k for k in M[n]])
