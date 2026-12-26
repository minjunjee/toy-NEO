"""own count of (a) to (d) from codes_<name>.pkl, nothing of gate3.py used; words worked out by the library itself"""
import sys, os, pickle, json, collections, numpy as np
sys.dont_write_bytecode=True; sys.path.insert(0,"/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src"); import bank, ops
O=pickle.load(open(f"codes_{sys.argv[1]}.pkl","rb")); them=json.load(open(sys.argv[2]))["third"]; F="../../final/arc/"; G=pickle.load(open(F+"gate_held.pkl","rb")); Q=pickle.load(open(F+"squares.pkl","rb")); P=pickle.load(open("practice.pkl","rb")); held=set(P["held"])
wd=lambda s:"a colour" if "=" in s else (s.split("|",1)[1] if s[0] in "om" else s)
def pct(v): return round(100*float(np.mean(v)),1) if len(v) else None
def cells(x,s):
    v=ops.View(x); t=v.which(s)
    if t is None: return None
    c=np.zeros(v.g.size,bool); [c.__setitem__(z.cells,True) for z in t]; return c
ALL=[o[1] for o in bank._OPS if o[0]=="erase"]; REAL=[s for s in ALL if s.split("|")[-1] not in ("any","figure","=0")]; forms=collections.defaultdict(list); [forms[wd(s)].append(s) for s in REAL]
# are the exam's own marks and answers right?
bad=collections.Counter()
for w,z,d,g in O["new"]:
    for x,y,mk in g:
        c=cells(x,z); bad["marks"]+= not (c is not None and (c.reshape(x.shape)==mk).all()); bg=np.bincount(x.ravel(),minlength=10).argmax(); ch=x!=y
        bad["changed cells"]+= not ((ch==mk).all() if d in("erase","paint") else (ch.any() and not (ch&mk).any() and (x[ch]==bg).all())); bad["answer"]+= d=="erase" and not (y[mk]==bg).all()
print("new exam tasks",len(O["new"]),"faults",dict(bad))
# (b), (d)
fit=[{wd(z) for z in f} for f in G["fit"]]; h,ok,_,_=O["held"]; c=h[:,0]%256; col=h[:,0]//256; R=collections.defaultdict(list); R4=collections.defaultdict(list); R2=collections.defaultdict(list)
for i in range(402):
    for j in range(i):
        q=fit[i]&fit[j]; z=c[i]==c[j]; p=q-{"a colour"}; k="a common practised word" if p-held else "only a common held word" if p else "only a colour in common" if q else "nothing in common"
        R4[k].append(z)
        if "a colour" not in fit[i] and "a colour" not in fit[j]:
            R[k].append(z)
            if ok[i] and ok[j]: R2[k].append(z)
t=them["(b) held real tasks"]
for name,r in (("tasks that no colour names",R),("all 402",R4),("of these with right marks in both",R2)): print("(b)",name,{k:(len(v),pct(v),t[name].get(k)) for k,v in r.items()})
f2=[f-{"a colour"} for f in fit]; free=np.array(["a colour" not in f for f in fit]); D={"with a practised word":[bool(f-held) for f in f2],"only held words":[bool(f) and f<=held for f in f2],"only a colour":[not f for f in f2]}
for k,v in D.items(): v=np.array(v); print("(d)",k,int(v.sum()),pct(ok[v]),"no colour",int((v&free).sum()),pct(ok[v&free]),"| theirs",them["(d) marks right on the held real tasks"][k])
cc=[{int(s.split("=")[1]) for s in f if "=" in s} for f in G["fit"]]; only=[i for i in range(402) if not f2[i]]; print("    only a colour: right name",pct([col[i] in cc[i] for i in only]),"more than one colour possible",sum(len(cc[i])>1 for i in only))
# (c)
com=O["com"]; _,okf,_,mk=O["fixed"]; S=collections.defaultdict(list); Lo=collections.defaultdict(list)
for (w,z,d,g),o,a in zip(O["mine"],okf,mk):
    x,_,m_=g[-1]; S[w].append((a==m_.ravel()).all()); Lo[w].append(any((v:=cells(x,s)) is not None and v.any() and (v==a).all() for s in (forms[w] if w!="a colour" else [z])))
t=them["(c) one fixed first code a practised word, new pictures"]; print("(c) strict",round(np.mean([100*np.mean(v) for v in S.values()]),1),"any form",round(np.mean([100*np.mean(v) for v in Lo.values()]),1),"words",len(S),"| theirs",t["marks right, mean over the words"],t["right in one of the word's forms, mean"], "| codes the same as theirs",sum(com[w]==t["every word"][w]["code"] for w in S))
# (a)
N=[Q["names"][k] for k in O["keys"]]; hh=O["hand"][0]; w=[wd(a) for a,_ in N]; same=collections.defaultdict(list); srt=lambda v:"a colour" if v=="a colour" else "held word" if v in held else "practised word"
T=Q["tasks"]; hf=[]
for k in O["keys"]: hf.append({wd(s) for s in REAL if all((v:=cells(x,s)) is not None and (v==mm.ravel()).all() for x,_,mm in T[k][:4])})
print("hand-made: the task's own word among its names",sum(a in f for a,f in zip(w,hf)),"of 600; other words fit too in",sum(len(f)>1 for f in hf))
lone=collections.Counter()
for i in range(600):
    for j in range(i):
        if O["keys"][i][0]==O["keys"][j][0] or N[i][1]==N[j][1]: continue
        z=hh[i,0]%256==hh[j,0]%256; a,b=srt(w[i]),srt(w[j])
        if w[i]==w[j]: same[a,"same"].append(z)
        else:
            if a==b!="a colour": same[a,"another"].append(z); (hf[i]&hf[j]) and same[a,"another, but a name in common"].append(z)
            if (a=="a colour")!=(b=="a colour"): same["a colour","another"].append(z)
for q in ("practised word","held word","a colour"): t=them["(a) hand-made tasks"][q]; print("(a)",q,{k:(len(same[q,k]),pct(same[q,k])) for k in ("same","another","another, but a name in common")},"| theirs",t["pairs, same choice and other deed"],t["same first code"],t["pairs, other choice of the same sort and other deed"],t["nothing in common"])
