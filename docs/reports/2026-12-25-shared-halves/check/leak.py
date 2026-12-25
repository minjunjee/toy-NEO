"""Do exam pictures, halves of the exam or their joinings occur in training? My own reading of made/train.npz, made/exam.npz, made/exam.pkl. CPU."""
import numpy as np, pickle, json, collections, sys
sys.dont_write_bytecode=True
S=".."; tr=np.load(S+"/made/train.npz"); ex=np.load(S+"/made/exam.npz"); X=pickle.load(open(S+"/made/exam.pkl","rb"))
def pics(t):
    s=t["picture_size"].astype(int); a=np.concatenate(([0],np.cumsum(s.prod(1)))); return [t["pictures"][a[i]:a[i+1]].reshape(s[i]) for i in range(len(s))]
P,Q=pics(tr),pics(ex)
def canon(g):
    """smallest form over 8 views, colours renamed in the order of appearance"""
    best=None
    for k in range(4):
        r=np.rot90(g,k)
        for h in (r,r.T):
            seen={}; f=tuple(seen.setdefault(int(v),len(seen)) for v in h.ravel()); key=(h.shape,f)
            if best is None or key<best: best=key
    return best
raw={(g.shape,g.tobytes()) for g in P}; can=collections.defaultdict(list)
for i,g in enumerate(P): can[canon(g)].append(i)
same=[(g.shape,g.tobytes()) in raw for g in Q]; ca=[canon(g) for g in Q]; like=[c in can for c in ca]
print("training pictures",len(P),"exam pictures",len(Q),"identical",sum(same),"same up to a turn and any renaming of colours",sum(like))
bad={(Q[i].shape,Q[i].tobytes()) for i in range(len(Q)) if like[i]}
key=lambda g:(np.array(g,np.uint8).shape,np.array(g,np.uint8).tobytes())
allex={(g.shape,g.tobytes()) for g in Q}
A=X["alone"]
for k,v in A.items():
    if k[1] in ("choice","act"):
        asked=[q["asked"]["input"] if k[1]=="choice" else q["asked"]["beside"] for q in v]
        print(k,"questions",len(v),"asked picture among exam pictures",sum(key(a) in allex for a in asked),"asked picture = training picture",sum(key(a) in raw for a in asked),"... up to view",sum(key(a) in bad for a in asked),"different asked pictures",len({key(a) for a in asked}), "different questions", len({json.dumps([q['asked'],q['shown']]) for q in v}))
    else:
        print(k,"rows",len(v),"asked in training",sum(key(q["asked"][0]) in raw for q in v),"joinings",len({tuple(q["half"]) for q in v}))
J=tr["joined"]; held=tr["held"]; cc,cb=tr["choice_class"],tr["act_class"]
print("train joined & held overlap",(J&held).sum()); 
for a in "AB":
    pr={(int(cc[c]),int(cb[b])) for c,b in np.argwhere(J)}
    v=A[a,"row"]; print(a,"never-met rows whose class pair is practised in any arm",sum(tuple(q["cls"]) in pr for q in v))
    # does another practised joining of the SAME ARM give the same on the asked picture alone
print("joined same in train and exam file",(J==ex["joined"]).all(),"held same",(held==ex["held"]).all())
# 'home' and 'fixed' pictures
F=X["fixed"]
for a,v in F.items():
    for form in ("choice","act"):
        t=[g[0] for q in v if q["form"]==form for g in q["test"]]; h=[g[0] for q in v if q["form"]==form for u in q["home"].values() for g in u]; c=[g[0] for q in v if q["form"]==form for g in q["cand"]+q["sel"]]
        print("fixed",a,form,"test pictures",len(t),"in training",sum(key(g) in raw for g in t),"| candidate pictures in training",sum(key(g) in raw for g in c),"of",len(c),"| pictures of the tasks that use it",len(h),"in training",sum(key(g) in raw for g in h))
D=pickle.load(open(S+"/made/arc.pkl","rb")); n=[g[0] for w in D["tasks"].values() for g in w[0][2]]; print("arc pictures",len(n),"in training",sum(key(g) in raw for g in n))
