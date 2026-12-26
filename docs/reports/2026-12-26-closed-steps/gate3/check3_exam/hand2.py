"""limits 3 and 3b: what can a perfect reader reach on the 600 hand-made tasks, whose marks are the rule's and not always the named choice's?"""
import sys, pickle, random, collections, numpy as np
sys.dont_write_bytecode=True; sys.path.insert(0,"/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src"); import bank, ops
Q=pickle.load(open("../../final/arc/squares.pkl","rb")); T=Q["tasks"]; keys=sorted(T,key=str); random.Random(1).shuffle(keys); keys=keys[:600]; P=pickle.load(open("practice.pkl","rb")); held=set(P["held"])
ALL=[o[1] for o in bank._OPS if o[0]=="erase"]; REAL=[s for s in ALL if s.split("|")[-1] not in ("any","figure","=0")]
wd=lambda s:"a colour" if "=" in s else (s.split("|",1)[1] if s[0] in "om" else s)
def cells(x,s):
    v=ops.View(x); t=v.which(s)
    if t is None: return None
    c=np.zeros(v.g.size,bool); [c.__setitem__(z.cells,True) for z in t]; return c
N=[Q["names"][k] for k in keys]; w=[wd(a) for a,_ in N]; fit=[]; own=[]
for k,(a,d) in zip(keys,N):
    f=set()
    for s in REAL:
        if all((v:=cells(x,s)) is not None and (v==m.ravel()).all() for x,_,m in T[k][:4]): f.add(wd(s))
    fit.append(f); own.append(all((v:=cells(x,a)) is not None and (v==m.ravel()).all() for x,_,m in T[k][:4]))
own=np.array(own); print("marks shown are those of the named choice:",own.sum(),"of 600; some other choice names them",sum(bool(f) and not o for f,o in zip(fit,own)),"; none names them",sum(not f for f in fit))
dk=lambda d:"erase" if d[0]=="erase" else "ray" if "ray" in str(d[1]) else str(d[1]).split(":")[0]
c=collections.Counter((dk(d),bool(o)) for (_,d),o in zip(N,own)); print("by deed (deed, marks are the choice's):",dict(c))
pr={k:[[],[]] for k in ("3","3b","practised","held")}; both=collections.Counter()
srt=lambda v:"a colour" if v=="a colour" else "held" if v in held else "practised"
code=[a if o else (sorted(f)[0] if f else i) for i,(a,o,f) in enumerate(zip(w,own,fit))]
for i in range(600):
    for j in range(i):
        if keys[i][0]==keys[j][0] or N[i][1]==N[j][1]: continue
        z=code[i]==code[j]; o=w[i]==w[j]; pr["3"][not o].append(z)
        if "a colour" not in (w[i],w[j]): pr["3b"][not o].append(z)
        if srt(w[i])==srt(w[j])!="a colour": pr[srt(w[i])][not o].append(z)
        if o: both["both marks the choice's" if own[i] and own[j] else "not both"]+=1
print("a perfect reader (one code a word, the word the marks show; its own code where no choice names them): same choice / other choice",{k:(len(a),round(100*np.mean(a),1),len(b),round(100*np.mean(b),1)) for k,(a,b) in pr.items()}); print(dict(both))
pickle.dump((own,fit),open("hand_own.pkl","wb"))
