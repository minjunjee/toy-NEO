import pickle,collections,numpy as np,random,json
E3=pickle.load(open("exam3.pkl","rb")); P=pickle.load(open("practice.pkl","rb")); D=pickle.load(open("../../final/arc/data.pkl","rb")); G=pickle.load(open("../../final/arc/gate_held.pkl","rb")); Q=pickle.load(open("../../final/arc/squares.pkl","rb"))
def key(a):
    out=[]
    for f in (a,a.T):
        for k in range(4):
            b=np.rot90(f,k); seen={}; out.append((b.shape,bytes(seen.setdefault(int(v),len(seen)) for v in b.ravel())))
    return min(out)
prac={p[0] for s in P["book"] for p in P["book"][s]}; K=collections.defaultdict(set)
for i,(_,g) in enumerate(D["train"]):
    for x,y,_ in g: K[key(x)].add(i); (i in prac) and K[key(y)].add(i)
bad=0; badp=0; n=0; per={}
for w,T in E3["tasks"].items():
    per[w]=(len(T[:40]),len({p[0] for _,p,o,d in T[:40]}),len({(p[0],p[1][o[-1]]) for _,p,o,d in T[:40]}))
    for s,p,o,d in T:
        n+=1; h=set().union(*(K.get(key(E3["pictures"][p[0]][p[1][q]]),set()) for q in o)); bad+=bool(h); badp+=bool(h&prac)
print("new exam tasks",n,"with a picture of any training task",bad,"of a practised one",badp); print("word: tasks, different held tasks, different asked pictures",per)
print("the 402: tasks with a grid of a practised training task",sum(any(K.get(key(a),set())&prac for x,y,_ in g for a in (x,y)) for _,g in G["tasks"]))
ks=sorted(Q["tasks"],key=str); random.Random(1).shuffle(ks); print("the 600 hand-made: with a grid of a practised training task",sum(any(K.get(key(a),set())&prac for x,y,_ in Q["tasks"][k] for a in (x,y)) for k in ks[:600]))
# do two hand-made tasks of different first number share pictures?
F=collections.defaultdict(set)
for k in ks[:600]:
    for x,_,_ in Q["tasks"][k]: F[key(x)].add(k[0])
print("hand-made pictures under more than one number",sum(len(v)>1 for v in F.values()),"of",len(F))
# rim counted as practised
O=pickle.load(open("codes_few3000.pkl","rb")); wd=lambda s:"a colour" if "=" in s else (s.split("|",1)[1] if s[0] in "om" else s); N=[Q["names"][k] for k in O["keys"]]; w=[wd(a) for a,_ in N]; h=O["hand"][0][:,0]%256; r=collections.defaultdict(list)
for i in range(600):
    for j in range(i):
        if O["keys"][i][0]==O["keys"][j][0] or N[i][1]==N[j][1] or w[i] in P["held"] or w[j] in P["held"] or "a colour" in (w[i],w[j]): continue
        r["same" if w[i]==w[j] else "other","with rim" if "cells|*|rim" in (w[i],w[j]) else "without"].append(h[i]==h[j])
print({k:(len(v),round(100*np.mean(v),1)) for k,v in r.items()})
