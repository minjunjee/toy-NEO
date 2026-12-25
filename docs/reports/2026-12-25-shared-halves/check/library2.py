"""library.py, stricter: only constants that stand where a colour stands are blanked; an act counts only if it needs its choice (with the marks of every cell that is not ground, or of the ground, instead, it is wrong on the task's own pictures);
the choice must not already mark exactly the cells that change AND the act only paint one colour (the plan does not count such lists), counted with and without. Halves of at most 8 lines."""
import json, re, sys, collections
from multiprocessing import Pool
sys.dont_write_bytecode=True
import mine as M
from recount1 import own
from recount2 import plain, R, front, act
D=json.load(open("out/shared.json")); single={t for t,v in json.load(open("../made/count.json"))["single"].items() if v[0]}
NUM="ZERO|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE"
def blank(t):
    for f,p in (("fill",r"(\bfill\(\w+, )(%s)\b"),("under",r"(\bunderfill\(\w+, )(%s)\b"),("rec",r"(\brecolor\()(%s)\b"),("canvas",r"(\bcanvas\()(%s)\b"),("of",r"(\bofcolor\(\w+, )(%s)\b"),("cf",r"(\bcolorfilter\(\w+, )(%s)\b"),("lr",r"(\blbind\(recolor, )(%s)\b")): t=re.sub(p%NUM,r"\1COLOUR",t)
    return t
name=lambda i,back:(R[i]["kind"],blank(plain(R[i]["task"],R[i]["var"],back)))
FN=[name(i,False) for i in range(len(R))]; BN=[name(i,True) for i in range(len(R))]; root={t:t for t in M.PROG}
def find(t):
    while root[t]!=t: t=root[t]
    return t
ways=collections.defaultdict(list)
for q in D["tasks"]:
    t=q["task"]
    for i,fs,bs in q["cuts"]: ways[t].append(([i]+fs,[i]+bs))
    for fs,bs in q["others"]: ways[t].append((fs,bs))
    for fs,bs in ways[t]:
        for p in ({R[i]["task"] for i in fs}&{R[i]["task"] for i in bs})-{t}: root[find(p)]=find(t)
def needs(q):
    """for every way: the acts that need their choice; is the choice the cells that change / everything that is not ground"""
    import collections as c
    t,v=q; ps=own(t)[:6]; out=[]
    for fs,bs in v:
        fs=[i for i in fs if R[i]["fl"]<=8]; bs=[i for i in bs if R[i]["bl"]<=8]
        if not fs or not bs: continue
        ws=[front(fs[0],x,1) for x,_ in ps]; g=[c.Counter(a for r in x for a in r).most_common(1)[0][0] for x,_ in ps]; fig=[tuple(tuple(a if a!=k else -1 for a in r) for r in x) for (x,_),k in zip(ps,g)]; gr=[tuple(tuple(a if a==k else -1 for a in r) for r in x) for (x,_),k in zip(ps,g)]
        good=[]
        for b in bs:
            bad=[any(act(b,x,w2)!=y for (x,y),w2,w in zip(ps,alt,ws) if w2!=w) or all(w2==w for w2,w in zip(alt,ws)) for alt in (fig,gr)]
            if all(bad): good.append(b)
        changed=all(len(x)==len(y) and len(x[0])==len(y[0]) and all((a!=b)==(m!=-1) for r,s,u in zip(x,y,w) for a,b,m in zip(r,s,u)) for (x,y),w in zip(ps,ws)); ground=ws==fig
        if good: out.append((fs,good,changed,ground))
    return t,out
if __name__=="__main__":
    with Pool(int(sys.argv[1])) as p: N=dict(p.map(needs,list(ways.items()),chunksize=2))
    old2=set(json.load(open("out/base_tasks.json"))) if False else set()
    for label,ok in (("all",lambda c,g:True),("without choices that are the changed cells or everything not ground",lambda c,g:not c and not g)):
        W={t:[({FN[i] for i in f},{BN[i] for i in b}) for f,b,c,g in v if ok(c,g)] for t,v in N.items()}; keepF=keepB=None
        while True:
            TF,TB=collections.defaultdict(set),collections.defaultdict(set); alive=set()
            for t,v in W.items():
                for f,b in v:
                    f=f if keepF is None else f&keepF; b=b if keepB is None else b&keepB
                    if f and b: alive.add(t); [TF[x].add(find(t)) for x in f]; [TB[x].add(find(t)) for x in b]
            nF,nB={x for x,v in TF.items() if len(v)>1},{x for x,v in TB.items() if len(v)>1}
            if nF==keepF and nB==keepB: break
            keepF,keepB=nF,nB
        print("==",label,": written by halves of at most 8 lines that each serve two rules or more:",len(alive),"tasks",len({find(t) for t in alive}),"rules; already one old operation",len(alive&single),"new",len(alive-single)); print("  ",sorted(alive-single))
        print("   acts:",[(y[1].replace("\n"," ; ")[:120],len(TB[y])) for y in sorted(keepB,key=lambda y:-len(TB[y]))][:20])
        lib=set(); left=set(alive); seq=[]
        while left:
            best=min((((("f",x) not in lib)+(("b",y) not in lib),-len(TF[x])-len(TB[y]),t,x,y) for t in left for f,b in W[t] for x in f&keepF for y in b&keepB)); _,_,t,x,y=best; lib|={("f",x),("b",y)}; left-={u for u in left if any(any(("f",z) in lib for z in f) and any(("b",z) in lib for z in b) for f,b in W[u])}; seq.append((sum(s=="f" for s,_ in lib),sum(s=="b" for s,_ in lib),len(alive)-len(left)))
        print("   greedy (choices, acts, tasks)",seq)
        json.dump(sorted(alive),open(f"out/library_{'all' if label=='all' else 'strict'}.json","w"))
