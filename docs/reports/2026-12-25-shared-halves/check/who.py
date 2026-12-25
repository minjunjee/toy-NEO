"""Arm A: is a half shared by different rules, or by variants of one? is it trivial? And the colleague's written tasks: are the marks the changed cells or everything not ground (the plan does not count such lists)?"""
import json, collections, sys, ast, random
from multiprocessing import Pool
sys.dont_write_bytecode=True
import mine as M
from fresh import FN, J, P, choose
from recount1 import own
SW=[None]+[(i,k) for i in range(10) for k in range(i+1,10)]
def same_rule(q):
    """p's whole program does t (or the other way) in some turn and with some exchange of two colours, on 6 pairs"""
    a,b=q
    for p,t in ((a,b),(b,a)):
        f=M.whole(p); ps=own(t)[:6]
        for w in range(8):
            for s in SW:
                for x,y in ps:
                    z=M.run(f,M.turn(M.swap(x,s),w),sec=0.5)
                    if not M.legal(z) or M.swap(M.unturn(z,w),s)!=y: break
                else: return a,b,True
    return a,b,False
if __name__=="__main__":
    use={s:collections.defaultdict(set) for s in P}
    for s in P:
        for i in J["A"][s]: use[s][P[s][i]["class"]].update(P[s][i]["tasks"])
    Q=sorted({tuple(sorted((a,b))) for s in use for v in use[s].values() if len(v)<=12 for a in v for b in v if a<b}); print("pairs of tasks that share a half of arm A (halves of up to 12 tasks)",len(Q))
    with Pool(int(sys.argv[1])) as p: R=p.map(same_rule,Q,chunksize=1)
    root={t:t for t in M.PROG}
    def find(t):
        while root[t]!=t: t=root[t]
        return t
    print("pairs that are one rule up to a turn and an exchange of two colours:",[(a,b) for a,b,o in R if o])
    for a,b,o in R:
        if o: root[find(a)]=find(b)
    for s in use:
        n={k:len({find(t) for t in v}) for k,v in use[s].items()}; print(s,"classes",len(n),"shared by one rule only:",[(k,sorted(use[s][k])) for k,v in n.items() if v==1],"| by two rules",sum(v==2 for v in n.values()),"three or more",sum(v>2 for v in n.values()))
        t=collections.Counter(); [t.update([len(v)]) for v in use[s].values()]; print("   tasks a class",sorted(t.items()))
    # tasks behind A when the trivial choice and the two bank paints are set aside
    triv=[k for k in use["choice"] if any(P["choice"][i].get("ground") for i in J["A"]["choice"] if P["choice"][i]["class"]==k)]; print("class of 'everything not ground':",triv,[len(use["choice"][k]) for k in triv])
    allc=set().union(*[v for k,v in use["choice"].items()]); nt=set().union(*[v for k,v in use["choice"].items() if k not in triv]); acts=set().union(*use["act"].values()); print("tasks with a choice of A",len(allc),"without the trivial one",len(nt),"with an act of A",len(acts),"both (not necessarily one cut)",len(nt&acts),"either",len(nt|acts))
    X={t:v for t,w,v in json.load(open("../made/reach.json"))["reach"] if w=="A" and v}; g=lambda x:collections.Counter(v for r in x for v in r).most_common(1)[0][0]
    for t,v in sorted(X.items()):
        ps=own(t); kinds=set()
        for q in v:
            q=ast.literal_eval(q); c=ast.literal_eval(q[0]) if isinstance(q[0],str) else q[0]
            if c[0]=="part" and c[1] not in J["A"]["choice"]: kinds.add("choice not in arm A"); continue
            ws=[choose(c[1],x) if c[0]=="part" else tuple(tuple(a if a==c[1] else -1 for a in r) for r in x) for x,_ in ps]
            ch=all(w and len(x)==len(y) and len(x[0])==len(y[0]) and all((a!=b)==(m!=-1) for r,s_,u in zip(x,y,w) for a,b,m in zip(r,s_,u)) for (x,y),w in zip(ps,ws)); fig=sum(w is not None and all((m!=-1)==(a!=g(x)) for r,u in zip(x,w) for a,m in zip(r,u)) for (x,_),w in zip(ps,ws))>=.9*len(ps)
            kinds.add("changed cells" if ch else "everything not ground" if fig else "a real choice")
        print("  ",t,len(v),"ways",sorted(kinds))
