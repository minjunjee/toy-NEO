"""exam_cut.pkl.xz: seven exams of the same form. In each, for every operation (practised, kept back, ours but not practised) six pairs to read its program from and 16 questions, on RE-ARC grids no run was trained on, of tasks that never
meet it in practice; and the tasks of the final list, step by step, 16 pairs a task with the six pairs of foreign tasks from which the program of a step is read. Exam 0 has the pairs of trained.py ("unseen"), 1 to 6 those of new_pairs.py.
Changed on 26 December, before the start: no pair and no question whose answer the text of the piece leaves open (ties.py); seven exams in place of one; a list with a piece that is off the practice is left out; the lists of the tasks are the
judge's (lists.pkl), so that a tie of the integer program cannot change them; and "covered": how much of an operation that is NOT practised a practised one answers, seen from any side and in other colours."""
from places import *
import lzma
import steps, ties; from steps import *
from bank import _OPS
import importlib.util
sp=importlib.util.spec_from_file_location("bp_cut",MADE/"bank_practice.py"); B=importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
KEPT=pickle.load(open(MAKING/"lists.pkl","rb"))
if os.environ.get("OWN_LISTS"): F=pickle.load(open("final_list.pkl","rb")); steps.ch=F["ch"]; KEPT={"ch":F["ch"],"T":[x for x in steps.tasks() if x[1]],"new":{t:any(not isinstance(g,tuple) for g in l) for t,l in F["ch"].items()}}          # make_list.sh all: another list, so its own tasks
src=[str(s) for s in B._cut["source"]]; OFF={src[n] for n in B._list["off"]}; T_=[x for x in KEPT["T"] if not OFF&set(KEPT["ch"][x[0]])]; CH={t:KEPT["ch"][t] for t,_,_ in T_}
LIMIT,TAKES=.35,.2          # the judge's bounds for a kept-back operation (final_list.py): on no more of its grids may a practised one do the same, and on no more of a practised one's grids may it do the same. Here with all sides and colours
with open(UNSEEN) as f: un={t:[(tup(p["input"]),tup(p["output"])) for p in v] for t,v in json.load(f)["unseen"].items()}
SETS=[un]; POOL={tup(g.tolist()) for _,g in G}          # a grid that stands in the practice, of whatever task, is no question
def clear(step,g,y):
    """nothing in the answer hangs on the order of a set or the name of a colour (our own operations have no such choice)"""
    if step[0]=="hand": return True
    s,w=step; cs=lib["colours"][s]
    if cs and w!=cs and len(cs)<=3: to={v:k for k,v in swap(list(zip(cs,w))).items()}; g,y=ties.recolour(g,to),ties.recolour(y,to)
    return ties.told(s,g,y)
def read(step,avoid,many,side,seed):
    r=random.Random(seed); out=[]; seen=set(avoid); idx=P["pick"][:]; r.shuffle(idx)
    for i in idx:
        t,g=G[i]
        if t in seen or half(t)!=side: continue
        g=tup(g.tolist()); y=do(step,g)
        if y is None or y==g or len(y)*len(y[0])>250 or not clear(step,g,y): continue
        out.append((t,g,y)); seen.add(t)
        if len(out)==many: break
    return out
def fresh(step,kind,avoid,many,seed,pool):
    r=random.Random(seed); z=[(t,g) for t in sorted(pool) for q in pool[t] for g in q if 9<=len(g)*len(g[0])<=200]; r.shuffle(z); out=[]; seen=collections.Counter()
    for t,g in z:
        if t in avoid or half(t)!=1 or seen[t]>=2 or g in POOL or not B.never(kind,t): continue
        n=np.bincount(np.ravel(g),minlength=10)
        if (n==n.max()).sum()!=1: continue
        y=do(step,g)
        if y is None or y==g or len(y)*len(y[0])>300 or not clear(step,g,y): continue
        out.append((t,g,y)); seen[t]+=1
        if len(out)==many: break
    return out
def ask(a):
    e,name,part,step,kind,avoid=a; mark_=f"{name}" if e==0 else f"{name} exam {e} "; return e,(part,name,step,read(step,avoid,6,0,mark_+"r"),fresh(step,kind,avoid,16,mark_+"x",SETS[e]) if part!="task" else [])
def chains(e):
    out={}
    for t,f,_ in T_:
        rows_=[]
        for g,y in SETS[e].get(t,()):
            at=[g]
            for s in f: g=do(s,g) if g is not None else None; at.append(g)
            rows_.append((at,y))
        out[t]=rows_
    return e,out
HAND=[("hand",o) for o in _OPS if kinds.general(o) in B.FOUND]
def views(s):
    out=[]
    for c in ties.named(s):
        for z in range(10):
            to=list(range(10)); to[c],to[z]=z,c
            if to not in out: out.append(to)
    return [(k,to) for k in range(8) for to in (out or [list(range(10))])]
def side(g,k): a=np.rot90(np.array(g),k%4); return tup((a[:,::-1] if k>=4 else a).tolist())
def back(g,k): a=np.array(g); a=a[:,::-1] if k>=4 else a; return tup(np.rot90(a,-(k%4)).tolist())
def cover(a):
    """the most questions of an operation that ONE practised operation answers"""
    key,E,n=a; best=(0,"")
    if n is None:
        for h in HAND: k=sum(do(h,g)==y for g,y in E); best=max(best,(k,str(h[1])))
        return key,best,len(E)
    for k,to in views(src[n]):
        away={v:c for c,v in enumerate(to)}; hit=0
        for x,(g,y) in enumerate(E):
            z=run(src[n],ties.recolour(back(g,k),away),.3); hit+=z is not None and ties.recolour(side(z,k),dict(enumerate(to)))==y
            if x==15 and not hit: break
        best=max(best,(hit,f"piece {n} from side {k}, colours {''.join(map(str,to))}"))
    return key,best,len(E)
def takes(a):
    """(kept-back piece, practised piece): the share of the practised one's grids where the kept-back one, from some side and in some colours, does the same"""
    k_,n,E=a; V=views(src[k_]); hit=0
    for g,y in E:
        for k,to in V:
            z=run(src[k_],ties.recolour(back(g,k),{v:c for c,v in enumerate(to)}),.3)
            if z is not None and ties.recolour(side(z,k),dict(enumerate(to)))==y: hit+=1; break
    return k_,n,hit,len(E)
def grids(n,many=200):
    """grids of a practised piece and what it makes of them, from pieces.npz"""
    w=np.flatnonzero(AT[:,1]==n); w=random.Random(n).sample(w.tolist(),min(many,len(w))); return [(tup(G[AT[i,0]][1].tolist()),tup(CELLS[ENDS[i]-SHAPE[i].prod():ENDS[i]].reshape(SHAPE[i]).tolist())) for i in w]
AT,SHAPE,CELLS=B._cut["at"],B._cut["shape"].astype(int),B._cut["cells"]; ENDS=np.cumsum(SHAPE.prod(1))
if __name__=="__main__":
    new=pickle.load(open("new_pairs.pkl","rb")); SETS+=[{t:new[t,e] for t in un} for e in range(1,1+max(e for _,e in new))]; Jobs=[]
    for n,s in enumerate(src):
        part="practised piece" if ("piece",n) in B.WIDE else "kept-back piece" if ("piece",n) in B.WIDE_HELD else None
        if part: Jobs.append((n,part,(s,lib["colours"][s]),("piece",n),B.HOME[n]))
    for k in B.KINDS+B.SIMPLE:
        o=[o for o in _OPS if kinds.general(o)==k and o[-1] not in B.HELD_COLOURS.get(k,())]; r=random.Random(str(k))
        for x in r.sample(o,min(3,len(o))): Jobs.append((str(x),"our kind, practised" if k in B.FOUND else "our kind, never practised",("hand",x),k,set()))
    for t,f,_ in T_:
        for i,s in enumerate(f): Jobs.append(((t,i),"task",s,None,set(us.get(cls.get(s[0],"?"),()))|{t}))
    with multiprocessing.Pool(90) as p:
        R=p.map(ask,[(e,*j) for e in range(len(SETS)) for j in Jobs],chunksize=1); C=dict(p.map(chains,range(len(SETS)),chunksize=1))
        exams=[{"Q":[q for x,q in R if x==e],"chain":C[e]} for e in range(len(SETS))]
        E=collections.defaultdict(list); [E[q[0],str(q[1])].extend((g,y) for _,g,y in q[4]) for x in exams for q in x["Q"] if q[0] in ("kept-back piece","our kind, never practised")]
        few={n:grids(n) for n in B._list["pieces"]}; taken=collections.defaultdict(lambda:(0,-1)); parts=collections.defaultdict(lambda:[0,0])
        for k_,n,h,m in p.imap_unordered(takes,[(k_,n,few[n][a:a+20]) for k_ in B._list["held"] for n in few for a in range(0,200,20)]): parts[k_,n][0]+=h; parts[k_,n][1]+=m
        for (k_,n),(h,m) in parts.items(): taken[k_]=max(taken[k_],(round(h/m,3),n))
        covered={}
        for key,b,many in p.imap_unordered(cover,[(k,v,n) for k,v in E.items() for n in [None]+B._list["pieces"]]): covered[key]=max(covered.get(key,(0,"",many)),(*b,many))
    for e,x in enumerate(exams):
        few={(q[0],q[1]):(len(q[3]),len(q[4])) for q in x["Q"] if len(q[3])<6 or q[0]!="task" and len(q[4])<16}; print("exam",e,dict(collections.Counter(q[0] for q in x["Q"])),"| fewer than 6 pairs to read or 16 questions:",few,"| pairs a task, least",min(map(len,x["chain"].values())),"| steps right on them",round(np.mean([r[0][-1]==r[1] for v in x["chain"].values() for r in v]),4))
    by=collections.defaultdict(list)
    for (part,name),(k,how,many) in covered.items(): by[part,name if part=="kept-back piece" else str(kinds.general(eval(name)))].append((k/many,how))
    print("not practised, but answered by one practised operation:"); out_=[]
    for (part,k),v in sorted(by.items(),key=lambda x:(x[0][0],-np.mean([a for a,_ in x[1]]))):
        m=float(np.mean([a for a,_ in v])); s,n=taken[int(k)] if part=="kept-back piece" else (0,None); bad=m>LIMIT or s>TAKES; out_+=[(part,k)] if bad else []; print("  ",part,k,f"{100*m:.1f}%",v[0][1],f"| does the same on at most {100*s:.1f}% of a practised piece's grids, of piece {n}" if n is not None else "","-> not asked in mark 4" if bad else "")
    pickle.dump({"exams":exams,"T":T_,"ch":CH,"new":{t:KEPT["new"][t] for t in CH},"covered":covered,"not in mark 4":out_},lzma.open(MADE/"exam_cut.pkl.xz","wb")); print(len(T_),"tasks,",len({g for l in CH.values() for g in l}),"operations |",os.path.getsize(MADE/"exam_cut.pkl.xz")>>10,"KB")
