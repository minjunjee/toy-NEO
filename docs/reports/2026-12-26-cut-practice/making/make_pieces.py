"""pieces.npz for the training: every piece of the wide bank on all 14,044 grids of bank_pool.npz. Rows as in bank_pool, so the first 1,738 are the bank's own.
table (grids, pieces): mark of what the piece makes, 0 where it fails, takes over 0.2 s or gives more than 400 cells.  steady: it changes the grid, and two renamings of the colours it does not name go through it.
outputs are kept, at most MOST grids a piece, one task after the other: nothing of the verifiers runs in the training."""
from places import *
import pickle, collections, random, time, re, json, multiprocessing, numpy as np
from cut import run, tup, recolour, NUM
from bank import mark
MOST=2000
lib=pickle.load(open("library.pkl","rb")); C=pickle.load(open("classes.pkl","rb")); new,us=pickle.load(open("settled.pkl","rb")); ch,by=pickle.load(open("chosen.pkl","rb")); users=pickle.load(open("wide.pkl","rb"))["users"]
old=[k for k in (("join","flip along"),("join four","mirrors"))]                       # two kinds that were held out so far and that the cut finds by itself
lead=[]
for k in old: s=max((s for s,h in C["hk"].items() if h==k),key=lambda s:len(users.get(s,()))); lead.append((s,set().union(*(users.get(z,set()) for z,h in C["hk"].items() if h==k))))
P=lead+[(g,set(us[g])) for g in sorted(new,key=lambda g:(-len(us[g]),g))]
home=[sorted(t|lib["tasks"][s]) for s,t in P]
free=[i for i,(s,_) in enumerate(P) if i>1 and s not in by]; HELD=sorted(random.Random("held pieces v1").sample(free,8))
d=np.load(SRC/"bank_pool.npz"); ends=np.cumsum(d["shape"].prod(1)); cells=np.split(d["cells"],ends[:-1]); G=[c.reshape(s) for s,c in zip(d["shape"],cells)]; TK=[str(t) for t in d["task"]]
def job(a):
    n,part=a; s=P[n][0]; named={NUM[x] for x in re.findall(r"\b[A-Z_]+\b",s) if x in NUM and 0<=NUM[x]<=9}; fr=[c for c in range(1,10) if c not in named]; rng=random.Random(f"{n} {part[0]}"); out=[]; slow=0
    for i in part:
        if slow>25: out.append((i,0,0,None)); continue
        g=tup(G[i].tolist()); t1=time.time(); y=run(s,g,.2); slow+=time.time()-t1>.15
        if y is None or len(y)*len(y[0])>400: out.append((i,0,0,None)); continue
        m=mark(np.array(y,np.int8)); st=y!=g
        for _ in range(2):
            if not st: break
            p=fr[:]; rng.shuffle(p); to={c:c for c in range(10)}|dict(zip(fr,p)); st=run(s,recolour(g,to),.2)==recolour(y,to)
        out.append((i,m,int(st),np.array(y,np.int8) if st else None))
    return n,out
if __name__=="__main__":
    t0=time.time(); N,M=len(G),len(P); table,steady=np.zeros((N,M),np.uint32),np.zeros((N,M),bool); keep=collections.defaultdict(dict)
    with multiprocessing.Pool(72) as p:
        for n,out in p.imap_unordered(job,[(n,list(range(a,min(N,a+400)))) for n in range(M) for a in range(0,N,400)]):
            for i,m,st,y in out:
                table[i,n]=m; steady[i,n]=st
                if st: keep[n][i]=y
    shape,cell,at=[],[],[]
    for n in range(M):
        by_t=collections.defaultdict(list)
        for i in sorted(keep[n]): by_t[TK[i]].append(i)
        for v in by_t.values(): random.Random(n).shuffle(v)
        got=[]
        while len(got)<MOST and any(by_t.values()):
            for v in by_t.values():
                if v and len(got)<MOST: got.append(v.pop())
        s=np.zeros(N,bool); s[got]=True; steady[:,n]&=s
        for i in sorted(got): at.append((i,n)); shape.append(keep[n][i].shape); cell.append(keep[n][i].ravel())
    np.savez_compressed(MADE/"pieces.npz",table=table,steady=steady,at=np.array(at,np.int32),shape=np.array(shape,np.int16),cells=np.concatenate(cell),source=np.array([s for s,_ in P]),home=np.array([" ".join(h) for h in home]),held=np.array(HELD),chosen=np.array([i<2 or P[i][0] in by for i in range(M)]))
    print(M,"pieces; held",HELD,"; grids a piece: least",sorted(steady.sum(0).tolist())[:12],"median",int(np.median(steady.sum(0))),"|",round(time.time()-t0),"s |",os.path.getsize(MADE/"pieces.npz")>>20,"MB")
