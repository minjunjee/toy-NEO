import pickle, sys, collections, numpy as np, hashlib
F="/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/closed_steps/final/arc/"
sys.path.insert(0,F)
D=pickle.load(open(F+"data.pkl","rb")); G=pickle.load(open(F+"gate_held.pkl","rb")); Q=pickle.load(open(F+"squares.pkl","rb"))
print({k:len(v) for k,v in D.items()}, len(G["tasks"]), len(G["fit"]), Q.keys(), len(Q["tasks"]), len(Q["squares"]))
print("ids", D["train"][0][0], D["train"][1][0], G["tasks"][0][0], G["tasks"][-1][0])
c=collections.Counter(w for f in G["fit"] for w in f); print("fit words", c.most_common(60))
nm=collections.Counter(n[0] for n in Q["names"].values()); print("choices", nm.most_common(80)); print("deeds", collections.Counter(n[1] for n in Q["names"].values()).most_common(50))
print("key", list(Q["tasks"])[:3], "square", Q["squares"][0])
ti={i for i,_ in D["train"]}; hi=[i for i,_ in G["tasks"]]; print("same id", len(ti&set(hi)), "distinct held ids", len(set(hi)))
D4=[lambda a:a,np.rot90,lambda a:np.rot90(a,2),lambda a:np.rot90(a,3),np.fliplr,np.flipud,lambda a:a.T,lambda a:np.rot90(a,2).T]
def canon(a):   # first-seen colours
    _,f,inv=np.unique(a.ravel(),return_index=True,return_inverse=True); o=np.argsort(np.argsort(f)); return bytes(o[inv].astype(np.uint8))+bytes(a.shape)
def canpair(x,y): return min(canon(np.concatenate((f(x),f(y)),0)) for f in D4)
def raw(x,y): return x.tobytes()+y.tobytes()+bytes(x.shape)
def canx(x): return min(canon(f(x)) for f in D4)
def cany(x,y,w): return None
tr=collections.defaultdict(set); trx=collections.defaultdict(set); trr=collections.defaultdict(set)
for i,g in D["train"]:
    for x,y,_ in g: tr[canpair(x,y)].add(i); trr[raw(x,y)].add(i); trx[canx(x)].add(i)
kind=lambda f:"colour only" if all("=" in w for w in f) else "x"
for name,T,K in (("402",G["tasks"],[kind(f) for f in G["fit"]]),("400",D["held"],["x"]*len(D["held"]))):
    h=[(i,k,sum(raw(x,y) in trr for x,y,_ in g),sum(canpair(x,y) in tr for x,y,_ in g),sum(canx(x) in trx for x,y,_ in g),len(g)) for (i,g),k in zip(T,K)]
    print(name,"tasks",len(h),"with a pair seen raw",sum(a[2]>0 for a in h),"up to turn and colours",sum(a[3]>0 for a in h),"input alone",sum(a[4]>0 for a in h),"| colour only",sum(a[1]=="colour only" for a in h),"of these up to turn and colours",sum(a[1]=="colour only" and a[3]>0 for a in h),"input alone",sum(a[1]=="colour only" and a[4]>0 for a in h))
    print([(a, ) for a in h if a[3]>0][:12])
# hand-made tasks
hm=[sum(canx(x) in trx for x,*_ in g) for g in Q["tasks"].values()]; print("hand-made tasks with an input of the training pool", sum(v>0 for v in hm), "of", len(hm))
def one_colour(g):
    yes, no = set(), set()
    for x, _, w in g: b = np.bincount(x.ravel(), minlength=10).argmax(); yes |= set(x[w].tolist()); no |= set(x[(x != b) & ~w].tolist())
    return len(yes) == 1 and not yes & no
E=[i for i,g in D["train"] if one_colour(g)]; print("EASY",len(E),"in held",len(set(E)&set(hi)), "colour ground marked", 0)
print("prefixes", collections.Counter(str(i).split("-")[0].split("_")[0][:6] for i in ti).most_common(8), collections.Counter(str(i).split("-")[0].split("_")[0][:6] for i in hi).most_common(8))
