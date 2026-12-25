import pickle, collections, numpy as np
raw=pickle.load(open("out/remeasure_raw.pkl","rb")); rng=np.random.default_rng(5); print(sorted(raw))
def g(k):
    d=collections.defaultdict(list); [d[str(c)].append(float(o)) for c,o in raw[k]]; return [np.array(v) for v in d.values()]
def boot(v,n=10000):
    i=rng.integers(len(v),size=(n,len(v))); s=np.array([q.sum() for q in v]); m=np.array([len(q) for q in v]); return s[i].sum(1)/m[i].sum(1), s.sum()/m.sum()
for kind in ("choice","act"):
    for a,b in (("A","B"),("A2","B2")):
        (x,mx),(y,my)=boot(g((a,"A",kind))),boot(g((b,"B",kind))); d=x-y; print(kind,a,"on A halves -",b,"on B halves",f"{100*(mx-my):.1f} [{100*np.quantile(d,.025):.1f}, {100*np.quantile(d,.975):.1f}]")
