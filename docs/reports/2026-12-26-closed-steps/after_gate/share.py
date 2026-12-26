import pickle, numpy as np, collections, sys
W=sys.argv[1]; R=pickle.load(open(f"meaning_{W}.pkl","rb"))["nameable"]; G=pickle.load(open("../final/arc/gate_held.pkl","rb")); x=R["right"]; o=R["own"][:,0]; n=len(o)
word=lambda s: s.split("|",1)[1] if s[0] in "om" else s
fit=[{word(s) for s in f} for f in G["fit"]]; col=[{w for w in f if "=" in w} for f in fit]; plain=[{w for w in f if "=" not in w} for f in fit]
asked=x[:,3]; shown=x[:,:3].all(1); all4=x.all(1); k=np.arange(n)
kind=np.array(["colour only" if c and not p else "colour and other" if c else "other only" for c,p in zip(col,plain)])
print("own code, asked right, by what can name the choice:"); 
for q in sorted(set(kind)): m=kind==q; print(f"  {q:18s} {m.sum():3d} tasks  own {100*asked[k,o][m].mean():5.1f}  best of all codes on shown {100*shown.any(1)[m].mean():5.1f}")
res=collections.defaultdict(list)
for i in range(n):
    for j in range(n):
        if i==j or o[i]==o[j]: continue
        a="share a word that is no colour" if plain[i]&plain[j] else "share only a colour" if col[i]&col[j] else "nothing in common"
        res[a].append(asked[i,o[j]])
for a,v in res.items(): print(f"another task's OTHER code, {a}: right {100*np.mean(v):.1f}% of {len(v)}")
print("same code at all:", {a: None for a in ()})
s=collections.defaultdict(list)
for i in range(n):
    for j in range(i):
        a="share a word that is no colour" if plain[i]&plain[j] else "share only a colour" if col[i]&col[j] else "nothing in common"; s[a].append(o[i]==o[j])
for a,v in s.items(): print(f"the same code, {a}: {100*np.mean(v):.1f}% of {len(v)}")
left=np.ones(n,bool); got=[]
for _ in range(20):
    c=(all4&left[:,None]).sum(0); b=c.argmax(); got.append((int(b),int(c[b]))); left&=~all4[:,b]
print("greedy cover, tasks right on all four pictures:",got,"covered",n-left.sum(),"of",n,"| any code",all4.any(1).sum(),"| own code",all4[k,o].sum())
u=np.unique(o); B=all4[:,u].astype(float); d=(B[:,:,None]==B[:,None,:]).mean(0); q=[]; 
for i in range(len(u)):
    if all(d[i,j]<.95 for j in q): q.append(i)
print(len(u),"codes read; behaviours that differ on 5% of the tasks or more:",len(q))
