import json,gzip,numpy as np,collections
P=json.load(open('programs.json')); L=None
import sys
A={}
for r in ('neo_on_arc_rearc_s42','neo_on_arc_rearc_all6_s42','neo_once_rearc'):
    rows=json.load(gzip.open(f'answers-{r}.json.gz')); d=collections.defaultdict(list)
    from groups import LISTS
    if L is None: L=json.loads(LISTS.read_text())
    for t,n,a,_ in rows: d[t].append(a==L["unseen"][t][n]["output"])
    A[r]={t:np.mean(v) for t,v in d.items()}
P=P.get("tasks",P) if isinstance(P,dict) else P
T=sorted(A['neo_on_arc_rearc_s42']); g=np.random.default_rng(0)
for name,f in (("all",lambda t:True),("0",lambda t:len(P[t]["named"])==0),("1",lambda t:len(P[t]["named"])==1),(">=2",lambda t:len(P[t]["named"])>=2),(">=2 no bg",lambda t:len([c for c in P[t]["named"] if c!=P[t]["background"]])>=2)):
    ts=[t for t in T if f(t)]; X={r:np.array([A[r][t] for t in ts]) for r in A}; i=g.integers(0,len(ts),(4000,len(ts)))
    b=X['neo_on_arc_rearc_s42']; s=[]
    for r in A: d=X[r]-b; lo,hi=np.percentile(100*d[i].mean(1),(2.5,97.5)); s.append(f"{r} {100*X[r].mean():.1f} ({100*d.mean():+.1f} [{lo:.1f}, {hi:.1f}])")
    print(name,len(ts),' | '.join(s))
N={t:len(v["colours the rule names"]) for t,v in json.load(open("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes/rows.json")).items()}
ts=[t for t in T if N[t]>=2]; i=g.integers(0,len(ts),(4000,len(ts))); print(len(ts),{r:round(100*np.mean([A[r][t] for t in ts]),1) for r in A})
for a,b in (('neo_on_arc_rearc_all6_s42','neo_on_arc_rearc_s42'),('neo_once_rearc','neo_on_arc_rearc_all6_s42')):
    d=np.array([A[a][t]-A[b][t] for t in ts]); print(a,'-',b,round(100*d.mean(),1),np.percentile(100*d[i].mean(1),(2.5,97.5)).round(1), 'share of the whole gap', round(d.sum()/sum(A[a][t]-A[b][t] for t in T),2))
