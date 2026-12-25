"""Judge's own reading of the pieces part's raw answers and reach files."""
import json, glob, pickle, collections
S="/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/new_tasks/pieces/"
m=json.load(open(S+"out/match.json"))
arms={k:{p:"".join(sorted({a for s,_,arm,*_ in v for a in arm if s==1.0})) for p,v in d.items()} for k,d in m.items() if isinstance(d,dict)}
for k,d in arms.items(): print(k,d)
A2,B2,start=(json.load(open(S+f"out/{n}.ask.json"))["rows"] for n in ("A2","B2","start"))
ck=next(k for k in A2 if k.startswith("choice alone")); ak=next(k for k in A2 if k.startswith("act alone")); fk=next(k for k in A2 if k.startswith("one fixed"))
mean=lambda v:sum(sum(x.values())/len(x) for x in v)/len(v)
def per(rows,p):
    q=rows[ck].get(p) or rows[ak].get(p); f=rows[fk][p]; return round(100*q[0]/q[2]),round(100*sum(f.values())/len(f))
tot=collections.Counter(); best={}
for kind,d in arms.items():
    for p,a in d.items():
        r={n:per(v,p) for n,v in (("A2",A2),("B2",B2)) if n[0] in a}; print(kind,p,a or "nobody",r, "start",per(start,p))
        if r: best[p]=max(v[1] for v in r.values()); first=r.get("A2") or r.get("B2"); tot["with fixed >=80, A2 first"]+=first[1]>=80
print("practised in A or B:",len(best),"| one fixed program right on 80%:",sum(v>=80 for v in best.values()),tot)
for n,rows in (("A2",A2),("B2",B2)):
    for kind,k in (("choice",ck),("act",ak)):
        ps=[p for p,a in arms[kind].items() if n[0] in a]; print(n,kind,len(ps),round(100*sum(rows[k][p][0] for p in ps)/sum(rows[k][p][2] for p in ps),1))
    print(n,"all 13 choices", round(100*sum(v[0] for v in rows[ck].values())/sum(v[2] for v in rows[ck].values()),1),"all acts",round(100*sum(v[0] for v in rows[ak].values())/sum(v[2] for v in rows[ak].values()),1))
t=json.load(open(S+"reach/out/training_sets.json")); print({k:(len(v) if hasattr(v,'__len__') else v) for k,v in t.items()})
e=json.load(open(S+"reach/out/evaluation_read.json")); new=e["e_one"]+e["e_two"]; print("evaluation: old",len(e["e_old"]),"new",len(new),new)
W="/data/minjun_dev/toy-NEO/arc/external/mdl_work"; sol=json.load(open(W+"/twostage_base/assets/solutions.json"))
for r in ("neo_on_arc_rearc_s42","neo_on_arc_rearc_all6_s42","neo_on_arc_base_spliced_off_bank_all6_s42"):
    s=json.load(open(glob.glob(f"{W}/{r}/runs/*/evals/final/submission.json")[0])); right={n:sum(y in (g["attempt_1"],g["attempt_2"]) for g,y in zip(s[n],sol[n]))/len(sol[n]) for n in sol}
    print(r,"score",round(100*sum(right.values())/400,2),"of the new",sum(right[n]==1 for n in new),"of the old",sum(right[n]==1 for n in e["e_old"]),len(e["e_old"]))
