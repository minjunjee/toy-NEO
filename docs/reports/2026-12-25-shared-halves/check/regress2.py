"""The colleague's regression again, the long run only on halves it practised; and the long run's other rows on practised halves."""
import json,sys,collections,numpy as np; sys.path.insert(0,"..")
S=".."; I=json.load(open(S+"/made/arms.json"))["parts"]; rng=np.random.default_rng(3)
src=open(S+"/posthoc.py").read(); ns={}; exec("import re\n"+src[src.index("def kind(q):"):src.index("ci=lambda")],ns); kind=ns["kind"]
old=np.load("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_parts/src/parts_table.npz"); done={"choice":old["choice_asked"],"act":old["joined"].any(0)}
M=json.load(open(S+"/out/long100.measure.json"))["rows"]
for only in (False,True):
    for f in ("choice","act"):
        g=collections.defaultdict(list)
        for p in "ABR":
            for h,(r,t) in M[f"{p} {f} alone"]["each half"].items():
                if not only or done[f][int(h)]: q=I[f][int(h)]; g[q["class"]].append((r,t,q,p))
        X,y=[],[]
        for v in g.values(): q=v[0][2]; X.append([1,float(v[0][3]=="A"),q["lines"],float("in the bank as" in q),float(q["kind"]=="object"),float(q["kind"]=="objects"),float(bool(q.get("paints"))) if f=="act" else float(kind(q).startswith("compares"))]); y.append(sum(a for a,*_ in v)/sum(b for _,b,*_ in v))
        X,y=np.array(X),np.array(y); fit=lambda i:np.linalg.lstsq(X[i],y[i],rcond=None)[0]; b=fit(np.arange(len(y))); B=np.array([fit(rng.integers(len(y),size=len(y))) for _ in range(2000)])
        print("long run, practised halves only" if only else "long run, all halves",f,"classes",len(y),"shared, held equal",round(100*b[1]),[round(100*float(np.quantile(B[:,1],q))) for q in (.025,.975)])
for form in ("choice","act"):
    e=M[f"A one fixed program, {form}"]["each half"]; v=[(s>=.8) for h,(s,_) in e.items() if done[form][int(h)]]; print("long run, one fixed program,",form,"practised halves of A",sum(v),"of",len(v))
