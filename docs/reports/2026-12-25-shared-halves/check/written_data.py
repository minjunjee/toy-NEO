"""CPU. The 16 tasks that shared halves add in one or two steps: up to 4 lists each that hold on 90% (d9fac9be: 80%) of 40 other pairs, the right grids between the steps on 18 own pairs, and for every step 16 examples on pictures of OTHER tasks. -> out/written.pkl"""
import sys, json, random, pickle; N=int(sys.argv[1]); sys.argv=["x","1","training"]
from multiprocessing import Pool
import lists2 as L, mine as M
from fresh import J, P
T={t["name"]:t for t in json.load(open("out/lists2_training.json"))["tasks"]}
NEW="0b148d64 1f85a75f 23b5c85d 39a8645d 44d8ac46 5582e5ca be94b721 c1d99e64 1c786137 25d8a9c8 7b6016b9 7f4411dc 91714a58 928ad970 b9b7f026 d9fac9be".split(); g=lambda w:[[14 if v==-1 else v for v in r] for r in w]
def steps(l):
    """a list of steps as single questions: old operation, or choice then act"""
    out=[]
    for h in l: out+= [h] if h[0]=="old" else [("mark",h[1]),("do",h[2],h[3])]
    return out
def lists(t):
    """validated lists of a task, those with the fewest questions first"""
    r=T[t]; cand=[[tuple(h)] for h in r["one"]]+[[tuple(a),tuple(b)] for a,b in r["two"]]
    if t=="d9fac9be": c=next(i for i,v in enumerate(L.CS) if v[0]==142 and v[1]==0); cand=[[("half",c,"act",b)] for b in range(len(L.BS)) if L.BS[b][0]==12]+cand
    v=[p for p in M.pictures(t) if len(p[0])*len(p[0][0])<=250 and len(p[1])*len(p[1][0])<=250]; random.Random("written "+t).shuffle(v); test,own=v[18:58],v[:18]; keep=[]
    def go(l,x):
        for h in l:
            x=L.does(h,x)
            if x is None: return None
        return x
    for l in sorted(cand,key=lambda l:(len(steps(l)),str(l))):
        if test and sum(go(l,x)==y for x,y in test)>=(.8 if t=="d9fac9be" else .9)*len(test): keep.append(l)
        if len(keep)==4: break
    rows=[]
    for l in keep:
        one=[]
        for x,y in own:
            z,row=x,[]
            for h in l:
                if h[0]=="old": q=L.does(h,z); row.append((g(z),g(q)) if q else None)
                else:
                    m=L.ch(L.CS[h[1]],z); q=m and (L.ac(L.BS[h[3]],z,m) if h[2]=="act" else L.paint(z,m,h[3],h[2]=="under")); row+=[(g(z),g(m)),(g(z),g(m),g(q))] if q else [None]
                if not q: break
                z=q
            one.append(row if z==y and None not in row else None)
        rows.append(one)
    return t,[steps(l) for l in keep],rows,[(g(x),g(y)) for x,y in own]
def example(s):
    r=random.Random(f"example {s}"); ts=[t for t in J["tasks"] if t not in NEW]; r.shuffle(ts); got=[]
    for t in ts:
        v=[x for x,_ in M.pictures(t)[:60] if 9<=len(x)*len(x[0])<=150]
        if not v: continue
        x=r.choice(v)
        if s[0]=="old": y=L.does(s,x); row=(g(x),g(y)) if y and y!=x and len(y)*len(y[0])<=225 else None
        elif s[0]=="mark":
            c=L.CS[s[1]]
            if c[0]!="cells of" and t in P["choice"][c[0]]["tasks"]: continue
            m=L.ch(c,x); row=(g(x),g(m)) if m else None
        else:
            row=None
            for _ in range(6):
                m=L.ch(r.choice(L.CS),x)
                if not m: continue
                if s[1]=="act" and t in P["act"][L.BS[s[2]][0]]["tasks"]: break
                y=L.ac(L.BS[s[2]],x,m) if s[1]=="act" else L.paint(x,m,s[2],s[1]=="under")
                if y and y!=x and y!=m: row=(g(x),g(m),g(y)); break
        if row: got.append(row)
        if len(got)==16: break
    return s,got
if __name__=="__main__":
    with Pool(N) as p: R=p.map(lists,NEW,chunksize=1); S=sorted({s for _,ls,_,_ in R for l in ls for s in l},key=str); E=dict(p.map(example,S,chunksize=1))
    pickle.dump(dict(tasks=R,examples=E),open("out/written.pkl","wb"))
    for t,ls,rows,own in R: print(t,len(ls),"lists",[len(l) for l in ls],"own pairs",len(own),[sum(q is not None for q in w) for w in rows])
    print("steps",len(E),"with fewer than 16 examples",{str(s):len(v) for s,v in E.items() if len(v)<16})
