"""Reads out/shared.json: how many tasks have a cut with both halves shared, in how many different RULES, with which choices."""
import json, collections, sys, random
sys.dont_write_bytecode=True
import mine as M
from recount1 import own
R=json.load(open("out/cuts.json")); D=json.load(open("out/shared.json")); S=D["sign"]; Q={q["task"]:q for q in D["tasks"]}; theirs=set("00d62c1b 0b148d64 0dfd9992 23b5c85d 29ec7d0e 484b58aa 6430c8c4 a5313dff c1d99e64 c3e719e8 cce03e0d f2829549".split())
single={t for t,v in json.load(open("../made/count.json"))["single"].items() if v[0]}
F,B=collections.defaultdict(set),collections.defaultdict(set)
for i,(f,b) in enumerate(S):
    if f: F[f].add(R[i]["task"])
    if b: B[b].add(R[i]["task"])
print("tasks",len(Q))
def both(pr):
    out=collections.defaultdict(list)
    for t,q in Q.items():
        for i,fs,bs in q["cuts"]:
            ft={R[k]["task"] for k in fs if not pr or S[k][0] and S[k][0]==S[i][0]}; bt={R[k]["task"] for k in bs if not pr or S[k][1] and S[k][1]==S[i][1]}
            if ft and bt: out[t].append((R[i]["fl"],R[i]["bl"],R[i]["var"],sorted(ft),sorted(bt)))
    return out
a,b=both(True),both(False)
print("same on common probes AND does the job here (their definition):",len(a),sorted(a)); print("  only theirs",sorted(theirs-set(a)),"only mine",sorted(set(a)-theirs))
print("another task's half does the job here, whatever it does elsewhere:",len(b),"more:",sorted(set(b)-set(a)))
ot={t:q["others"] for t,q in Q.items() if q["others"]}; print("written by a choice and an act taken from OTHER tasks' programs, any length:",len(ot),"already one old operation",len(set(ot)&single),"new",len(set(ot)-single)); print("  ",sorted(ot))
two={t for t,v in ot.items() if any(len({R[i]["task"] for i in fs}|{R[i]["task"] for i in bs})>1 and any(R[i]["task"]!=R[k]["task"] for i in fs for k in bs) for fs,bs in v)}; print("   ... choice and act from two different other tasks",len(two)); one={t for t,v in ot.items() if any({R[i]["task"] for i in fs}&{R[i]["task"] for i in bs} for fs,bs in v)}; print("   ... possible with ONE other task's program: it is the same rule",len(one),sorted(one))
print("   ... not the same rule as one other task",len(set(ot)-one),sorted(set(ot)-one))
print("   ... short: at most 8 lines each",len({t for t,v in ot.items() if any(min(R[i]["fl"] for i in fs)<=8 and min(R[i]["bl"] for i in bs)<=8 for fs,bs in v)}))
# the twelve: which are variants of one rule?  the partner's WHOLE program does this task
def solves(p,t): f=M.whole(p); ps=own(t); return sum(M.run(f,x,sec=1)==y for x,y in ps)/len(ps)
def alike(p,t):
    """p's whole program does task t, seen in some turn and with some exchange of two colours"""
    f=M.whole(p); ps=own(t)[:6]; best=0
    for w in range(8):
        for s in [None]+[(i,k) for i in range(10) for k in range(i+1,10)]:
            n=0
            for x,y in ps:
                z=M.run(f,M.turn(M.swap(x,s),w),sec=1)
                if not M.legal(z) or M.swap(M.unturn(z,w),s)!=y: break
                n+=1
            best=max(best,n/len(ps))
            if best==1: return 1
    return best
for t in sorted(theirs|set(a)):
    v=min(a.get(t,[(0,0,"-",[],[])]),key=lambda z:z[0]+z[1]); part=set(v[3])|set(v[4]); same=[p for p in sorted(part)[:40] if alike(p,t)==1]; print("  ",t,"old op" if t in single else "      ","lines",v[0],v[1],"choice also in",len(v[3]),"act also in",len(v[4]),"| a partner's whole program does this task up to a turn or an exchange of colours:",same)
