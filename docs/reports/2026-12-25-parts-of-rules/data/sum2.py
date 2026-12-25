import json, collections, statistics as st, re, random
import joined_tasks as j
C=json.load(open("chains.json")); n=len(C); pc=lambda a: f"{100*a/n:4.1f}% ({a})"
print("programs",n,"with a written value that is not the input:",sum(c["written"]>0 for c in C))
for name,g in (("one piece",lambda c:c["whole"]),("alone",lambda c:c["alone"]["largest"]),("input+last grid",lambda c:c["input"]["largest"]),("input+all grids",lambda c:c["all"]["largest"]),("numbers and colours too",lambda c:c["any"]["largest"])):
    v=[g(c) for c in C]; print(f"{name:26} median largest step {st.median(v):5} "," ".join(f"<={k}: {pc(sum(x<=k for x in v))}" for k in (3,5,8,12)))
print("steps: alone >=2:",sum(len(c["alone"]["way"])-1>=2 for c in C),">=3:",sum(len(c["alone"]["way"])-1>=3 for c in C),"| input+last >=2:",sum(len(c["input"]["way"])-1>=2 for c in C),"| all: median",st.median(c["all"]["steps"] for c in C),collections.Counter(min(c["all"]["steps"],10) for c in C))
hard=[c for c in C if c["whole"]>8]; print("programs longer than 8 lines",len(hard),"brought to <=8: alone",sum(c["alone"]["largest"]<=8 for c in hard),"last",sum(c["input"]["largest"]<=8 for c in hard),"all",sum(c["all"]["largest"]<=8 for c in hard),"any",sum(c["any"]["largest"]<=8 for c in hard))
# sharing: a task is written of known steps
def plain(t): return re.sub(r"\w+", lambda m: "N" if m[0].isupper() and len(m[0])>1 else m[0], t)
pieces={"steps of input+all, values fixed":{c["task"]:set(c["texts"]) for c in C},"steps of input+all, constants out":{c["task"]:{plain(t) for t in c["texts"]} for c in C},"... and directions out":{c["task"]:{j.but_for_view(t) for t in c["texts"]} for c in C}}
for name,p in pieces.items():
    print(name,end=": ")
    for known in (100,200,350,399):
        r=[]
        for o in range(100):
            t=random.Random(o).sample(sorted(p),n); have=set().union(*(p[x] for x in t[:known])); r+=[p[x]<=have for x in t[known:known+50]]
        print(known,f"{100*sum(r)/len(r):.1f}%",end="  ")
    # share of STEPS known, not of tasks
    r=[]
    for o in range(100):
        t=random.Random(o).sample(sorted(p),n); have=set().union(*(p[x] for x in t[:350])); r+=[s in have for x in t[350:] for s in p[x]]
    print("| steps known at 350:",f"{100*sum(r)/len(r):.1f}%", "| different steps", len(set().union(*p.values())))
# exactly one unknown
p=pieces["... and directions out"]; r=collections.Counter()
for o in range(100):
    t=random.Random(o).sample(sorted(p),n); have=set().union(*(p[x] for x in t[:350]))
    for x in t[350:]: r[min(3,len(p[x]-have))]+=1
print("new steps needed at 350 known (0,1,2,3+):",{k:f"{100*v/sum(r.values()):.1f}%" for k,v in sorted(r.items())})
