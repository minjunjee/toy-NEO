"""found afterwards: choices that must COMPARE several objects or name a colour, against the rest; and in arm C and the long run, shared against private at equal lines"""
import json,re,sys,collections,numpy as np
rng=np.random.default_rng(2); I=json.load(open("made/arms.json"))["parts"]["choice"]
def kind(q):
    t=q["text"]
    if re.search(r"= ofcolor\(I, [A-Z]",t) or re.search(r"colorfilter\(v0, [A-Z]",t): return "names a colour"
    if re.search(r"(argmax|argmin|valmax|valmin)\(v\d+, (size|numcolors|v\d+|width|height)|first\(v0\)|last\(v\d\)|other\(v",t) : return "compares objects or colours and takes one"
    return "the rest"
ci=lambda x:[round(100*float(np.quantile([rng.choice(x,len(x)).mean() for _ in range(4000)],q))) for q in (.025,.975)]
for n,p in (("A","A"),("A2","A"),("B","B"),("C","A"),("C","B"),("C","R"),("long100","A"),("long100","B")):
    try: M=json.load(open(f"out/{n}.measure.json"))["rows"]
    except FileNotFoundError: continue
    if f"{p} choice alone" not in M: continue
    e=M[f"{p} choice alone"]["each half"]; g=collections.defaultdict(list)
    for h,(r,t) in e.items(): g[kind(I[int(h)])].append(r/t)
    print(n,"on halves",p,{k:(round(100*np.mean(v)),ci(np.array(v)),len(v)) for k,v in sorted(g.items())})
