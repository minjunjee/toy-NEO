import random, sys, json
import joined_tasks as j
from cuts_read import D
j.start(D/"given", j.RE_ARC, None); L=j.MAKER.language
fam=j.families_of(sorted((D/"given/stream").glob("*[0-9].npz"))); rng=random.Random(2412); pick=rng.sample(range(len(fam)),40)
a,b=int(sys.argv[1]),int(sys.argv[2]); by={(c["task"],c["value"]):c for c in j.MAKER.cuts}
S=lambda g:["".join(".123456789"[v] for v in r) for r in g]
for no,f in list(enumerate(pick,1))[a:b]:
    note,pairs=fam[f][0][0],fam[f][1][0]; fr,ba=note["front"],note["back"]
    print(f"##### {no} [{note['kind']}] inputs of {note['inputs of']}  front {fr} back {ba}")
    print("  FRONT", " ; ".join(L.text(*fr).split("\n")), "\n  BACK ", " ; ".join(L.text(ba[0],"RETURN",(ba[1],)).split("\n")))
    for x,y in sorted(pairs,key=lambda p:len(p[0])*len(p[0][0])+len(p[1])*len(p[1][0]))[1:3]:
        X,Y=S(x),S(y); X=X[:18]; Y=Y[:18]
        for i in range(max(len(X),len(Y))): print("   ",(X[i] if i<len(X) else "").ljust(len(x[0])),"  ",Y[i] if i<len(Y) else "")
        print()
