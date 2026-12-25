import pickle,sys,collections
K=pickle.load(open(sys.argv[1],"rb")); print(K.keys())
by=collections.Counter((r[0],r[1]) for r in K["rows"])
for s,k in (("fronts","front"),("backs","back")):
    print("==",s)
    for f in K[s]: print(f[k],f["kind"],f["task"],"|"," ; ".join(l.strip() for l in K["text"][f[k]].split("\n") if l.strip())[:330])
