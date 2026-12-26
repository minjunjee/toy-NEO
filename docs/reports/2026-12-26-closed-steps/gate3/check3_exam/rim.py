import pickle,random,collections
Q=pickle.load(open("../../final/arc/squares.pkl","rb")); P=pickle.load(open("practice.pkl","rb")); wd=lambda s:"a colour" if "=" in s else (s.split("|",1)[1] if s[0] in "om" else s)
T=Q["tasks"]; keys=sorted(T,key=str); random.Random(1).shuffle(keys); keys=keys[:600]; w=[wd(Q["names"][k][0]) for k in keys]; c=collections.Counter(x for x in w if x not in P["words"]); print("words of hand-made tasks that are neither practised nor held:",dict(c))
O=pickle.load(open("codes_few1855.pkl","rb")); print({k:v for k,v in collections.Counter(w).items()})
