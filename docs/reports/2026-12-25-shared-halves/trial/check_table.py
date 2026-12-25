import pickle,hashlib,random,numpy as np
P=pickle.load(open("made/table.pkl","rb")); t=np.load("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_parts/src/parts_table.npz")
exam=np.array([random.Random(f"exam {hashlib.md5(repr(p[1]).encode()).hexdigest()}").random()<0.2 for p in P]); keep=[p for p,e in zip(P,exam) if not e]
print(len(P),exam.sum(),len(keep),len(t["marks_of"]))
of=np.stack([p[3] for p in keep]); size=np.array([(len(p[1]),len(p[1][0])) for p in keep]); 
if len(keep)==len(t["marks_of"]):
    print("pictures same size",(size==t["picture_size"]).all(),"marks_of same",(of==t["marks_of"]).mean(),"rows",(of==t["marks_of"]).all(1).mean())
    flat=np.concatenate([np.array(p[1],np.uint8).ravel() for p in keep]); print("pictures same",np.array_equal(flat,t["pictures"]))
    first=np.cumsum([0]+[len(p[2]) for p in keep]); print(np.array_equal(first,t["first"])); 
    a=t["answer"]; b=np.concatenate([p[4] for p in keep]); print(a.shape,b.shape, ((a>0)==(b>0)).mean() if a.shape==b.shape else "")
