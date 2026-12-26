"""cut_list.json: what the run practises and what it keeps back. Nothing here is chosen by hand; two limits are set by hand (LIMIT, and the two operations that one pair cannot tell)."""
from places import *
import json
import pickle, collections, numpy as np, bank_practice as BP
F=pickle.load(open("final_list.pkl","rb")); d=np.load(MADE/"pieces.npz"); T,Y=d["table"],d["steady"]; LIMIT=.35
cut=[('crop','cells|*|figure'),('enlarge',2),('exchange','#','#'),('half',),('join four','quarters'),('paint','cells|*|=#','self','over','#'),('paint','cells|*|figure','holes','over','#'),('paint','cells|*|figure','self','over','#'),('repeat',1,2),('repeat',2,2),('turn','diagonal flip'),('turn','flip'),('turn','half turn'),('turn','quarter')]
assert set(cut)<=set(BP.DRAWN); assert {g for g in F["kin"]}<=set(cut)|{('join','flip along')}
pieces=[0,1]+F["need"]; p=BP.Practice(True); tab=p.bank.table; ops={k:p.every[k] for k in BP.DRAWN}
A=np.stack([T[:,n] for n in pieces]+[tab[:,o] for k in cut for o in ops[k]],1)
def near(y,w): h=A[w]==y[w][:,None]; return round(float(h.any(1).mean()),2)
hp={n:near(T[:,n],Y[:,n]) for n in F["rest"]}; held=[n for n,v in hp.items() if v<=LIMIT]
hk={}
for k in [k for k in BP.DRAWN if k not in cut]+[k for k in BP.HELD_OUT if k not in (("join","flip along"),("join four","mirrors"))]:
    v=[]
    for o in p.every[k]:
        w=p.bank.where[o]
        if w is None: w=np.flatnonzero(tab[:,o]!=0)
        if len(w): v.append(near(tab[:,o],w))
    hk[k]=round(float(np.mean(v)),2) if v else None
print("left-over pieces, share of their grids where a practised operation does the same:",hp); print("our kinds that are not practised, the same:",hk)
TAKES=.2          # and it may not take more than this share of the grids of any practised operation, because no question may show what a kept-back one would make too
P_=[(n,T[:,n],np.flatnonzero(Y[:,n])) for n in pieces]+[(k,tab[:,o],p.bank.where[o]) for k in cut for o in ops[k]]
def takes(cols): return max((round(float((cols[w]==y[w][:,None]).any(1).mean()),2),str(n)) for n,y,w in P_ if len(w))
tp={n:takes(T[:,[n]]) for n in held}; tk={k:takes(tab[:,p.every[k]]) for k,v in hk.items() if v is not None and v<=LIMIT}; print("the most a kept-back one takes from a practised one:",tp,tk)
held=[n for n in held if tp[n][0]<=TAKES]; hkeep=[k for k in tk if tk[k][0]<=TAKES]
H=np.stack([T[:,n] for n in held]+[tab[:,o] for k in hkeep for o in p.every[k]],1); lost={}
for n in pieces: w=Y[:,n]; lost[n]=round(float((H[w]==T[w,n][:,None]).any(1).mean()),2)
for k in cut:
    v=[(H[p.bank.where[o]]==tab[p.bank.where[o],o][:,None]).any(1).mean() for o in ops[k]]; lost[k]=round(float(np.mean(v)),2)
print("practised, share of grids lost to what is kept back, the ten largest:",sorted(lost.items(),key=lambda x:-x[1])[:10])
json.dump({"found":cut,"pieces":pieces,"held":held,"held kinds":hkeep},open(MADE/"cut_list.json","w")); print("practised",len(cut)+len(pieces),"| held pieces",held,"| held kinds",len(hkeep),hkeep)
