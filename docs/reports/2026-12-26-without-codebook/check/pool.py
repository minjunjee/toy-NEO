"""The 3,428 unnamed practice pairs the libraries were made of (draw 5, first half of the tasks), each read with my own reader: vectors, source task, operation. And which of them is each library program."""
import sys, os
from trained import *
import library_bank as LB
from own import Own
run,lib,out=sys.argv[1:4]
class E: pass
e=E(); W=WORK/run; g=grids(W/'assets'); e.own,e.unseen=g['own'],g['unseen']; import mdl_model; sys.path.append(str(W/'src')); sys.path.append(str(TREE)); import output_rules; e.do,e.rules=output_rules.carried_out,output_rules
s=LB.Pairs(e); pool=s.turned(True,8)+s.banked(True,8); print(len(pool),'pairs',flush=True)
o=Own(run); v,num=o.read([(x[1],x[2]) for x in pool]); f=v.reshape(len(v),-1)
if num is None: L=np.load(lib.replace('.json','.vectors.npy')).reshape(-1,6,32); c=(L.reshape(len(L),-1)@f.T)/6; who=c.argmax(1); near=c.max(1)
else: L=np.array(json.loads(Path(lib).read_text())); c=(L[:,None]==num[None]).all(-1); who=c.argmax(1); near=c.max(1).astype(float)
print('library programs',len(L),'found among my readings: least likeness',near.min(),'mean',near.mean())
name=[str(x[3][1] if x[3][0]=='simple' else s.b.ops[x[3][1]]) for x in pool]
np.savez_compressed(out,vectors=v.astype(np.float32),numbers=np.zeros(0) if num is None else num,task=np.array([x[0] for x in pool]),op=np.array(name),who=who,near=near,cells=np.array([[len(x[1]),len(x[1][0]),len(x[2]),len(x[2][0])] for x in pool]))
