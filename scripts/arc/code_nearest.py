#!/usr/bin/env python3
"""Where the programmer puts new tasks: cosine of the read code to the nearest stored task code for trained and evaluation tasks,
and what the nearest stored code and the read code solve on the evaluation tasks, weights frozen (40% model).

    python scripts/arc/code_nearest.py
"""
import sys, numpy as np, torch
sys.path.insert(0,'src'); sys.path.insert(0,'scripts/arc')
from evals.arc import predict, read_codes
from evaluate import load_run
dev=torch.device('cuda'); model,config,step=load_run(__import__('pathlib').Path('runs/arc30_refine3_given_moved_more_s0'),dev)
V=config['model']['variants']; T=400
with torch.no_grad(): table=model.table.weight.float()[torch.arange(T,device=dev)*V]
tn=torch.nn.functional.normalize(table,dim=1)
t=lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(dev)
def reads(path, n):
    f=np.load(path); out=[]
    for k in range(n):
        d=np.flatnonzero(f['demo_task']==k)
        out.append(read_codes(model,t(f['demo_inputs'][d]),t(f['demo_outputs'][d]),64).mean(0))
    return f, torch.stack(out)
fh, rh = reads('data/arc/rearc_heldout_30.npz', 400)
fe, re_ = reads('data/arc/arc_evaluation_30.npz', 400)
for name,r in (('trained tasks',rh),('evaluation tasks',re_)):
    c=torch.nn.functional.normalize(r,dim=1)@tn.T
    best=c.max(1)
    print(f"{name}: cosine of the read code to its nearest stored code, median {best.values.median():.3f}; norm of read code median {r.norm(dim=1).median():.1f} (stored {table.norm(dim=1).median():.1f})")
    if name=='trained tasks': print(f"  nearest stored code is its own task: {100*(best.indices.cpu()==torch.arange(400)).float().mean():.1f}%")
# evaluation tasks: does the nearest stored code reproduce the demos, and solve the test?
c=torch.nn.functional.normalize(re_,dim=1)@tn.T; nn_idx=c.argmax(1)
demo_ok=[]; test_ok=[]
for k in range(400):
    d=np.flatnonzero(fe['demo_task']==k); q=np.flatnonzero(fe['test_task']==k)
    code=table[nn_idx[k]].expand(len(d),-1).to(model.table.weight.dtype)
    demo_ok.append(bool((predict(model,t(fe['demo_inputs'][d]),code,64)==t(fe['demo_outputs'][d])).flatten(1).all(1).all()))
    code=table[nn_idx[k]].expand(len(q),-1).to(model.table.weight.dtype)
    test_ok.append(float((predict(model,t(fe['test_inputs'][q]),code,64)==t(fe['test_outputs'][q])).flatten(1).all(1).float().mean()))
print(f"evaluation tasks under their nearest stored code: demos all reproduced {100*np.mean(demo_ok):.1f}%, tests right {100*np.mean(test_ok):.1f}%")
own=[]
for k in range(400):
    q=np.flatnonzero(fe['test_task']==k); code=re_[k].expand(len(q),-1).to(model.table.weight.dtype)
    own.append(float((predict(model,t(fe['test_inputs'][q]),code,64)==t(fe['test_outputs'][q])).flatten(1).all(1).float().mean()))
print(f"evaluation tasks under their read code: tests right {100*np.mean(own):.1f}%")
