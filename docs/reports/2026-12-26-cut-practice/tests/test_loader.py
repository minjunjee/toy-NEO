"""test_loader.py <src> <questions a batch> <out> [batches an epoch, 60] [epochs, 1,121]: the real loader of the best setting on the processor. <out>: the ordinary tokens of these batches, for same_batches.py"""
import argparse, json, os, sys, time, pickle, collections; sys.dont_write_bytecode=True
E="/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42"; src,n,out=sys.argv[1:4]; MANY=int(sys.argv[4]) if len(sys.argv)>4 else 60; EPOCHS=[int(e)-1 for e in (sys.argv[5] if len(sys.argv)>5 else "1,121").split(",")]
os.environ.update(json.load(open(E+"/specs/neo/neo_on_arc_rearc_bank_all6_s42.environment.json")),CUDA_VISIBLE_DEVICES="",MDLARC_NEO_BANK=n)
from pathlib import Path; sys.path.insert(0,src)
import torch, numpy as np; torch.set_num_threads(4); import build, common, bank_practice as BP
build.resolve_device=lambda *a,**k: torch.device("cpu")
spec=json.load(open(E+"/specs/neo/neo_on_arc_rearc_bank_all6_s42.json"))
o=dict(spec["defaults"],**{k:v for k,v in spec["pretrain"].items() if k in ("epochs",)}); o.update(d_model=96,n_heads=4,d_ff=192,num_task_embedding_latents=8,checkpoint_path=None,data_path=Path(E)/"assets/challenges.json",num_workers=0,rearc_data_path=Path(E)/'assets/rearc_challenges.json')
t=time.time(); _,ds,loader,*_=build.build_model_and_data(argparse.Namespace(**o)); print("built",round(time.time()-t),"s | rearc",getattr(ds,"has_rearc_train_sampling",None),"| batches",len(loader),"| bank",ds.bank,flush=True)
aug=loader.augmentor
if hasattr(aug,"prepare_training_schedule"): aug.prepare_training_schedule(loader.batch_sampler)
keep=[]
for e in EPOCHS:
    aug.set_epoch(e); loader.batch_sampler.set_epoch(e); c=collections.Counter(); t=time.time(); tok=[0,0,0]
    for i,b in enumerate(loader):
        if i==MANY: break
        k=len(b["cu_seqlens"])-1; a=k-int(n); m=int(b["cu_seqlens"][a]); keep.append(b["input_ids"][:m].numpy().copy()); c.update(b["bank_kinds"].tolist()); tok[0]+=m; tok[1]+=int(b["cu_seqlens"][-1])-m; tok[2]=max(tok[2],int(b["cu_seqlens"][-1]))
    nk=len(getattr(BP,"FOUND",BP.KINDS+BP.SIMPLE)); print("epoch",e+1,min(MANY,len(loader)),"batches",round(time.time()-t,1),"s one process | ordinary tokens",tok[0],"practice tokens",tok[1],"largest batch",tok[2],"| questions: our kinds",sum(v for k,v in c.items() if k<nk),"pieces",sum(v for k,v in c.items() if k>=nk),"| kinds asked",len(c),"of",len(BP.DRAWN),flush=True)
pickle.dump(keep,open(out,"wb"))
