import torch
p="/data/minjun_dev/toy-NEO/runs_mdlarc/neo-on-arc-base-spliced-off-bank-all6-many-s42-d384-e330/pretrain/"
c=torch.load(p+"tiny.epoch150.pt",map_location="cpu",weights_only=False); print({k:(type(v).__name__, len(v) if hasattr(v,'__len__') else v) for k,v in c.items()})
o=c.get("optimizer_state") or c.get("optimizer") ; print(str(o)[:300]); print(sum(v.numel() for v in c["model_state"].values()), {str(v.dtype) for v in c["model_state"].values()})
