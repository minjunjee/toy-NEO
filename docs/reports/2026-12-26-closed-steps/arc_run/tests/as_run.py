"""as_run.py <gate_<arm>.pt> <half 0|1> <out.pt>     the gate's network and steps in the form of a checkpoint of the run (INTERFACE.md): MANY's epoch 200 around it, the steps as lists.*"""
import sys, torch
P = "/data/minjun_dev/toy-NEO/runs_mdlarc/neo-on-arc-base-spliced-off-bank-all6-many-s42-d384-e330/pretrain/tiny.epoch200.pt"
c = torch.load(P, map_location="cpu", weights_only=False); g = torch.load(sys.argv[1], map_location="cpu", weights_only=False); half = int(sys.argv[2])
assert set(g["model"]) == set(c["model_state"]); c = {k: v for k, v in c.items() if k not in ("optimizer_state", "scheduler_state")}
c["model_state"] = {**{k: v.float() if v.is_floating_point() else v for k, v in g["model"].items()}, **{"lists." + k: v for k, v in g["steps"].items()}, "lists.seen": torch.tensor(g["i"])}
c["lists"] = dict(questions=4000, tasks=20, arc=4, index="", paste=1, half=half, weight=0.6, start="gate", form=1); torch.save(c, sys.argv[3]); print(sys.argv[3], "updates", g["i"], {k: str(type(v).__name__) for k, v in c.items()})
