"""Do test pairs of evaluation tasks equal a demonstration (of any evaluation task) up to a turn and the colours? And does the finished run's file hold a test output?"""
import json
from pathlib import Path
import numpy as np
EV={f.stem:json.loads(f.read_text()) for f in Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation").glob("*.json")}
def key(gs):
    name={}; out=[]
    for g in gs: out.append((len(g),len(g[0]))); out.extend(name.setdefault(v,len(name)) for r in g for v in r)
    return tuple(out)
def turns(gs):
    for f in (0,1):
        for k in range(4): yield [np.rot90(np.array(g)[::-1] if f else np.array(g),k).tolist() for g in gs]
demo={}
for t,v in EV.items():
    for i,p in enumerate(v["train"]):
        for q in turns([p["input"],p["output"]]): demo.setdefault(key(q),set()).add((t,i))
hit=[(t,i,sorted(demo[key([p["input"],p["output"]])])) for t,v in EV.items() for i,p in enumerate(v["test"]) if key([p["input"],p["output"]]) in demo]
print("test pairs that equal a demonstration up to a turn and the colours:",len(hit),hit)
F=json.loads(Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_s42/assets/challenges.json").read_text())
print("tasks with a test output in the finished run's file:",sum(any("output" in p for p in v.get("test",[])) for v in F.values()))
