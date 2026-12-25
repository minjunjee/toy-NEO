import sys, json; from pathlib import Path
sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
import torch; torch.cuda.set_per_process_memory_fraction(0.04)
import mdl_model, mdl_primitives as P
common, model, _ = mdl_model.load(Path(sys.argv[1]) / "src", Path("runs/whole/pretrain/tiny.pt")); net = P.Network(common, model, 20000, True)
d = json.load(open("e2e/assets/challenges.json")); t = [v["train"] for v in d.values()][:4]
try: net.answers([net.question(p[1:], p[0]["input"], p[0]["output"]) for p in t]); print("mdl_primitives takes the network without a word")
except SystemExit as e: print("mdl_primitives stops:", e)
