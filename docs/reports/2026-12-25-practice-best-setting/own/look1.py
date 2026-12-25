"""For the reader: on how much of the pool a rule applies, against how far its program goes. No network. look1.py <programs file>"""
import json, pickle, sys, collections, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; R = pickle.load(open(H / "data/rules.pkl", "rb")); d = json.load(open(sys.argv[1])); per = d["per"]
wide = {t: np.mean([z is not None and z != g and (z == y) == False for z, (_, g, y) in zip(v, R["pool"])]) for t, v in R["table"].items()}
size = lambda t: collections.Counter((len(z) == len(g) and len(z[0]) == len(g[0])) for z, (_, g, _) in zip(R["table"][t], R["pool"]) if z and z != g)
for lo, hi in ((0, .2), (.2, .5), (.5, .8), (.8, 1.01)):
    ts = [t for t in per if "elsewhere" in per[t] and lo <= wide[t] < hi]; print(f"rule gives an answer on {lo:.0%} to {min(hi, 1):.0%} of the pool: {len(ts)} tasks, mean right elsewhere {100 * np.mean([np.mean(per[t]['elsewhere']) for t in ts]):.1f}%, on half or more {sum(np.mean(per[t]['elsewhere']) >= .5 for t in ts)}")
for t in sorted((t for t in per if "elsewhere" in per[t]), key=lambda t: -np.mean(per[t]["elsewhere"]))[:60]: print(t, per[t]["program"], "home", per[t]["home"], "elsewhere", f"{np.mean(per[t]['elsewhere']):.2f}", "best", f"{np.mean(per[t]['best_elsewhere']):.2f}", "floor", f"{np.mean(per[t]['floor']):.2f}", "applies to", f"{wide[t]:.2f}", "same size", f"{size(t)[True] / max(1, sum(size(t).values())):.2f}")
