"""parts.py was handed the answers that the earlier script (scripts/arc/colour_codes/table.py) had stored for this run; are they what parts.py itself would get? 3,000 of them asked again.   ../marks/run.sh <run> ../checks/again.py"""
import pickle, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "marks"))
from net import *
old = pickle.loads(Path(f"/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes/out/seen-{RUN}.pkl").read_bytes()); some = random.Random(0).sample(sorted(k for k, v in old.items() if v), 1500) + random.Random(1).sample(sorted(k for k, v in old.items() if not v), 1500)
now = right([([h], NEW[t][n]["input"], NEW[t][n]["output"]) for h, (t, _, n) in zip(put_together([k[1] for k in some]), some)])
print("right before and now", sum(now[:1500]), "of 1500; wrong before and right now", sum(now[1500:]), "of 1500")
