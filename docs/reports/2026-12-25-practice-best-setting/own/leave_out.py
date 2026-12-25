"""For the proposed test: which tasks would have to be left out so that an operation is no task's whole rule any more, and which other tasks have it as a step? No network."""
import collections, pickle, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import kinds
H = Path(__file__).resolve().parent; same = pickle.load(open(H / "data/rules.pkl", "rb"))["same"]; O = pickle.load(open(H / "data/ops.pkl", "rb"))["whole"]; S = pickle.load(open(H / "data/steps.pkl", "rb"))["tasks"]; whole, step = collections.defaultdict(set), collections.defaultdict(set)
for k, v in O.items(): whole[k] |= set(v)
for t, ls in S.items():
    for l in ls: [(whole if len(l) == 1 else step)[kinds.general(o)].add(t) for o, _ in l]
for k in sorted(step, key=lambda k: -len(step[k])):
    out = set().union(*(set(same[t]) | {t} for t in whole[k])) if whole[k] else set(); left = step[k] - out
    if whole[k] and left: print(k, "| leave out", sorted(out), "| a step of", sorted(left))
print("operations that are only a step, in two tasks or more:", [(k, sorted(v)) for k, v in step.items() if not whole[k] and len(v) > 1])
