"""How firm are the numbers over the three best-setting runs? No network. Tasks carried out elsewhere in all runs, and whether they are a kind of the bank; which operations exist in which run."""
import collections, itertools, json, pickle, sys, numpy as np
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import kinds
H = Path(__file__).resolve().parent; RUNS = ["rearc_s42", "rearc_all6_s42", "rearc_spliced_off_s42"]; O = pickle.load(open(H / "data/ops.pkl", "rb")); S = pickle.load(open(H / "data/steps.pkl", "rb"))["tasks"]
per = {r: json.load(open(H / f"out/programs-neo_on_arc_{r}.json"))["per"] for r in RUNS}; far = {r: {t for t, v in p.items() if "elsewhere" in v and np.mean(v["elsewhere"]) >= .5} for r, p in per.items()}
whole = collections.defaultdict(set); [whole[t].add(str(k)) for k, v in O["whole"].items() for t in v]; [whole[t].add(str(kinds.general(l[0][0]))) for t, ls in S.items() for l in ls if len(l) == 1]
every, some = set.intersection(*far.values()), set.union(*far.values()); print({r: len(v) for r, v in far.items()}, "in all three", len(every), "in one or more", len(some)); print("each:", {(a, b): len(far[a] & far[b]) for a, b in itertools.combinations(RUNS, 2)})
for t in sorted(some): print("  ", t, "all" if t in every else "", sorted(whole[t]) or "no single operation")
for r in RUNS + ["base_all6_s42", "base_spliced_off_bank_all6_s42"]:
    p = json.load(open(H / f"out/programs-neo_on_arc_{r}.json"))["per"]; ask = [t for t in p if "elsewhere" in p[t]]
    for name, ts in (("whole rule is one operation", [t for t in ask if whole[t]]), ("no single operation", [t for t in ask if not whole[t]])): print(r, "|", name, len(ts), "tasks | carried out elsewhere", sum(np.mean(p[t]["elsewhere"]) >= .5 for t in ts), "| mean right elsewhere", round(100 * np.mean([np.mean(p[t]["elsewhere"]) for t in ts]), 1), "| works at home", sum(p[t]["home"] >= 4 for t in ts))
