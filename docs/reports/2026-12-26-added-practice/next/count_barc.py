"""Counts, on the CPU, sequences and tokens of one epoch of the best setting, and what BARC tasks drawn as RE-ARC tasks are (one pair a task and epoch, 2 to 4 demonstrations) would add."""
import json, random
import numpy as np
A = "/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42/assets/"; rng = random.Random(0)
size = lambda p: sum(len(g) * (len(g[0]) + 1) for g in (p["input"], p["output"])) + 3
C, R = json.load(open(A + "challenges.json")), json.load(open(A + "rearc_challenges.json"))
regular = {k: v for k, v in C.items() if k not in R}; print("tasks in challenges", len(C), "in the RE-ARC file", len(R), "regular", len(regular), "pairs of a RE-ARC task", np.percentile([len(t["train"]) for t in R.values()], (0, 50, 100)))
def draws(pairs, target, lower, upper):
    others = [i for i in range(len(pairs)) if i != target]; k = rng.randint(min(lower, len(others)), min(upper, len(others))); return rng.sample(others, k)
reg = []
for t in regular.values():
    P = [p for p in t["train"] + t.get("test", []) if p.get("output")]; P = [p for p in t["train"] if p.get("output")]
    for i in range(len(P)): n = len(P) - 1; reg.append(size(P[i]) + sum(size(P[j]) for j in draws(P, i, (n + 1) // 2, n)))
rea = [size(t["train"][i]) + sum(size(t["train"][j]) for j in draws(t["train"], i, 2, 4)) for t in R.values() for i in rng.sample(range(len(t["train"])), min(10, len(t["train"])))]
print(f"one epoch: regular {len(reg)} sequences, mean {np.mean(reg):.0f} tokens; RE-ARC {len(rea)}, mean {np.mean(rea):.0f}; together {(len(reg) + len(rea)) / 16:.0f} batches of 16 and {(sum(reg) + sum(rea)) / 1e6:.2f} million tokens")
good = lambda g: isinstance(g, list) and 1 <= len(g) <= 30 and all(isinstance(r, list) and len(r) == len(g[0]) and 1 <= len(r) <= 30 for r in g) and all(isinstance(v, int) and 0 <= v <= 9 for r in g for v in r)
B, seeds = [], []
for line in open("/data/minjun_dev/toy-NEO/arc/barc/data_100k.jsonl"):
    try: row = json.loads(line)
    except json.JSONDecodeError: continue
    if not B: print("fields of a BARC row", {k: str(v)[:80] for k, v in row.items()})
    E = [dict(input=p[0], output=p[1]) for p in row["examples"] if len(p) == 2 and good(p[0]) and good(p[1])]
    if len(E) >= 5: B.append(E)
n = np.array([len(b) for b in B]); print("BARC tasks with 5 usable pairs", len(B), "pairs", int(n.sum()), "with all 30", int((n >= 30).sum()), "with 10 or more", int((n >= 10).sum()))
bar = [size(b[i]) + sum(size(b[j]) for j in draws(b, i, 2, 4)) for b in B for i in [rng.randrange(len(b))]]; base = sum(reg) + sum(rea)
for k in (1000, 2000, 4000): print(f"{k} BARC tasks an epoch, one pair each: {100 * k / (len(reg) + len(rea)):.0f}% more sequences, {100 * k * np.mean(bar) / base:.0f}% more tokens (mean {np.mean(bar):.0f})")
