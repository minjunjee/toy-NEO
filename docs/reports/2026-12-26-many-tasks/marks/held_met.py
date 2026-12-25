"""held_met.py     CPU, once. held_seeds.json: the tasks of held_seeds.txt that may be counted (no pair of theirs in MANY, up to turns and colours; keys.npy of attack/leak.py), with their first-named seed, their likeness to the nearest task of MANY and
whether one plain operation of the whole grid answers them. Reads the pool as data."""
import csv, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; P = Path("/data/minjun_dev/toy-NEO/arc/barc/packed"); A = H.parent.parent / "attack/out/keys.npy"
K = np.load(A)[:, 0]; ps = np.load(P / "pair_start.npy"); ids = np.load(P / "ids.npy").tolist(); at = {t: i for i, t in enumerate(ids)}; read = lambda n: (P / n).read_text().split()  # noqa: E731
many = np.zeros(len(ids), bool); many[[at[t] for t in read("many.txt")]] = True; pool = set(K[np.repeat(many, np.diff(ps))].tolist())
near = {r["id"]: r for r in csv.DictReader(open(P / "held_nearness.tsv"), delimiter="\t")}; seed = {}
for l in open(P / "meta.jsonl"):
    m = json.loads(l)
    if m["set"] == "held_seeds": seed[m["id"]] = m["seeds"][0]
out, met = {}, 0
for t in read("held_seeds.txt"):
    if set(K[ps[at[t]]:ps[at[t]] + 5].tolist()) & pool: met += 1; continue
    out[t] = [seed[t], float(near[t]["likeness_many"]), near[t]["operation"] != "-"]
(H / "held_seeds.json").write_text(json.dumps(out)); print(len(out), "tasks count,", met, "left out because MANY holds one of their first five pairs;", len(set(v[0] for v in out.values())), "seeds; likeness under 0.30:", sum(v[1] < .3 for v in out.values()), "; one plain operation:", sum(v[2] for v in out.values()))
