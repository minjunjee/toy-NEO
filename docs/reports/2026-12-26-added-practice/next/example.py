import io, contextlib, json, re
import numpy as np
from pathlib import Path
N = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()): exec((N / "concepts.py").read_text().split("for run in (")[0].replace("Path(__file__)", f"Path('{N}/concepts.py')"))
v = by["boolean logical operations"]; want = {bid[i]: i for i in v}; k = -1; desc = {}
for line in open("/data/minjun_dev/toy-NEO/arc/barc/data_100k.jsonl"):
    try: r = json.loads(line); P = r["examples"][:5]
    except (json.JSONDecodeError, KeyError): continue
    if len(P) == 5 and all(len(p) == 2 and good(p[0]) and good(p[1]) for p in P):
        k += 1
        if k in want: desc[k] = re.sub(r"\s+", " ", r["source"].split("description:")[1].split("def ")[0].replace("#", ""))[:330]
z = np.load(C / "out/neo_on_arc_rearc_all6_s42-e330.npz"); c, right = z["codes"].astype(int)[idx], (z["wrong"] == 0)[idx]
for b, d in sorted(desc.items()): print(b, "right" if right[want[b]] else "wrong", c[want[b], 0].tolist(), d)
print(len(v), "tasks")
a = c[:, 0]
for code in (511, 502, 37, 226, 308, 178): print("code", code, "is in the program of", int((a == code).any(1).sum()), "of", len(a), "never-trained tasks")
