"""lists_found.py <checkpoint> <training|evaluation|held|usual> <views> <out.json> [tasks at most]     for how many tasks does a list repeat all demonstrations, and how often is it right? 
training    ARC's 400 training tasks: the demonstrations are shown, the answers of the tests are compared after the search. The network was trained on all pairs of these tasks, the tests among them, though not as lists (the gate's lists saw BARC only)
evaluation  ARC's 400 evaluation tasks: only demonstrations and test inputs are read (the run's own challenges.json has no answers), so nothing can be said about right or wrong here
held, usual the 402 and the 400 BARC tasks no run was trained on (gate_held.pkl, data.pkl): three pairs shown, the fourth asked"""
import os, sys, json, pickle, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = ([str(H / "standin")] if os.environ.get("STANDIN") else []) + [str(H.parent / "tree/src")]
import numpy as np, torch
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GIB", 9.5)) * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
if not torch.cuda.is_available(): sys.path.append(str(H)); import cpu; cpu.PATCHED = getattr(cpu, "patch", lambda: 0)()
import list_steps, list_search as S
ck, what, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; g = lambda v: np.array(v, np.int8); ARC = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data"); D = H.parent / "marks/data"; truth = {}  # noqa: E731
if what == "training":
    T = {}
    for f in sorted((ARC / "training").glob("*.json")): t = json.loads(f.read_text()); T[f.stem] = dict(train=[(g(p["input"]), g(p["output"])) for p in t["train"]], test=[g(p["input"]) for p in t["test"]]); truth[f.stem] = [p["output"] for p in t["test"]]
elif what == "evaluation":
    P = "/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_many_s42/assets/challenges.json"; T = S.tasks_of(P, sorted(t for t, v in json.load(open(P)).items() if "test" in v))
else:
    G = pickle.load(open(D / "gate_held.pkl", "rb"))["tasks"] if what == "held" else pickle.load(open(D / "data_held.pkl", "rb")); T = {f"{i:03d}-{t}": dict(train=[(x, y) for x, y, _ in v[:3]], test=[v[3][0]]) for i, (t, v) in enumerate(G)}; truth = {f"{i:03d}-{t}": [v[3][1].tolist()] for i, (t, v) in enumerate(G)}
if len(sys.argv) > 5: T = dict(list(S.usable(T).items())[: int(sys.argv[5])])
t0 = time.time(); L = list_steps.load(ck, device="cuda" if torch.cuda.is_available() else "cpu"); print(f"{ck}, half {L.half}, {what}: {len(T)} tasks, {len(S.usable(T))} can be searched", flush=True)
found = S.search(L, T, n, float(os.environ.get("MIN", 14))); r = {"checkpoint": ck, "tasks": what, "in all": len(T), "searched": len(found)}
def count(name, strict, views, need=1):
    a = {t: S.voted(v["views"][:views], len(T[t]["test"]), strict) for t, v in found.items()}; have = {t: v for t, (v, k) in a.items() if any(x is not None for x in v) and max(k) >= need}
    r[name] = {"tasks with an answer from a list": len(have)}
    if truth: ok = sum(np.mean([x == y for x, y in zip(v, truth[t])]) for t, v in have.items()); r[name]["right"] = round(float(ok), 2); r[name]["right, %"] = round(100 * float(ok) / max(1, len(have)), 1)
V = max(len(v["views"]) for v in found.values()); r["views"] = V
for k in sorted({1, 2, 4, V}):
    if k <= V: count(f"{k} views, repeats all demonstrations", False, k); count(f"{k} views, also each one left out", True, k)
if V >= 4: count(f"{V} views, two votes or more, repeats all demonstrations", False, V, 2); count(f"{V} views, two votes or more, also each one left out", True, V, 2)
print(json.dumps(r, indent=1)); print(f"{time.time() - t0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2 ** 30 if torch.cuda.is_available() else 0:.1f} GiB"); json.dump(dict(r, found=found, truth=truth), open(out, "w"))
