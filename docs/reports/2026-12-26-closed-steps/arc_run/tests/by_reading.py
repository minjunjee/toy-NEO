"""by_reading.py <checkpoint> <training|evaluation|held|usual> ...     no search: the codes that are READ from a task's demonstrations, carried out on the same demonstrations and on the test inputs, one pass each, seconds. How far are the steps from
repeating a demonstration at all, and does it depend on the size of the picture? The answers of tests are compared for ARC's training tasks and for the BARC tasks; for evaluation tasks only the demonstrations are looked at."""
import json, os, pickle, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "tree/src"))
import numpy as np, torch
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(6 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
else: sys.path.append(str(H)); import cpu
import list_steps, list_search as S
from changed import changed
g = lambda v: np.array(v, np.int8); D = H.parent / "marks/data"; ARC = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training"); P = "/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_many_s42/assets/challenges.json"  # noqa: E731
def tasks(what):
    """{name: (demonstrations, [(test input, answer or None)])}"""
    if what == "training": return {f.stem: ([(g(p["input"]), g(p["output"])) for p in t["train"]], [(g(p["input"]), g(p["output"])) for p in t["test"]]) for f in sorted(ARC.glob("*.json")) for t in [json.loads(f.read_text())]}
    if what == "evaluation": return {t: (v["train"], [(x, None) for x in v["test"]]) for t, v in S.tasks_of(P, sorted(t for t, v in json.load(open(P)).items() if "test" in v)).items()}
    G = pickle.load(open(D / "gate_held.pkl", "rb"))["tasks"] if what == "held" else pickle.load(open(D / "data_held.pkl", "rb")); return {f"{i}-{t}": ([(x, y) for x, y, _ in v[:3]], [v[3][:2]]) for i, (t, v) in enumerate(G)}
L = list_steps.load(sys.argv[1], device="cuda" if torch.cuda.is_available() else "cpu"); print(sys.argv[1], "half", L.half); pc = lambda v: f"{100 * np.mean(v):5.1f}" if len(v) else "    -"; FEW = int(os.environ.get("FEW", 0))  # noqa: E731
for what in sys.argv[2:]:
    T = {t: v for t, v in tasks(what).items() if list_steps.fits(v[0]) and len(v[0]) >= 2}; T = dict(list(T.items())[:FEW or None]); names = list(T); C = {}; R = []
    for at in S.parts([sum(x.size + y.size for x, y in T[t][0]) for t in names], 30000):
        for i, c in zip(at, L.read([T[names[i]][0] for i in at]).tolist()): C[names[i]] = c
    jobs = [(t, x, y, k) for t in names for k, some in ((0, T[t][0]), (1, T[t][1])) for x, y in some if y is None or y.shape == x.shape]
    for at in S.parts([x.size for _, x, _, _ in jobs], 60000):
        js = [jobs[i] for i in at]; b = L.asked([x for _, x, _, _ in js], [[y.shape for _, y in T[t][0][:3]] for t, _, _, _ in js]); w, d = (torch.tensor([C[t][k] for t, _, _, _ in js], device=b["x"].device) for k in (0, 1))
        rule = [changed(x, y) if y is not None else np.zeros(x.shape, bool) for _, x, y, _ in js]; m, y = L.flat(b, rule).bool(), L.flat(b, [x if y is None else y for _, x, y, _ in js]).long(); a = L.step1(w, b) > 0
        ok = lambda wrong: (L.per(b, wrong) == 0).tolist()  # noqa: B023, E731
        R += [(t, k, x.size, y is None, *v) for (t, x, y, k), *v in zip(js, ok(a != m), ok(L.step2(d, b, m).argmax(-1) != y), ok(L.step2(d, b, a).argmax(-1) != y))]
    print(f"{what}: {len(names)} tasks\n   {'':34s}pictures  marks right  over the rule's marks  two steps")
    for k, name in ((0, "demonstrations"), (1, "test inputs")):
        for lo, hi in ((0, 10 ** 4), (0, 100), (101, 200), (201, 400), (401, 900)):
            v = [r for r in R if r[1] == k and lo <= r[2] <= hi and not r[3]]
            if v: print(f"   {name:16s}{'all' if hi == 10 ** 4 else f'{lo} to {hi} cells':18s}{len(v):8d}  {pc([r[4] for r in v])}        {pc([r[5] for r in v])}                  {pc([r[6] for r in v])}")
    every = [[r for r in R if r[0] == t and r[1] == 0] for t in names]; print(f"   tasks with ALL demonstrations right: marks {sum(all(r[4] for r in v) for v in every)}, over the rule's marks {sum(all(r[5] for r in v) for v in every)}, two steps {sum(all(r[6] for r in v) for v in every)}", flush=True)
