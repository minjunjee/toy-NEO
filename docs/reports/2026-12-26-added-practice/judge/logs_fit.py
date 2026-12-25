"""Exact whole answers on training questions read from the logs, all finished NEO-on-ARC runs, beside the official score. CPU."""
import json, re
from pathlib import Path
import numpy as np
L = Path("/data/minjun_dev/toy-NEO/runs_mdlarc"); W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"); rows = {}
pat = re.compile(r"^epoch=(\d+) lr=\S+ .*exact_output_accuracy=([\d.]+)%")
for f in sorted(L.glob("*.log")):
    r = f.stem
    if not (W / r / "runs").exists(): continue
    s = list((W / r / "runs").glob("*/evals/final/score.json"))
    if not s: continue
    fit = {}
    for line in open(f, errors="replace"):
        if line.startswith("epoch=") and "exact_output_accuracy" in line[:400]:
            m = pat.match(line)
            if m: fit[int(m[1])] = float(m[2])
    if 330 not in fit: continue
    m = lambda e: float(np.mean([fit[x] for x in range(e - 4, e + 1) if x in fit])); rows[r] = (json.loads(s[0].read_text())["percentage"], m(50), m(100), m(200), m(300), m(330))
for r, v in sorted(rows.items()): print(f"{r:58} score {v[0]:6.2f}  fit e50 {v[1]:5.1f} e100 {v[2]:5.1f} e200 {v[3]:5.1f} e300 {v[4]:5.1f} e330 {v[5]:5.1f}")
json.dump(rows, open(Path(__file__).parent / "out/logs_fit.json", "w"))
