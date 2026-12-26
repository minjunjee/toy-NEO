"""how long does one pass over many pictures take beside the training? cells a batch against seconds"""
import os, sys, time, json; from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = ([str(H / "standin")] if os.environ.get("STANDIN") else []) + [str(H.parent / "tree/src")]
import numpy as np, torch; torch.cuda.set_per_process_memory_fraction(9.5 / 95); torch.backends.cuda.matmul.allow_tf32 = True
import list_steps
t0 = time.time(); L = list_steps.load(sys.argv[1], device="cuda"); print(list_steps.__file__, "loaded", round(time.time() - t0, 1), flush=True); r = np.random.default_rng(0)
for cells in (2000, 10000, 30000, 60000):
    x = [r.integers(0, 10, (12, 12)) for _ in range(cells // 144)]; t0 = time.time(); b = L.asked(x, [[(12, 12)] * 3] * len(x)); torch.cuda.synchronize(); a = time.time() - t0; ts = []
    for w in range(6): torch.cuda.synchronize(); t0 = time.time(); z = L.step1(w, b); torch.cuda.synchronize(); ts.append(time.time() - t0)
    print(cells, "cells,", len(x), "pictures: built in", round(a, 2), "s; passes", [round(1000 * t) for t in ts], "ms, peak", round(torch.cuda.max_memory_reserved() / 2 ** 30, 2), "GiB", flush=True)
