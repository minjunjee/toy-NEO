"""two_ways.py <checkpoint>     processor: the tree's list_steps.py against tests/standin, a second writing of INTERFACE.md on the gate's own steps.py: codes read, marks and colours of 12 held tasks"""
import os, pickle, subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H / "standin"), str(H.parents[2] / "many_tasks/final/tree/src")] if os.environ.get("STANDIN") else [str(H.parent / "tree/src")]        # the second writing stands on the tree without the steps
import torch  # noqa: E402
sys.path.append(str(H)); import cpu, list_steps
if len(sys.argv) == 3:
    G = [v for _, v in pickle.load(open(H.parent / "marks/data/gate_held.pkl", "rb"))["tasks"][:12]]; L = list_steps.load(sys.argv[1], device="cpu"); h = L.read([[(x, y) for x, y, _ in v[:3]] for v in G]); b = L.asked([v[3][0] for v in G], [[y.shape for _, y, _ in v[:3]] for v in G]); z = L.step1(h[:, 0], b); o = L.step2(h[:, 1], b, L.flat(b, [v[3][2] for v in G]).bool())
    torch.save(dict(h=h, z=z, o=o, file=list_steps.__file__), sys.argv[2]); sys.exit()
r = []
for s in ("", "1"): f = str(H / f"out/way{s}.pt"); subprocess.run([sys.executable, "-B", __file__, sys.argv[1], f], check=True, env={**os.environ, "STANDIN": s}); r.append(torch.load(f)); os.remove(f)
a, b = r; print(a["file"], b["file"]); print("same codes", torch.equal(a["h"], b["h"]), "| marks' numbers at most", f"{float((a['z'] - b['z']).abs().max()):.1e}", "apart, colours'", f"{float((a['o'] - b['o']).abs().max()):.1e}", "| same marks", torch.equal(a["z"] > 0, b["z"] > 0), "| same colours", torch.equal(a["o"].argmax(-1), b["o"].argmax(-1)))
