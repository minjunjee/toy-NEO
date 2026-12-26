"""save-and-continue for both copies of train.py: after --limit seconds the whole state is written and the run ends; the same command goes on from there. Nothing else changes."""
import sys
for d in ("same_world", "changed_world"):
    p = f"{sys.argv[1]}/{d}/train.py"; s = open(p).read()
    if "--limit" in s: continue
    s = s.replace('A = p.parse_args()\n', 'a("--limit", type=float, default=1380)\nA = p.parse_args(); T_START = time.time()\n', 1)
    old = 'for i in range(A.steps):\n'; assert old in s
    s = s.replace(old, '''STATE = f"{measure.HERE}/out/{A.name}_state.pt"; begin = 0; used = 0.0
if os.path.exists(STATE):
    q = torch.load(STATE, map_location=dev, weights_only=False); M.load_state_dict(q["model"]); [o.load_state_dict(z) for o, z in zip(opts, q["opts"])]; begin, hist, run, used = q["next"], q["hist"], q["run"], q["used"]
    torch.set_rng_state(q["rng"].cpu()); torch.cuda.set_rng_state(q["cuda"].cpu()) if dev == "cuda" else None; t0 = time.time() - used; say(f"goes on from step {begin}")
for i in range(begin, A.steps):
    if i > begin and time.time() - T_START > A.limit:
        torch.save(dict(model=M.state_dict(), opts=[o.state_dict() for o in opts], next=i, hist=hist, run=run, used=time.time() - t0, rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if dev == "cuda" else None), STATE); say(f"stopped for others at step {i}"); sys.exit(0)
''', 1).replace("import argparse, json, math, os, time", "import argparse, json, math, os, sys, time", 1).replace('log = open(f"{measure.HERE}/logs/{A.name}.txt", "w")', 'log = open(f"{measure.HERE}/logs/{A.name}.txt", "a")', 1)
    open(p, "w").write(s); print("patched", p)
