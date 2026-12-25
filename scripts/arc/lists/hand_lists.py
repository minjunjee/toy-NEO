"""Makes hand_lists.json: the training tasks that the count by hand writes with two or three operations, for the ceiling of write_lists.py. Counting only, on the CPU, no network.
python hand_lists.py <folder with run1/verified.jsonl and run2/verified.jsonl> <grids file in cache/>
  task -> kind: "practised", every step is an operation that is practised alone (turns, exchanges, the 22 kinds of bank_practice.py); "one step missing"; "other". The first two are the 27 tasks of the hand count
          held: the list was right on 18 of 20 new grids when it was found, else only on the task's own pairs
          lists: up to 6 of {"bg", "ops", "own", "unseen"}: which colour counts as the background (black, or the commonest one: new grids change it), and how many of the own pairs and of the 16 unseen grids the list gives;
                 those with the fewest steps that are not practised first, then the most right on unseen grids"""
import itertools, json, sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import numpy as np, ops, bank_practice as BP
p = BP.practice(); S = {p.bank.ops[i] for k in BP.KINDS for i in p.members[k]} | {p.bank.ops[i] for i in p.simple}; G = json.loads(Path(sys.argv[2]).read_text()); found = {}
def right(l, bg, pairs):
    n = 0
    for q in pairs:
        try: g = ops.run(np.asarray(q["input"], np.int8), l, bg)
        except (IndexError, ValueError, KeyError): g = None
        n += g is not None and g[-1].tolist() == q["output"]
    return n
rows = [r for f in ("run1", "run2") for r in map(json.loads, open(f"{sys.argv[1]}/{f}/verified.jsonl")) if r["n"] in (2, 3) and not r["input"] and r["task"] in G["unseen"]]
short = {}
for r in map(json.loads, itertools.chain(*(open(f"{sys.argv[1]}/{f}/verified.jsonl") for f in ("run1", "run2")))):
    if r["n"] and not r["input"]: short[r["task"], bool(r["held"])] = min(r["n"], short.get((r["task"], bool(r["held"])), 9))
for r in rows:
    t, held = r["task"], bool(r["held"])
    if r["n"] > short[t, held] or not held and (t, True) in short: continue                        # the shortest list, and one that holds on new grids if there is any
    ways = r["held"] if held else [[c for c in itertools.islice(itertools.product(*[[(h[0], n, *h[2:]) for h in s for n in (h[1] or [None])] for s in l["steps"]]), 3000)] for l in r["lists"][:40]]
    ways = {tuple((o[0], *([o[1]] if o[1] else []), *o[2:]) for o in l) for w in ways for l in w}; ways = [l for l in ways if not any(o[0][-1] == "*" or "input" in o[0] for o in l)]
    ways = sorted(ways, key=lambda l: (-sum(o in S for o in l), str(l)))[:200]
    found.setdefault(t, {}).update({(l, bg): held for l in ways for bg in ("commonest", "black")})
out = {}
for t, w in sorted(found.items()):
    ls = [{"bg": bg, "ops": l, "own": right(l, bg, G["own"][t]), "unseen": right(l, bg, G["unseen"][t]), "practised": sum(o in S for o in l)} for l, bg in w]
    ls = sorted((l for l in ls if l["own"] >= len(G["own"][t]) - 1 or l["unseen"] >= 8), key=lambda l: (len(l["ops"]) - l["practised"], -l["unseen"], -l["own"], str(l["ops"])))
    if not ls: continue
    lack = min(len(l["ops"]) - l["practised"] for l in ls); out[t] = {"kind": ["practised", "one step missing", "other"][min(lack, 2)], "held": any(w.values()), "lists": [{k: l[k] for k in ("bg", "ops", "own", "unseen")} for l in ls[:6]]}
(Path(__file__).resolve().parent / "hand_lists.json").write_text("{\n" + ",\n".join(f"{json.dumps(t)}: {json.dumps(v)}" for t, v in out.items()) + "\n}\n")
for held in (True, False):
    for k in ("practised", "one step missing", "other"): v = [t for t in out if out[t]["kind"] == k and out[t]["held"] == held]; print("held on new grids" if held else "own pairs only", "|", k, len(v), "| best list right on 8 of the 16 unseen grids", sum(max(l["unseen"] for l in out[t]["lists"]) >= 8 for t in v), *(v if k != "other" else []))
