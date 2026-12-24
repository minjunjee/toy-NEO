"""Arm V asked. python viewask.py <seed> <run>. Upright grids, changed objects given.
own symbol: share of rules whose chosen symbol is the value's name / the opposite side. by act entry: does one act code always read a side the same way round?
swap: known pairs, act code of ANOTHER rule of the act, symbol of ANOTHER rule with that value and another act. find: 3 pairs, all act codes x all symbols, held out pairs (practised only in views)."""
import sys, json, random, statistics as st
from collections import Counter, defaultdict
import torch; torch.cuda.set_per_process_memory_fraction(0.0068)
import viewarm as va
from own import *
seed, run = int(sys.argv[1]), sys.argv[2]; dev = "cuda"; rnd = random.Random(f"viewask/{seed}")
m = va.V().to(dev); s = torch.load(f"{run}/model.pt", map_location=dev, weights_only=False); m.load_state_dict(s["model"]); m.act.on = True; m.eval().requires_grad_(False)
rules = s["rules"]; name = [parse(va.world.WHAT[b]) for _, b in rules]; sym = [va.SYMBOLS[i] for i in m.choice.argmax(1).tolist()]; ent = m.act.entry.tolist()
opp = {"up": "down", "down": "up", "left": "right", "right": "left", "ul": "dr", "dr": "ul", "ur": "dl", "dl": "ur"}
def how(i):
    (a, v), y = name[i], sym[i]
    if v is None or a in ("knight",): return None
    if isinstance(v, int): return "own" if y == ("colour", v) else "other"
    return "own" if y[1] == v else "opposite" if y[1] == opp[v] else "pose" if y[0] == "pose" else "other"
H = [how(i) for i in range(len(rules))]
print("colours", Counter(h for h, n in zip(H, name) if isinstance(n[1], int))); print("directions", Counter(h for h, n in zip(H, name) if isinstance(n[1], str) and n[0] != "turn")); print("turn", Counter(h for h, n in zip(H, name) if n[0] == "turn"))
print("act entries", len(set(ent)))
per = defaultdict(Counter)
for i, h in enumerate(H):
    if h: per[name[i][0], ent[i]][h] += 1
for k, c in sorted(per.items()): print("  ", k, dict(c))
def ask(w, n, strict=True):
    out = []; tries = 0
    while len(out) < n:
        o = scene(rnd); p = pick("largest", o) if o else None; y = output(w, o, p) if p else None
        if y is None or strict and any(q != w and output(q, o, p) == y for q in ALL): continue
        out.append((list(grid(o)), list(y), [int(any((r, c) in o[i][0] for i in p)) for r in range(10) for c in range(10)]))
    t = torch.tensor(out, device=dev); x, y, k = t[:, 0], t[:, 1], t[:, 2].bool(); return torch.where(k, x, 0), torch.where((x != 0) & ~k, 0, y)
ALL = [parse(n) for n in va.world.WHAT]
@torch.no_grad()
def score(x, y, c):
    L, G = [], []
    for i in range(0, len(x), 512):
        with torch.autocast("cuda", dtype=torch.bfloat16): z = m.executor(x[i:i+512], c[i:i+512], m.keys).float()
        L.append(torch.nn.functional.cross_entropy(z.transpose(1, 2), y[i:i+512], reduction="none").sum(1)); G.append((z.argmax(2) == y[i:i+512]).all(1))
    return torch.cat(L), torch.cat(G)
code = lambda e, k: torch.cat([m.act.book[e], m.symbol[k]])
kinds = lambda w: "colour" if isinstance(w[1], int) else "turn" if w[0] == "turn" else "direction"
res = defaultdict(list); known = defaultdict(list)
for i, n in enumerate(name):
    if n[1] is not None and n[0] != "knight": known[n].append(i)
for w, mine in sorted(known.items(), key=str):                               # swaps on known pairs, the way round of the act entry respected or not
    x, y = ask(w, 32); own = [];
    oth = [i for i, n in enumerate(name) if n[0] == w[0] and n[1] != w[1]]; val = [i for i, n in enumerate(name) if n[1] == w[1] and n[0] not in (w[0], "knight", "turn")]
    if not oth or not val: continue
    e = Counter(ent[i] for i in oth).most_common(1)[0][0]; k = Counter(va.SYMBOLS.index(sym[i]) for i in val).most_common(1)[0][0]
    res[kinds(w), "swap by name, plain"].append(score(x, y, code(e, k).expand(32, -1))[1].float().mean().item())
    turned = Counter(H[i] for i in oth if ent[i] == e).most_common(1)[0][0] == "opposite"
    k2 = k if kinds(w) == "colour" else va.SYMBOLS.index(("side" if w[1] in va.SIDE else "corner", opp[w[1]] if turned else w[1]))
    res[kinds(w), "swap by name, the act code's own way round"].append(score(x, y, code(e, k2).expand(32, -1))[1].float().mean().item())
held = [parse(n) for n in json.load(open(f"../data/acts_s{seed}/tests.json"))["held"]["what"]]
E = sorted(set(ent)); allc = torch.stack([code(e, k) for e in E for k in range(va.K)])
for w in held:
    if w[1] is None or w[0] == "knight": continue
    x, y = ask(w, 9, False); qx, qy = ask(w, 64); n = len(allc)
    l, _ = score(x.repeat_interleave(n, 0), y.repeat_interleave(n, 0), allc.repeat(9, 1)); l = l.view(9, n)
    for d in range(3): res[kinds(w), "find, held out (seen in views only)"].append(score(qx, qy, allc[l[3*d:3*d+3].sum(0).argmin()].expand(64, -1))[1].float().mean().item())
for k, v in sorted(res.items()): print(k, round(100 * st.mean(v), 1), "n", len(v), "| under 50%:", sum(a < .5 for a in v))
