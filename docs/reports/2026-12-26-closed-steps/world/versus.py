"""Arm E against arm A on the rules whose "which" got a code of its own in E, and on the others (out/<E>_where.json is needed).   python -B versus.py <run E> <run A>"""
import json, sys, torch, measure
from diag import open_run
torch.set_num_threads(8); D = measure.load("cpu"); ok = {}
for n in sys.argv[1:3]: M, _ = open_run(n, "cpu"); ok[n] = measure.rules_mark(M, D)[2]
w = json.load(open(f"{measure.HERE}/out/{sys.argv[1]}_where.json"))["which"]; has = torch.tensor([w[k][1] >= 90 for k in D["R"]["which"]])
p = D["which"] >= 0; good = p & has[D["which"].clamp(min=0)]
for tag, q in (("trained, own code", good & ~D["held"]), ("trained, no own code", p & ~good & ~D["held"]), ("never met, own code", good & D["held"]), ("never met, no own code", p & ~good & D["held"])):
    print(tag, "rules", len(D["rule"][q].unique()), {n: round(100 * v[q].float().mean().item(), 1) for n, v in ok.items()})
