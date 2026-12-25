import sys
from groups import *
ev = evaluation(); r = "neo_on_arc_base_s42"; S = stored(r)
for t in sys.argv[1:]:
    y = ev[t]["out"][0]; x = ev[t]["test"][0]; c, n = S[t, 0]; ok = sum(v for a, v, cp in c if a == y); print(t, demo_group(ev[t]["train"]), "right views", ok, "of", n)
    a, v, _ = max(c, key=lambda q: q[1]); d = collections.Counter((q, z) for s, u in zip(a, y) for q, z in zip(s, u) if q != z) if shape(a) == shape(y) else "size"
    print("  most votes", v, sorted(tests(x, a, y)) if a != y else "right", "cells said -> true", dict(d) if d != "size" else d, "colours in the input", sorted(of(x)), "true", sorted(of(y)))
