import json, sys, collections; sys.dont_write_bytecode = True
import own_ops as O
rs = json.load(open("out/new.looked.json")); k = int(sys.argv[1]); many = int(sys.argv[2]); bad = [r for r in rs if r["kind"] == k and not r["right"]]; print(len(bad), "of", sum(r["kind"] == k for r in rs))
bad.sort(key=lambda r: r["cells"]); why = collections.Counter()
for i, r in enumerate(bad):
    g = [json.loads(a) for a in r["grids"]]
    for x, y in zip(g[::2], g[1::2]):
        z = O.made(k, x, []); v = list(z.values())
        if y not in v:
            why["undefined for me" if not z else "I call it open" if v[0] is None else "another grid"] += 1
            if i < many: print("bg", O.bg_of(x)); [print("  ", *("".join(map(str, q[j])) if j < len(q) else "" for q in ((x, y, v[0]) if v and v[0] else (x, y))), sep="   ") for j in range(max(len(x), len(y)))]
print(why)
