from an import *
E = (50, 100, 130, 131, 150, 200, 250, 300, 330)
print("RIGHT %, each task the same weight"); 
for r in FULL:
    for e in E:
        z = load(r, e)
        if z: print(f"{r:10} e{e:3}", "  ".join(f"{s} {100 * by_task(z['right'], s).mean():5.1f}" for s in SETS))
print("\nLESS PLAIN (seed 42) AT THE SAME EPOCH")
for r in list(FULL)[1:]:
    for e in E:
        z, p = load(r, e), load("plain", e)
        if z and p: print(f"{r:10} e{e:3}", "  ".join(f"{s} {show(by_task(z['right'], s) - by_task(p['right'], s))}" for s in SETS))
