import json,sys
r=json.load(open(sys.argv[1])); r=r.get("after",r); g=["practised","pairing never met","new act","new choice"]; print(" "*66,g)
for n in r[g[0]]:
    if n.startswith("where") or n.startswith("same") or n=="rules": continue
    print(f"{n[:80]:80}", *[f"{a:4d}/{b:<4d}{100*a/b:5.1f}" for a,b in (r[x][n] for x in g)])
