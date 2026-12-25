import json, random, collections, os
L, O = json.load(open("out/re_list.json")), json.load(open("out/re_one.json")); T = json.load(open("out/told.json")).get("after") if os.path.exists("out/told.json") else None
def boot(rows, n=4000):
    by = collections.defaultdict(list); [by[tuple(r)].append(v) for r, v in rows]; ks = list(by); rng = random.Random(0); s = []
    for _ in range(n):
        p = [v for k in rng.choices(ks, k=len(ks)) for v in by[k]]; s.append(100 * sum(p) / len(p))
    s.sort(); return [round(s[int(.025 * n)], 1), round(s[int(.975 * n)], 1)]
def one_pair(o): return any(o[f"between {i}"] and o[f"between choice from pair {i}"] and o[f"between act from pair {i}"] for i in range(3))
row = lambda o: o["choice"] and o["act"]  # noqa: E731
for g in ("practised", "pairing never met", "new act", "new choice"):
    l, o, t = L[g]["each"], O[g]["each"], T[g]["each"] if T else None; assert [x["rule"] for x in l] == [x["rule"] for x in o] and (not t or [x["rule"] for x in t] == [x["rule"] for x in l]); n = len(l)
    print("\n" + g, n, "rules", len({tuple(x["rule"]) for x in l}))
    S = {"list, other rules": [row(x["ok"]) for x in l], "list, own pairs (one pair right)": [one_pair(x["ok"]) for x in l], "one piece, other rules": [x["ok"]["other rules"] for x in o], "one piece, wrong choice": [x["ok"]["other rules, wrong choice"] for x in o], "one piece, own pairs": [x["ok"]["own pairs"] for x in o]}
    if t: S |= {"one go but TOLD, other rules": [x["ok"]["other rules"] for x in t], "told, wrong choice": [x["ok"]["other rules, wrong choice"] for x in t], "told, wrong act": [x["ok"]["other rules, wrong act"] for x in t], "told, own pairs": [x["ok"]["own pairs"] for x in t]}
    S["list, wrong choice program (choice step)"] = [x["ok"]["choice, wrong program"] for x in l]; S["choice step"] = [x["ok"]["choice"] for x in l]; S["act step"] = [x["ok"]["act"] for x in l]
    R = [x["rule"] for x in l]
    for k, v in S.items(): print(f"  {k:45}{sum(v):4d} {100 * sum(v) / n:5.1f}  {boot(list(zip(R, map(int, v))))}")
    d = lambda a, b: print(f"  {a} minus {b}: {100 * (sum(S[a]) - sum(S[b])) / n:+.1f} {boot([(r, int(p) - int(q)) for r, p, q in zip(R, S[a], S[b])])}")  # noqa: E731
    d("list, other rules", "one piece, other rules"); d("one piece, own pairs", "list, own pairs (one pair right)")
    if t: d("list, other rules", "one go but TOLD, other rules"); d("one go but TOLD, other rules", "one piece, other rules")
    w = [i for i, x in enumerate(l) if not x["ok"]["choice, wrong program"]]; print("  questions where the wrong choice does not give the same marks right:", len(w), "list right there", sum(S["list, other rules"][i] for i in w))
    print("  product of the two steps %.1f, both in a row %.1f" % (100 * sum(S["choice step"]) / n * sum(S["act step"]) / n, 100 * sum(S["list, other rules"]) / n))
