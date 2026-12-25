"""meaning.py   of the search's right answers: is the pair of programs it kept the rule's own pair of pieces?"""
import json, collections
for n in ("A2", "mix"):
    R = json.load(open(f"out/{n}.ask.json"))["rows"]["rules"]; K = (["general 54","general 53","general 64","general 85","general 76","general 111","general 74","general 83","general 108","general 115"],["general 2","general 4","general 5","general 14"])
    for name in ("all 24", "practised by this model"):
        k = f"search over {name}, likeliest"; v = [r for r in R if k in r and r["pair"][0] in K[0] and r["pair"][1] in K[1]]
        c = collections.Counter(((r[k][1] == r["pair"][1]), (r[k][0] == r["pair"][0]), r[k][2]) for r in v); right = [r for r in v if r[k][2]]
        print(n, name, "| questions on pairs that it practised", len(v), "right", len(right), round(100 * len(right) / len(v), 1), "| of the right ones: own pair of names", sum(r[k][:2] == r["pair"] for r in right), "act of another name", sum(r[k][1] != r["pair"][1] for r in right), "act never practised", sum(r[k][1] not in K[1] for r in right), "| of all kept: act never practised", sum(r[k][1] not in K[1] for r in v), "| own pair kept", sum(r[k][:2] == r["pair"] for r in v))
        w = collections.Counter((r["pair"][1], r[k][1]) for r in right if r[k][1] != r["pair"][1]); print("     ", w.most_common(6))
        p = collections.defaultdict(list); [p[tuple(r["pair"])].append(r[k][2]) for r in v if r["exam"]]; print("     exam pairs", {" + ".join(a): f"{sum(b)}/{len(b)}" for a, b in p.items()})
        p = collections.defaultdict(list); [p[r["pair"][0]].append(r[k][2]) for r in v]; print("     by choice", {a: f"{sum(b)}/{len(b)}" for a, b in p.items()}); 
