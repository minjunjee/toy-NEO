"""match.py   (a) which half of the finished trials (277 choices, 117 acts) does each piece of the plan do? On new pictures: share of the pictures where one of the two says something on which both say the same,
and the share where both say something. Sets: A practised by arm A (shared by two or more tasks), C practised by arm C and by the long run, B by arm B; - in the library but practised by nobody. -> out/match.json"""
import collections, json, pickle, re
import pieces as P
from pieces import S
T = pickle.load(open("out/table.pkl", "rb")); J = json.load(open(S + "/shared_halves/made/arms.json")); LIB = J["parts"]
import numpy as np
e = np.load(S + "/shared_halves/made/exam.npz"); inC = {"choice": e["C_choice"], "act": e["C_act"]}
def sets(side, k): return "A" * (k in J["A"][side]) + "B" * (k in J["B"][side]) + ("C" if inC[side][k] else "") or "-"
out = {"choice": {}, "act": {}}
def compare(a, rows):
    """a: list of answers of the piece; rows: {library half: list of answers}"""
    res = []
    for k, b in rows.items():
        one = [(p, q) for p, q in zip(a, b) if p is not None or q is not None]; both = [(p, q) for p, q in one if p is not None and q is not None]
        if len(one) < 15: continue
        res.append((sum(p == q for p, q in one) / len(one), sum(p == q for p, q in both) / max(1, len(both)), len(both) / len(one), len(one), k))
    return sorted(res, reverse=True)
for i, q in enumerate(P.C):
    a = [r["of"][i] for r in T]; best = compare(a, {k: [r["lib"][k] for r in T] for k in range(len(LIB["choice"]))})[:4]
    # where a tie leaves the piece open the library half says something anyway: compare where the piece is settled only
    at = [r for r in T if r["of"][i] is not None]; sett = sorted(((sum(r["lib"][k] == r["of"][i] for r in at) / len(at), k) for k in range(len(LIB["choice"]))), reverse=True)[:4]
    print(q["id"], "|", q["name"], "| settled on", len(at), "of", len(T)); out["choice"][q["id"]] = []
    for s, k in sett: print("     ", round(s, 3), sets("choice", k), k, "tasks", len(LIB["choice"][k]["tasks"]), LIB["choice"][k]["text"].strip().replace("\n", " ; ")[:120]); out["choice"][q["id"]].append([round(s, 3), k, sets("choice", k)])
G = [(r, w, v) for r in T for w, v in r["after"].items()]
for id_ in dict.fromkeys(q["id"] for q in P.A):
    vs = [b for b, q in enumerate(P.A) if q["id"] == id_]; res = []
    for b in vs:
        at = [(v[0][b], v[1]) for _, _, v in G if v[0][b] is not None]
        if len(at) < 15: continue
        for k in range(len(LIB["act"])): res.append((sum(l[k] == y for y, l in at) / len(at), k, P.A[b]["told"], len(at)))
    res.sort(reverse=True, key=lambda z: z[0]); seen = []; print(id_, "|", P.A[vs[0]]["name"], "| settled on", [sum(v[0][b] is not None for _, _, v in G) for b in vs][:3], "of", len(G)); out["act"][id_] = []
    for s, k, told, n in res:
        if k in seen: continue
        seen.append(k); print("     ", round(s, 3), sets("act", k), k, "told", told, "tasks", len(LIB["act"][k]["tasks"]), LIB["act"][k]["text"].strip().replace("\n", " ; ")[:140]); out["act"][id_].append([round(s, 3), k, sets("act", k), told])
        if len(seen) == (6 if id_ in P.TOLD else 4): break
json.dump(out, open("out/match.json", "w"), indent=1)
