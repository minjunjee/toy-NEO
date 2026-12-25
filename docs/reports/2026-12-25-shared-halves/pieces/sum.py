"""sum.py    the plan's marks 1 to 3 for each piece, from the models that practised it"""
import json, os
import numpy as np
S = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad"
M = json.load(open("out/match.json")); PL = json.load(open(S + "/new_tasks_tree/docs/reports/neo-on-arc/shared-pieces-practice.json")); R = {n: json.load(open(f"out/{n}.ask.json"))["rows"] for n in ("start", "A", "A2", "B", "B2", "C", "long100", "mix") if os.path.exists(f"out/{n}.ask.json") and "pieces at 80% or more, of 24" in json.load(open(f"out/{n}.ask.json"))["rows"]}
who = {"A": "A", "A2": "A", "B": "B", "B2": "B", "C": "C", "long100": "C", "mix": "A"}; tot = {}
for s in ("choice", "act"):
    print(s, "| practised by | per model: alone %, (with another piece's examples %), one fixed program %")
    for q in PL[s + "s"]:
        st = "".join(sorted({c for v, k, z, *_ in M[s][q["id"]] if v >= .995 for c in z if c != "-"})); line = f"{q['id']:12s}{q['name'][:44]:45s}{st:4s}"
        for n, r in R.items():
            a, b, m = r[f"{s} alone, each piece [right, right with another piece's examples, asked]"][q["id"]]; f = r["pieces at 80% or more, of 24"][1][q["id"]]; mine = n in who and who[n] in st; line += f"| {n}{'*' if mine else ' '} {100*a/m:3.0f} ({100*b/m:2.0f}) {100*f:3.0f} "
            if mine: tot.setdefault((n, s), []).append((a / m, b / m, f))
        print(line)
for (n, s), v in tot.items(): print(n, s, "pieces it practised", len(v), "alone", round(100 * np.mean([x[0] for x in v]), 1), "other examples", round(100 * np.mean([x[1] for x in v]), 1), "fixed program at 80% or more", sum(x[2] >= .8 for x in v), "mean", round(100 * np.mean([x[2] for x in v]), 1))
