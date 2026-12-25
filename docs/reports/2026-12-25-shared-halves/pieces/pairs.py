"""pairs.py    mark 4: rules of a choice and an act on the pairs whose two pieces a model practised"""
import collections, json, os, pickle
M = json.load(open("out/match.json")); st = {i: {c for v, k, z, *_ in M[s][i] if v >= .995 for c in z if c != "-"} for s in M for i in M[s]}; who = {"A": "A", "A2": "A", "B": "B", "B2": "B", "C": "C", "long100": "C", "mix": "A", "start": None}
import numpy as np
e = np.load("../../shared_halves/made/exam.npz"); met = e["joined"]; cc, cb = e["choice_class"], e["act_class"]; L = {"A": ("A_choice", "A_act"), "B": ("B_choice", "B_act"), "C": ("C_choice", "C_act")}
MC = {k: {(int(cc[c]), int(cb[b])) for c, b in np.argwhere(met & e[x][:, None] & e[y][None])} for k, (x, y) in L.items()}
lib = {(s, i): {k for v, k, *_ in M[s][i] if v >= .995} for s in M for i in M[s]}
def was_met(k, c, b): return any((int(cc[x]), int(cb[y])) in MC[k] for x in lib["choice", c] for y in lib["act", b])
for n, w in who.items():
    f = f"out/{n}.ask.json"
    if not os.path.exists(f) or "rules" not in json.load(open(f))["rows"]: continue
    rows = json.load(open(f))["rows"]["rules"]
    for lab, sel in (("exam pairs, both practised", lambda r: r["exam"] and (w is None or w in st[r["pair"][0]] and w in st[r["pair"][1]])), ("all pairs, both practised", lambda r: w is None or w in st[r["pair"][0]] and w in st[r["pair"][1]]), ("all pairs, both practised, never joined in its practice", lambda r: w and w in st[r["pair"][0]] and w in st[r["pair"][1]] and not was_met(w, *r["pair"]))):
        v = [r for r in rows if sel(r)]
        if v: print(n, "|", lab, "| questions", len(v), "pairs", len({tuple(r["pair"]) for r in v}), "|", {k: round(100 * sum(bool(r[k]) for r in v if k in r) / max(1, sum(k in r for r in v)), 1) for k in dict.fromkeys(k for r in rows for k in r) if k not in ("pair", "told", "exam", "marks_read_between") and not k.startswith("search")} | {k: round(100 * sum(r[k][2] for r in v if k in r) / max(1, sum(k in r for r in v)), 1) for k in dict.fromkeys(k for r in rows for k in r) if k.startswith("search")}, "marks read between", round(100 * sum(r["marks_read_between"] for r in v) / 3 / len(v), 1))
