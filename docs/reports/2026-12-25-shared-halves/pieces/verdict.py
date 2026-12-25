"""verdict.py   marks 1 to 3 over all pieces that somebody practised: for each piece the double-length model that practised it (A2, or B2 where only B did); and how much twice the practice gave"""
import json, random, statistics as st
R = {n: json.load(open(f"out/{n}.ask.json"))["rows"] for n in ("A", "A2", "B", "B2", "C", "mix")}; q = "alone, each piece [right, right with another piece's examples, asked]"
al = lambda n, f, i: 100 * R[n][f"{f} {q}"][i][0] / R[n][f"{f} {q}"][i][2]; fx = lambda n, i: 100 * R[n]["pieces at 80% or more, of 24"][1][i]
CA, CB = "general 54,general 53,general 64,general 85,general 76,general 111,general 74,general 83,general 108,general 115".split(","), ["general 54", "general 85", "general 74", "general 87", "short 83", "short 93"]; AA, AB = ["general 2", "general 4", "general 5", "general 14"], ["general 18", "general 49", "short 15"]
def boot(v): r = random.Random(1); s = sorted(st.mean(r.choices(v, k=len(v))) for _ in range(10000)); return f"{st.mean(v):.1f} [{s[250]:.0f}, {s[9750]:.0f}] ({len(v)})"
print("mark 1", "A2", boot([al("A2", "choice", i) for i in CA]), "B2", boot([al("B2", "choice", i) for i in CB]), "| all 13, A2 first", boot([al("A2" if i in CA else "B2", "choice", i) for i in dict.fromkeys(CA + CB)]))
print("mark 2", "A2", boot([al("A2", "act", i) for i in AA]), "| A2's 4 and B2's 3", boot([al("A2", "act", i) for i in AA] + [al("B2", "act", i) for i in AB]))
f = {i: fx("A2" if i in CA + AA else "B2", i) for i in dict.fromkeys(CA + CB + AA + AB)}; b = {i: max(fx(n, i) for n, s in (("A2", CA + AA), ("B2", CB + AB)) if i in s) for i in f}
print("mark 3: at 80% or more, A2 first", sum(v >= 79.99 for v in f.values()), "better of the two", sum(v >= 79.99 for v in b.values()), "of", len(f), {i: round(v) for i, v in b.items() if v < 80})
one = ["general 85", "general 111", "general 83", "general 108", "general 115"]; rest = [i for i in CA if i not in one]
print("compare things and take one (5 of A's): A, A2, mix alone", [round(st.mean(al(n, "choice", i) for i in one), 1) for n in ("A", "A2", "mix")], "fixed", [round(st.mean(fx(n, i) for i in one), 1) for n in ("A", "A2", "mix")], "| the other 5", [round(st.mean(al(n, "choice", i) for i in rest), 1) for n in ("A", "A2", "mix")], [round(st.mean(fx(n, i) for i in rest), 1) for n in ("A", "A2", "mix")])
print("B, B2 on general 85 and short 83", [[round(al(n, "choice", i)) for n in ("B", "B2")] for i in ("general 85", "short 83")])
