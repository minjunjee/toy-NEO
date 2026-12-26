"""test_exact.py      processor, seconds: marks/verdict.py on every result that can come out (n of 260 squares, n of 402 tasks), against exact fractions; the scores beside MANY's real one; and that the looks are read unrounded from their .answers.json."""
import json, sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]; sys.dont_write_bytecode = True; sys.path.insert(0, str(H / "marks")); import verdict as V
s = lambda n, d: 100 * float(np.mean([1.0] * n + [0.0] * (d - n)))  # noqa: E731      as verdict.exact makes them
S260, S402 = [s(n, 260) for n in range(261)], [s(n, 402) for n in range(403)]; one = {"donor's code there": 0, "wrong part there": 0, "squares with own code right": 0}
def share(a, b): x = {"moved, all squares": S260[a], "wrong part": S260[b], "nothing moved": 0, "squares": 260, "marks alone": one, "over marks drawn by us": one}; return V.sharing({"which": x, "do": x})[0]
def share_(a, b): a, b = F(100 * a, 260), F(100 * b, 260); return "NOT SHARED" if a <= 5 else "SHARED, CLEARLY" if a >= 25 and a - b >= 15 else "SHARED" if a >= 10 and a - b >= 5 else "BETWEEN"
def e220(o, n): return V.epoch_220({"over the rule's marks": S402[o], "nothing marked": S402[n], "twin itself left alone": 100.0}, 1.0)[0]
def e250(m, o): return V.epoch_250({"marks right": S402[m], "marks right, first code of other tasks": 100 * o / 1206})[0]
def e250_(m, o): m, o = F(100 * m, 402), F(100 * o, 1206); return "STOP" if m < 31 or m < F(3, 2) * o else "GO ON" if m >= 40 and m >= 2 * o else "BETWEEN"
bad = {"sharing": [(a, b) for a in range(261) for b in range(261) if share(a, b) != share_(a, b)], "220": [(o, n) for o in range(403) for n in range(o + 1) if e220(o, n) != ("GO ON" if o and 3 * n <= o else "STOP")], "250": [(m, o) for m in range(403) for o in range(1207) if e250(m, o) != e250_(m, o)]}
print("results that get another word than the exact fractions give:", {k: len(v) for k, v in bad.items()}); assert not any(bad.values()), {k: v[:5] for k, v in bad.items()}
many = V.score(V.submission(V.MANY, "final", V.WORK)); print("MANY's score as it stands in its file:", repr(many))
if abs(many - 61.75) < 1e-6:
    for mine, want in ((65.25, "UP"), (65.24, "LEVEL"), (58.25, "DOWN"), (58.26, "LEVEL")): assert V.score_word(mine, many) == want, mine
    print("65.25 is UP, 65.24 LEVEL, 58.26 LEVEL, 58.25 DOWN")
for ratio, want in ((1.05, "GO ON"), (1.051, "STOP")):
    m = {e: 0.034 for e in range(200, 331)}; assert V.early({e: v * ratio for e, v in m.items()}, m)[0] == want
assert V.early({202: 0.034}, m)[0] == "OPEN" and V.early({202: 0.040}, m)[0] == "STOP" and V.early({}, m)[1] == []
f = H / "marks/out/look-gate_half_3000.json"; k = json.loads(f.read_text()); old = json.dumps(k); k = V.exact(k, f)
for n in V.LIMITED: assert abs(k["held"][n] - json.loads(old)["held"][n]) <= 0.05 + 1e-9, n
for p in ("which", "do"):
    for n in ("moved, all squares", "wrong part"): assert abs(k["exchange"][p][n] - json.loads(old)["exchange"][p][n]) <= 0.05 + 1e-9, (p, n)
print("the gate's look unrounded:", {n: round(k["held"][n], 4) for n in V.LIMITED}, {p: round(k["exchange"][p]["moved, all squares"], 4) for p in ("which", "do")}); print("all passed")
