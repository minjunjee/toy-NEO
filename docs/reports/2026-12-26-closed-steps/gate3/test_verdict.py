"""test_verdict.py   (processor)  planted numbers through the two new limits, and through gate 2's; the comparison file is planted too and removed"""
import sys, os, json; H = os.path.dirname(os.path.abspath(__file__)); os.environ["SMOKE"] = "cpu"; sys.argv = ["gate3.py", "few", "1", "3000"]; __file__ = H + "/gate3.py"; t = open(__file__).read(); exec(compile(t[:t.rindex('if __name__ == "__main__":')], __file__, "exec"))
def planted(a, z, l, c, two="GO", words=10):
    q = lambda v: {"pairs": 9, "same first code": v}  # noqa: E731
    return {"third": {"(b) held real tasks": {"tasks that no colour names": {"a common practised word": q(a), "only a common held word": q(l), "nothing in common": q(z)}, "each word: planted": {**{f"w{i}": [9, 9, 0, 10.0, 3.3] for i in range(words)}, **{f"v{i}": [9, 9, 0, 10.0, 3.4] for i in range(19 - words)}, "a colour": [9, 9, 0, 90.0, 0.0], "held": [9, 9, 0]}}, "(c) one fixed first code a practised word, new pictures": {"right in one of the word's forms, mean": c}}, "limits": {"the first gate's four": two}}
OWN3 = H + "/logs"; f = OWN3 + "/gate3_on_gate2_few_right.json"; base = lambda v: json.dump(planted(v, 1, 1, 1), open(f, "w"))  # noqa: E731
try:
    base(6.5)
    for args, want in (((15.0, 5.0, 3, 70.0), "GO"), ((14.9, 1.0, 3, 70.0), "no GO"), ((16.0, 5.4, 3, 80.0), "no GO"), ((40.0, 5.1, 3, 80.0), "no GO"), ((40.0, 5.0, 3, 69.9), "no GO"), ((40.0, 0.0, 0, 90.0), "GO"), ((40.0, 1.0, 9, 90.0, "between"), "shared where"), ((None, None, None, 90.0), "no GO"), ((40.0, 1.0, 9, 90.0, "GO", 9), "no GO"), ((40.0, 1.0, 9, 90.0, "GO", 19), "GO")): v = verdict3(planted(*args))["gate 3"]; assert v.startswith(want), (args, v); print(args, "->", v)
    base(16.0); mark = lambda v: [x[1] for k, x in v.items() if k.startswith("a second mark")]  # noqa: E731
    for a, want, second in ((19.9, "no GO", ["no"]), (20.0, "GO", ["no"]), (31.9, "GO", ["no"]), (32.0, "GO", ["yes"])): v = verdict3(planted(a, 1.0, 3, 80.0)); assert v["gate 3"].startswith(want) and mark(v) == second, (a, v); print(a, "where gate 2 has 16.0 ->", v["gate 3"], "| twice gate 2:", *second)
    os.remove(f); v = verdict3(planted(40, 1.0, 3, 80.0))["gate 3"]; assert v == "no GO"; print("no comparison file ->", v)
finally: os.path.exists(f) and os.remove(f)
print("all as wanted")
