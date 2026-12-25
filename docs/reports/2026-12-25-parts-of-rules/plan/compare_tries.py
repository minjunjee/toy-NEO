"""List against the two one-go forms, all with the same chance to try readings on the shown pairs: paired by question, interval over rules. compare_tries.py"""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); L = {**json.load(open(H + "/../attack_run/out/free_never.json")), **json.load(open(H + "/../attack_run/out/free_newact.json"))}; O = json.load(open(H + "/out/try_one.json")); T = json.load(open(H + "/out/try_told.json"))
rng = np.random.default_rng(0)
def gap(a, b, rules):
    d = np.array([x - y for x, y in zip(a, b)], float); names = sorted(set(rules)); by = [d[[r == n for r in rules]] for n in names]; got = []
    for _ in range(4000): i = rng.integers(len(by), size=len(by)); v = np.concatenate([by[k] for k in i]); got.append(v.mean())
    return f"{100 * d.mean():+.1f} [{100 * np.quantile(got, .025):.1f}, {100 * np.quantile(got, .975):.1f}]"
for g in ("pairing never met", "new act"):
    rules = [tuple(r["rule"]) for r in L[g]]; assert rules == [tuple(r["rule"]) for r in O[g]] == [tuple(r["rule"]) for r in T[g]]; k = lambda R, n="kept": [r["ok"][n] for r in R[g]]  # noqa: E731
    print(g, "questions", len(rules), "rules", len(set(rules)), "| kept reading right: list", sum(k(L)), "one piece", sum(k(O)), "told control", sum(k(T)), "| one piece - list", gap(k(O), k(L), rules), "| told - list", gap(k(T), k(L), rules), "| all three pairs reproduced: list", sum(k(L, "sure")), "of which right", sum(k(L, "sure_right")), "one piece", sum(k(O, "sure")), sum(k(O, "sure_right")), "told", sum(k(T, "sure")), sum(k(T, "sure_right")))
    print("   either form reproduces all three:", sum(a["ok"]["sure"] or b["ok"]["sure"] for a, b in zip(L[g], O[g])), "right by one of them", sum(a["ok"]["kept"] or b["ok"]["kept"] for a, b in zip(L[g], O[g])))
