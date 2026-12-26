"""the texts that are carried out in the end, against the first gate's"""
import sys, os, difflib; H = os.path.dirname(os.path.abspath(__file__)); os.environ["SMOKE"] = "cpu"
t = open(H + "/gate2.py").read(); t = t[:t.rindex('if __name__ == "__main__":')]
class Stop(Exception): pass
# gate.py after put, caught by compile
seen = {}; import builtins; real = builtins.compile
def mine(x, name, *a, **k):
    if isinstance(x, str): seen.setdefault(os.path.basename(str(name)) + str(len(seen)), x)
    return real(x, name, *a, **k)
sys.argv = ["gate2.py", "colour", "1", "3000"]; __file__ = H + "/gate2.py"; code = real(t, __file__, "exec"); builtins.compile = mine; exec(code); builtins.compile = real
new_src = src
g = dict(__name__="g"); F1 = os.path.abspath(H + "/../../final/arc"); t1 = open(F1 + "/gate.py").read(); t1 = t1[:t1.rindex('if __name__ == "__main__":')]; sys.argv = ["gate.py", "half", "1", "3000"]; g["__file__"] = F1 + "/gate.py"; exec(real(t1, g["__file__"], "exec"), g)
open("old_trial.txt", "w").write(g["src"]); open("new_trial.txt", "w").write(new_src); open("old_gate.txt", "w").write(t1); print({k: len(v) for k, v in seen.items()})
G2 = [v for k, v in seen.items() if "def foreign" in v and "K_" not in v][0]; open("new_gate.txt", "w").write(G2)
for a, b, n in ((g["src"], new_src, "trial"), (t1, G2, "gate")):
    print("=====", n)
    for l in difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0): print(l)
same = [k for k in ("ARM", "SMOKE", "TASKS", "ASK", "MIN", "DEV", "K") if g[k] != globals()[k]]; print("names whose value differs from the first gate's after loading:", {k: (g[k], globals()[k]) for k in same})
