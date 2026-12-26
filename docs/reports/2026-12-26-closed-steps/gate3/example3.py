"""example3.py   (processor)  a small practised task as the loader draws it, to look at"""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); os.environ["SMOKE"] = "cpu"; sys.argv = ["gate3.py", "few", "1", "3000"]; __file__ = H + "/gate3.py"; t = open(__file__).read(); exec(compile(t[:t.rindex('if __name__ == "__main__":')], __file__, "exec"))
PRACTICE = 8; r = random.Random(11); L = []
while len(L) < 12000: L += practised(r); r.random()
L = [g for g in L if all(min(x.shape) > 3 for x, _, _ in g) and g.deed != "erase"]; L.sort(key=lambda g: sum(x.size for x, _, _ in g))
for g in L[:14]:
    print(f"\n{g.choice} | {g.deed} | shown {g.k}, asked {len(g) - g.k} | training task {g.task}")
    for i, (x, y, w) in enumerate(g):
        print("  shown" if i < g.k else "  asked"); [print("   ", *("." if c == np.bincount(x.ravel()).argmax() else c for c in a), "  ", *("#" if c else "." for c in m_), "  ", *("." if c == np.bincount(x.ravel()).argmax() else c for c in b)) for a, m_, b in zip(x, w, y)]
