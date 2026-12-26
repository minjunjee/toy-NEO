"""real ARC training tasks on paper: what the fixed rule marks, whether a twin finds room, what two closed steps could say"""
import sys, os, json, random, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../arc"); from rule import changed, things; from paste import edited
R = "/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training/"
show = lambda v, m=False: ["".join("." if c == 0 else ("#" if m else str(int(c))) for c in w) for w in v]  # noqa: E731
for t in sys.argv[1:]:
    T = json.load(open(R + t + ".json"))["train"]; print("==", t)
    for n, p in enumerate(T):
        x, y = np.array(p["input"]), np.array(p["output"]); m = changed(x, y)
        if m is None: print("  pair", n, x.shape, "->", y.shape, "size changes"); continue
        b = np.bincount(x.ravel(), minlength=10).argmax(); lab, k = things(x, b); mk = len(np.unique(lab[m])) if m.any() else 0; tw = sum(edited(x, y, m, x, random.Random(i), 1., 0.)[2].any() for i in range(10))
        print(f"  pair {n} {x.shape} things {k} marked {mk} cells changed {(x != y).sum()} twin fits {tw}/10")
        if n == 0 and x.shape[1] <= 16:
            for q in zip(show(x), show(m, True), show(y)): print("    ", "  ".join(q))
