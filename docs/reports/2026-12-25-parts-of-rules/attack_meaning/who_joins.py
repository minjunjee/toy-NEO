"""The 46 of 250 joined rules never met that the list gets right: are they the ones whose act only paints the marked cells in one colour?"""
import sys
MODEL = sys.argv[1]; sys.argv = ["meaning.py", MODEL, "/dev/null", "none"]
import os; A_ = os.path.dirname(os.path.abspath(__file__)); exec(open(A_ + "/meaning.py").read().split('if "fixed" in TESTS')[0].replace("os.path.abspath(__file__)", "A_ + '/meaning.py'"))
rows = {}
for k, v in by.items():
    for r in v: rows[k, r[5]] = r
E0 = ask
def ask(form, demos, r, see, **about): return dict(E0(form, demos, r, see, **about), r=r)
qs = [q for q in exam(250, "list") if q["name"] in ("choice", "act") and q["group"] in ("practised", "pairing never met", "new act")]; answer(qs); it = collections.defaultdict(dict); [it[q["item"]].__setitem__(q["name"], q) for q in qs]
def paints(r):
    x, w, y = r[2:5]
    if len(x) != len(y) or len(x[0]) != len(y[0]): return False
    ch = [(q, b) for a, c, d in zip(x, w, y) for p, q, b in zip(a, c, d) if p != b]; return bool(ch) and all(q != -1 for q, _ in ch) and len({b for _, b in ch}) == 1
for g in ("practised", "pairing never met", "new act"):
    I = [v for (h, _), v in it.items() if h == g]; both = lambda v: v["choice"]["ok"] and v["act"]["ok"]  # noqa: E731
    P1, P0 = [v for v in I if paints(v["choice"]["r"])], [v for v in I if not paints(v["choice"]["r"])]
    print(g, "questions", len(I), "both steps right", sum(map(both, I)), "| the act only paints marked cells in one colour:", len(P1), "right", sum(map(both, P1)), "act step", sum(v["act"]["ok"] for v in P1), "| any other act:", len(P0), "right", sum(map(both, P0)), "act step", sum(v["act"]["ok"] for v in P0), "| product of the two steps' rates", round(100 * np.mean([v["choice"]["ok"] for v in I]) * np.mean([v["act"]["ok"] for v in I]), 1), "measured", round(100 * np.mean([both(v) for v in I]), 1))
