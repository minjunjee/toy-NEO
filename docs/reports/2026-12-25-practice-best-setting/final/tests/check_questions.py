"""check_questions.py <new.json> [control.json]    Ordinary sequences against the control's; every question carried out again by own_ops.py, from its tokens alone."""
import collections, json, sys; from multiprocessing import Pool; from pathlib import Path; sys.dont_write_bytecode = True
import own_ops as O
START, LINE, SEP, END = 10, 11, 12, 13
HELD = {1: {0, 9}, 4: {2, 6}, 6: {3, 4}, 8: {5, 7}}                          # read from DESIGN.md, section 5


def grids(ids):
    out, g, row = [], [], []
    for t in ids:
        if t < 10: row.append(t); continue
        if t == START: assert not g and not row; continue
        if row: g.append(row); row = []
        if t in (SEP, END): out.append(g); g = []
    assert not row and not g; return out


def look(q):
    g = grids(q["tokens"]); pairs = list(zip(g[::2], g[1::2])); k = q["kind"]; fit = {j: O.fits(j, pairs) for j in range(32)}; r = dict(kind=k, shown=len(pairs) - 1, right=bool(fit[k]), params=[str(p) for p in sorted(fit[k], key=str)], same=len(fit[k]) > 1)
    ink = lambda j, ps: {p[-1] for p in ps} if j in (1, 2, 4, 5, 6, 7, 8, 14, 16, 17, 29) else set()  # noqa: E731
    r["held colour, whole question"] = [j for j in HELD if ink(j, fit[j]) & HELD[j]]
    single = [{j: O.fits(j, [p]) for j in range(32)} for p in pairs]; r["held colour, one pair"] = [j for s in single for j in HELD if ink(j, s[j]) & HELD[j]]
    r["held kind, whole question"] = [j for j in range(27, 32) if fit[j]]; r["held kind, asked pair"] = [j for j in range(27, 32) if single[-1][j]]; r["held kind, a shown pair"] = [j for s in single[:-1] for j in range(27, 32) if s[j]]
    # do the shown pairs leave the answer open? every operation of any practised kind that fits all the shown pairs, asked on the last grid
    x, y = pairs[-1]; other = set()
    for j in range(27):
        for p in O.fits(j, pairs[:-1]):
            z = O.made(j, x, [p[-1]] if ink(j, [p]) else [0]).get(p)
            if z is not None and z != y and z != x: other.add(j)
    r["another answer fits what is shown"] = sorted(other); r["changes"] = all(a != b for a, b in pairs); r["cells"] = sum(len(a) * len(a[0]) for a in g); r["grids"] = [json.dumps(a) for a in g]; return r


if __name__ == "__main__":
    d = json.loads(Path(sys.argv[1]).read_text()); qs = [q for q in d["added"] if "kind" in q]; shares = {q["epoch"]: q["share"] for q in d["added"] if "share" in q}
    if len(sys.argv) > 2:
        a, b = d["rows"], json.loads(Path(sys.argv[2]).read_text())["rows"]; print("ordinary sequences", len(a), len(b), "tokens", sum(r[3] for r in a), "| the same in the same place", sum(x == y for x, y in zip(a, b)))
    with Pool(24) as pool: rs = pool.map(look, qs, chunksize=50)
    n = len(rs); print("questions", n, "| made by one operation of their kind", sum(r["right"] for r in rs), "| every pair changes its grid", sum(r["changes"] for r in rs), "| pairs shown", sorted(collections.Counter(r["shown"] for r in rs).items()), "| cells at most", max(r["cells"] for r in rs))
    for k in ("held colour, whole question", "held colour, one pair", "held kind, whole question", "held kind, asked pair", "held kind, a shown pair", "another answer fits what is shown"):
        print(f"{k:36}", sum(bool(r[k]) for r in rs), "questions; of which kind, by the kind asked:", collections.Counter((r["kind"], j) for r in rs for j in set(r[k])).most_common(8))
    print("wrong, by kind", collections.Counter(r["kind"] for r in rs if not r["right"]))
    for e in shares:
        c = collections.Counter(r["kind"] for r, q in zip(rs, qs) if q["epoch"] == e); m = sum(c.values()); print("epoch", e, "chi squared of the kinds against their shares, 26 degrees", round(sum((c[k] - m * p) ** 2 / (m * p) for k, p in enumerate(shares[e])), 1), "| largest gap", max((round(c[k] / (m * p), 2), k) for k, p in enumerate(shares[e])), min((round(c[k] / (m * p), 2), k) for k, p in enumerate(shares[e])))
    print("the same question twice", n - len({json.dumps(r["grids"]) for r in rs}))
    Path(sys.argv[1]).with_suffix(".looked.json").write_text(json.dumps(rs))
