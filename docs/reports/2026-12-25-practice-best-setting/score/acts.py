"""families.json made fit for a search, from its tables on the probe grids alone. A family is judged on the probes that hold its colours: outside of them its programs were never practised and make things up.
Dropped: families of one or two ways whose program does something else in some turn (faults, most of them turns of the four kinds that share their codes), and an act with colours that only one program shows; of two families that are each other with 1 and 2 exchanged, the second.
Joined: families that write the same on three quarters of the probes that one of them changes. "either": both orders of its two colours are the same act. "over", "leaves", for an act that paints: the sorts of cells it paints over and the sorts it leaves some of as they are; a cell is of the act's colour A or B, else of the
background G (the commonest colour), else O. "sizes": the ways it changes
height and width, (-1, 0, 1) each, or the one ratio if it is always the same; "keeps counts": it leaves the numbers of cells of the colours as they are, whatever the colours. Writes out/acts.json"""
import collections, json
from pathlib import Path
OUT = Path(__file__).resolve().parent / "out"; d = json.loads((OUT / "families.json").read_text()); G = d["grids"]; turns = {int(k): sum(c is None for _, c in v) for k, v in json.loads((OUT / "free.json").read_text()).items()}
cs = lambda g: {c for r in g for c in r}; size = lambda g: (len(g), len(g[0])); on = lambda own: [x for x, g in enumerate(G) if set(range(1, own + 1)) <= cs(g)]  # noqa: E731
F = [f for f in d["families"] if f["same"] >= 3 or turns[f["ways"][0][0]] == 7 and (f["same"] == 2 or not f["own"])]; print(len(d["families"]), "families,", len(F), "of them steady")
did = lambda f: {x for x in on(f["own"]) if f["table"][x] and f["table"][x] != G[x]}  # noqa: E731
alike = lambda a, b: a["own"] == b["own"] and len(u := did(a) | did(b)) >= 3 and sum(a["table"][x] == b["table"][x] for x in u) >= .75 * len(u)  # noqa: E731
out = []
for f in F:
    same = next((g for g in out if alike(f, g)), None)
    if same: same["ways"] += f["ways"]; same["same"] += f["same"]; continue
    if f["own"] == 2 and any({(k, t, *o[::-1]) for k, t, o in f["ways"]} & {(k, t, *o) for k, t, o in g["ways"]} and g["same"] >= f["same"] for g in out if g["own"] == 2 and not {(k, t, *o[::-1]) for k, t, o in g["ways"]} & {(k, t, *o) for k, t, o in g["ways"]}): continue
    out.append(f)
for f in out:
    ch = [(G[x], f["table"][x]) for x in did(f)]; to = collections.Counter(z[a][c] for g, z in ch if size(g) == size(z) for a in range(len(g)) for c in range(len(g[0])) if g[a][c] != z[a][c]); s = sum(size(g) == size(z) for g, z in ch) / max(len(ch), 1); top = to.most_common(1)
    f["shape"] = "same" if s > .9 else "other" if s < .1 else "both"; f["paints"] = top[0][0] - 1 if s > .9 and top[0][1] >= .9 * sum(to.values()) and top[0][0] in (1, 2)[:f["own"]] else None
    if f["paints"] is not None:
        sort = lambda c, g: "AB"[c - 1] if c in (1, 2)[:f["own"]] else "G" if c == collections.Counter(x for r in g for x in r).most_common(1)[0][0] else "O"; hit, all_ = collections.Counter(), collections.Counter()  # noqa: E731, B023
        for g, z in ch:
            what = {c: sort(c, g) for c in cs(g)}
            for x, y in ((x, y) for r, s in zip(g, z) for x, y in zip(r, s) if x != f["paints"] + 1): all_[what[x]] += 1; hit[what[x]] += x != y
        f["over"], f["leaves"] = sorted(k for k in hit if hit[k] >= .03 * sum(hit.values())), sorted(k for k in all_ if hit[k] <= .97 * all_[k])
    many = lambda g: sorted(collections.Counter(x for r in g for x in r).values()); f["keeps counts"] = sum(many(g) == many(z) for g, z in ch) >= .95 * len(ch); step = collections.Counter(tuple((a < b) - (a > b) for a, b in zip(size(g), size(z))) for g, z in ch); ratio = {tuple(b / a for a, b in zip(size(g), size(z))) for g, z in ch}  # noqa: E731
    f["sizes"] = [k for k, v in step.items() if v >= .05 * len(ch)]; f["ratio"] = list(ratio)[0] if len(ratio) == 1 else None
    f["either"] = f["own"] == 2 and bool({(k, *o[::-1]) for k, _, o in f["ways"]} & {(k, *o) for k, _, o in f["ways"]}); f["probes"] = len(ch); f["ways"] = f["ways"][:16]
N = json.loads((OUT / "names.json").read_text()); names = {json.dumps(f["table"]): N[str(i)] for i, f in enumerate(d["families"])}
for i, f in enumerate(out): print(i, "own", f["own"], "same", f["same"], f["shape"], "paints", f["paints"], "either" if f["either"] else "", *(("over", *f["over"], "leaves", *f["leaves"]) if "over" in f else ()), "keeps counts" if f["keeps counts"] else "", f["ratio"] or f["sizes"], f["probes"], "| for the reader:", *names[json.dumps(f["table"])])
(OUT / "acts.json").write_text(json.dumps({"families": out, "unclean": d["unclean"]}))
