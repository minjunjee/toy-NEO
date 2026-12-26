"""Is what make_list.sh made the same as what the package holds?"""
from places import *
import json, lzma, pickle, numpy as np
a, b = json.load(open(MADE / "cut_list.json")), json.load(open(PACK / "src/cut_list.json")); print("cut_list.json", "the same" if a == b else {k: (sorted(set(map(str, a[k])) ^ set(map(str, b[k])))) for k in b})
print("bank_practice.py", "the same" if (MADE / "bank_practice.py").read_text() == (PACK / "src/bank_practice.py").read_text() else "DIFFERENT")
a, b = np.load(MADE / "pieces.npz"), np.load(PACK / "src/pieces.npz"); print("pieces.npz", {k: "only in one of the two" if k not in a.files or k not in b.files else "the same" if a[k].shape == b[k].shape and (a[k] == b[k]).all() else f"DIFFERENT {a[k].shape} {b[k].shape}" for k in dict.fromkeys(b.files + a.files)})
if a["table"].shape == b["table"].shape: print("   marks that differ:", int((a["table"] != b["table"]).sum()), "of", a["table"].size, "| practice grids that differ:", int((a["steady"] != b["steady"]).sum()), "of", int(b["steady"].sum()))
a, b = (pickle.load(lzma.open(f)) for f in (MADE / "exam_cut.pkl.xz", PACK / "exam_cut.pkl.xz")); print("exam_cut.pkl.xz", {k: "the same" if a[k] == b[k] else "DIFFERENT" for k in b}, "| blocks of questions that differ in each exam", [sum(p != q for p, q in zip(x["Q"], y["Q"])) + abs(len(x["Q"]) - len(y["Q"])) for x, y in zip(a["exams"], b["exams"])])
# the numbers of the pieces shift when one search finds a piece more or less, so the two lists are also compared by the text of the pieces, or, where the text is another one, by what they make of the 14,044 grids
la, lb = (json.load(open(d / "cut_list.json")) for d in (MADE, PACK / "src")); a, b = np.load(MADE / "pieces.npz"), np.load(PACK / "src/pieces.npz"); text, count, other = {s: i for i, s in enumerate(b["source"])}, {}, []
part = lambda l, i: "practised" if i in l["pieces"] else "kept back" if i in l["held"] else "taken off" if i in l.get("off", ()) else "left over"
for i, s in enumerate(a["source"]):
    if (j := text.get(s)) is None:
        both = a["steady"][:, [i]] & b["steady"]; same = np.where(both.sum(0) > 50, ((a["table"][:, [i]] == b["table"]) & both).sum(0) / np.maximum(both.sum(0), 1), 0); j = int(same.argmax()) if same.max() > .97 else None
    q = (part(la, i), part(lb, j) if j is not None else "not there"); count[q] = count.get(q, 0) + 1
    if q[0] != q[1]: other.append((i, j) + q + (str(a["home"][i]),))
print("pieces, here -> in the package:", *(f"{x} -> {y} {n};" for (x, y), n in sorted(count.items()))); print(*(f"   {x}" for x in other), sep="\n")
print("the 14 kinds", "the same" if la["found"] == lb["found"] else "DIFFERENT", "| kinds kept back", "the same" if la["held kinds"] == lb["held kinds"] else "DIFFERENT")
