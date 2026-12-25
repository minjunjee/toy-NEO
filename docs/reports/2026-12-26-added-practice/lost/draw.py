from core import *
from PIL import Image, ImageDraw
C = ["#000000","#0074D9","#FF4136","#2ECC40","#FFDC00","#AAAAAA","#F012BE","#FF851B","#7FDBFF","#870C25"]
def pic(g, px=150):
    h, w = shape(g); s = max(3, px // max(h, w)); im = Image.new("RGB", (w * s + 1, h * s + 1), "#555555"); d = ImageDraw.Draw(im)
    for r in range(h):
        for c in range(w): d.rectangle([c * s + 1, r * s + 1, c * s + s - 1, r * s + s - 1], fill=C[g[r][c]])
    return im
def sheet(ts, name, runs=("plain", "replaced", "added")):
    A = {k: answers(BEST[k]) for k in runs}; rows = []
    for t in ts:
        e = EV[t]; i = 0; cells = [(t + " in", e["train"][0]["input"]), ("out", e["train"][0]["output"]), ("in 2", e["train"][1]["input"]), ("out 2", e["train"][1]["output"]), ("question", e["test"][i]), ("right", e["out"][i])]
        for k in runs:
            w = [c for c in A[k][t, i] if not c[1]][:1]; y = sum(c[0] for c in A[k][t, i] if c[1])
            if w: cells.append((f"{k}: right {y}, wrong {w[0][0]}", w[0][3]))
        rows.append(cells)
    W = 170 * 9 + 10; im = Image.new("RGB", (W, 180 * len(rows)), "white"); d = ImageDraw.Draw(im)
    for r, cells in enumerate(rows):
        for c, (n, g) in enumerate(cells): im.paste(pic(g), (c * 170 + 5, r * 180 + 18)); d.text((c * 170 + 5, r * 180 + 3), n, fill="black")
    im.save(HERE / name)
if __name__ == "__main__":
    L = json.load(open(HERE / "lost.json")); sheet(L["lost"][:5], "lost1.png"); sheet(L["lost"][5:], "lost2.png"); sheet(L["won"], "won.png")
