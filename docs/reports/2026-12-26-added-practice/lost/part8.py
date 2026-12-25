from things import *
from basekinds import G, use
from draw import pic
from PIL import Image, ImageDraw
B0 = np.load(HERE / "base.npz"); g1 = B0["g1"]; D = np.array([B0[f"d1_{k}"] for k in use])
sure = (np.sign(D) == np.sign(g1)).all(0); up = [i for i in np.argsort(-g1) if sure[i]][:12]; down = [i for i in np.argsort(g1) if sure[i]][:12]
Z = np.load(HERE / "best.npz")
for n, l in (("GAINED most in the base setting, all four kinds agree", up), ("LOST most", down)):
    print(n + " (one view, points; change in best beside it):"); [print(f"   {T[i]} {100*g1[i]:+.0f} ({' '.join(f'{100*x:+.0f}' for x in D[:, i])}) best {100*B0['b1'][i]:+.0f} | {[k for k in YES if F[T[i]][1][k]]}{' thing turned' if D1[T[i]] else ''}") for i in l]
print("all four kinds agree in sign and at least 10 points:", int((sure & (g1 >= .1)).sum()), "up,", int((sure & (g1 <= -.1)).sum()), "down")
print("sum over tasks, one view, points of the mean: up", round(100 * g1[g1 > 0].sum() / 400, 2), "down", round(100 * g1[g1 < 0].sum() / 400, 2))
def sheet(ix, name):
    im = Image.new("RGB", (175 * 6, 180 * len(ix)), "white"); d = ImageDraw.Draw(im)
    for r, i in enumerate(ix):
        e = EV[T[i]]
        for c, (n, g) in enumerate([(f"{T[i]} {100*g1[i]:+.0f}", e["train"][0]["input"]), ("", e["train"][0]["output"]), ("", e["train"][1]["input"]), ("", e["train"][1]["output"]), ("question", e["test"][0]), ("right", e["out"][0])]): im.paste(pic(g), (c * 170 + 5, r * 180 + 18)); d.text((c * 170 + 5, r * 180 + 3), n, fill="black")
    im.save(HERE / name)
sheet(up[:9], "base_up.png"); sheet(down[:9], "base_down.png")
