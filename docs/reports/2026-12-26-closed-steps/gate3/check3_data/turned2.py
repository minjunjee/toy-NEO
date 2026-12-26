import pickle, collections, torch; from check import *; from multiprocessing import Pool
L = lambda f: pickle.load(open(f"{A}/out/{f}.pkl", "rb"))
def same(p, q): return type(p) == type(q) and (p.keys() == q.keys() and all(same(p[k], q[k]) for k in p if k != "word") if isinstance(p, dict) else torch.equal(p, q) if torch.is_tensor(p) else p == q)
if __name__ == "__main__":
    W = pickle.load(open(G3 + "/practice.pkl", "rb"))["words"]; (a, n), (b, _) = L("turned"), L("gate3_1101_p8"); print("everything but the word unchanged:", sum(same(p, q) for p, q in zip(a, b)), "of", len(a))
    J = [raw(x, i, k[i - 16]) for x, k in zip(a, n) for i in range(16, 24)]
    with Pool(8) as w: R = w.map(judge, J)
    now, old = [W[j["word"]].split("|")[-1] == r["turned"] for j, r in zip(J, R) if r["word"] in SIDE], [r["word"] == r["turned"] for r in R if r["word"] in SIDE]; print("noted word is the word as shown:", sum(now), "of", len(now), "| without the repair", sum(old), "| the other words", all(W[j["word"]].split("|")[-1] == r["turned"] for j, r in zip(J, R) if r["word"] not in SIDE))
