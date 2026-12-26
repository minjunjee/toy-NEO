"""exam_same.py <gate2 | gate3> <out>   The exam's own batches (no training): held real tasks, held of data.pkl, hand-made tasks. Which fields, which tokens."""
import sys, os, pickle, hashlib
WHO, OUT = sys.argv[1], sys.argv[2]; HERE_ = os.path.dirname(os.path.abspath(__file__)); os.environ.update(TAKE="right", FIRST="1000", MIX="1", PRACTICE="8", TELL="1", WEIGHT=".1", CUDA_VISIBLE_DEVICES=""); f_ = os.path.abspath(HERE_ + f"/../{WHO}/{WHO}.py"); sys.argv = [f_, "few", "1", "3000"]; __file__ = f_; t_ = open(f_).read(); exec(compile(t_[:t_.rindex('if __name__ == "__main__":')], f_, "exec"))
keys = sorted(Q["tasks"], key=str)[:400]; r = random.Random(5); H = []
for T, sh, paste in ((HELD, 3, False), (D["held"][:200], 3, True), ([Q["tasks"][k] for k in keys], 4, False)):
    for i in range(0, len(T), 40): H.append(pickle.dumps(batch(T[i:i + 40], r, False, paste, shown=sh, guess=False)))
pickle.dump(H, open(OUT, "wb")); b = pickle.loads(H[0]); print(WHO, sorted(b), len(H), "batches", hashlib.md5(b"".join(H)).hexdigest())
if WHO == "gate3":
    known, new = exam_tasks(); from choices import same_task; ex = {same_task(a) for v in E3["pictures"].values() for a in v}; print("known tasks", len(known), "with a held word", sum(k[0] in LONE for k in known), "with a held deed", sum(P3["not_with"][k[0]] == k[2] for k in known), "on a new picture", sum(same_task(p[0]) in ex for k in known for p in k[3]), "| new", len(new)); b = batch([k[3] for k in new[:40]], r, False, False, shown=3, guess=False); print("new parts, fields", sorted(b))
