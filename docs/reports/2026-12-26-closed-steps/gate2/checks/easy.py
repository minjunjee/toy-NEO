"""processor: the easy tasks, the count in the loaders, the questions of turns"""
import sys, os, hashlib; H = os.path.dirname(os.path.abspath(__file__)); os.environ.update(SMOKE="cpu", MIX="1", FIRST="1000")
sys.argv = ["gate2.py", "colour", "1", "3000"]; __file__ = H + "/gate2.py"; t = open(__file__).read(); exec(compile(t[:t.rindex('if __name__ == "__main__":')], __file__, "exec"))
from collections import Counter; TASKS = 24
TR = D["train"]; EASY = [g for g in TR if one_colour(g)]; print("FIRST", FIRST, "MIX", MIX, "train", len(TR), "easy", len(EASY), "held of trial", len(D["held"]), "HELD", len(HELD))
def mine(g):
    """my own test, cell by cell; -> list of marked colours, others, and what else"""
    yes, no, gr, bare = Counter(), Counter(), set(), 0
    for x, y, w in g:
        cnt = [0] * 10
        for v in x.ravel().tolist(): cnt[v] += 1
        b = cnt.index(max(cnt)); gr.add(b)
        for v, k in zip(x.ravel().tolist(), w.ravel().tolist()):
            if k: yes[v] += 1; bare += v == b
            elif v != b: no[v] += 1
    return yes, no, gr, bare
A = [mine(g) for g in EASY]
print("easy tasks: marked colour is the ground of some picture", sum(bool(set(y) & gr) for y, _, gr, _ in A), "| marks lie on ground cells", sum(k > 0 for *_, k in A), "| nothing else but the ground in any picture (everything is marked)", sum(not n for _, n, *_ in A), "| marked colour also elsewhere", sum(bool(set(y) & set(n)) for y, n, *_ in A))
em = [sum(not w.any() for _, _, w in g) for g in EASY]; print("easy tasks with a pair without marks", sum(e > 0 for e in em))
part = [np.mean([bool(((x != np.bincount(x.ravel(), minlength=10).argmax()) & ~w).any()) for x, _, w in g]) for g in EASY]; print("easy tasks: share of pictures with something unmarked beside the marks: mean", round(float(np.mean(part)), 3), " tasks with it in every picture", sum(p == 1 for p in part), " in none", sum(p == 0 for p in part))
fake = [g for g in TR if not one_colour(g) and (lambda a: len(a[0]) == 1 and not set(a[0]) & set(a[1]))(mine(g))]; print("tasks my test calls easy and one_colour does not", len(fake)); print("marked colours of the easy tasks", sorted(Counter(next(iter(y)) for y, *_ in A).items()))
allm = [g for g in TR if not mine(g)[1]]; print("train tasks in which everything but the ground is marked:", len(allm))
key = lambda g: hashlib.md5(b"".join(x.tobytes() + str(x.shape).encode() + y.tobytes() for x, y, _ in sorted(g, key=lambda p: p[0].tobytes()))).hexdigest()
kt = {key(g) for g in TR}; print("held tasks that are also training tasks (same pairs):", sum(key(g) in kt for g in HELD), "of", len(HELD), "| of the 400:", sum(key(g) in kt for g in D["held"]))
pic = {x.tobytes() + str(x.shape).encode() + y.tobytes() for g in TR for x, y, _ in g}; print("held tasks with a pair that a training task has:", sum(any(x.tobytes() + str(x.shape).encode() + y.tobytes() in pic for x, y, _ in g) for g in HELD), "| hand-made tasks:", sum(any(x.tobytes() + str(x.shape).encode() + y.tobytes() in pic for x, y, _ in g) for g in Q["tasks"].values()), "of", len(Q["tasks"]))
# ---- the count in the loaders
where = {id(g): n for n, g in enumerate(TR)}; isez = {id(g) for g in EASY}; real = batch
def batch(tasks, r, *a, **k): return dict(ids=[where[id(g)] for g in tasks], easy=[id(g) in isez for g in tasks], pid=os.getpid(), a=a, now=int(NOW[0]), k=k)
def turn_(turn, i, moves):
    NOW[0] = i; ctx = mp.get_context("fork"); q, stop = ctx.Queue(12), ctx.Event(); W = [ctx.Process(target=loader, args=(100 + j + 1000 * turn, q, stop), daemon=True) for j in range(6)]; [w.start() for w in W]; out = []
    for v in moves:
        if v is not None: NOW[0] = v; time.sleep(.3); [q.get() for _ in range(40)]
        out.append([pickle.loads(q.get()) for _ in range(300)])
    stop.set(); [w.terminate() for w in W]; return out
o = turn_(0, 0, (None, 999, 1000)); p = turn_(1, 500, (None, 1000)); z = turn_(2, 2000, (None,))
for n, v in (("turn 0 at 0", o[0]), ("turn 0 at 999", o[1]), ("turn 0 at 1000", o[2]), ("turn 1 from 500", p[0]), ("turn 1 at 1000", p[1]), ("turn 2 from 2000", z[0])): print(n, "| easy tasks of 24, mean", round(np.mean([sum(b["easy"]) for b in v]), 2), "first twelve all easy", round(np.mean([all(b["easy"][:12]) for b in v]), 2), "| count seen", sorted({b["now"] for b in v})[:3], "| processes", len({b["pid"] for b in v}), "| arguments", v[0]["a"][1:], v[0]["k"], "| same task twice in a batch", round(np.mean([len(set(b["ids"])) < 24 for b in v]), 3))
s0, s1 = [{tuple(b["ids"]) for b in v} for v in (o[0], p[0])]; print("batches that turn 1 shares with turn 0:", len(s0 & s1), "of", len(s1))
# the same first questions in a turn that is begun again with the same number?
b0 = turn_(0, 0, (None,))[0]; print("turn 0 begun once more: batches shared with the first time", len(s0 & {tuple(b["ids"]) for b in b0}), "of 300")
batch = real; import collections
def firsts(seed, n=3): r = random.Random(seed); return [hashlib.md5(pickle.dumps([x.numpy().tobytes() for x in (b["alone"]["input_ids"], b["marks"], b["y2"], b["table"])])).hexdigest() for b in (batch(picked(r), r, True, True, ask=ASK) for _ in range(n))]
NOW[0] = 2000; print("real batches, seeds 100 and 1100 differ:", not set(firsts(100)) & set(firsts(1100)), "| the same seed gives the same:", firsts(100) == firsts(100))
