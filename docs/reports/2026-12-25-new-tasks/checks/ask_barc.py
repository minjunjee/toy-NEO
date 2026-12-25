"""Judge's repetition of one exam number: fixed programs of 12 practised kinds on BARC grids, own grids, own operations (own_ops.py), own choice of the fixed program, answers really written and compared cell by cell.
Written before any answer was seen. Compared with the exam's per-kind numbers for BARC (up to 200 cells)."""
import sys, json, random, collections; sys.path[:0] = ["/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/new_tasks/exam/tools"]
from trained import *
import own_ops as O
run, many = sys.argv[1], int(sys.argv[2]); r = random.Random(20261225); e = Run(run, 20000, memory=0.05)
A = lambda g: np.array(g, np.int8); ok = lambda g: 9 <= g.size <= 200 and O.ground(g) is not None  # noqa: E731
KIND = {"crop figure": lambda k: (O.crop, 0), "fill holes": lambda k: (lambda g: O.fill_holes(g, k), 1), "paint figure": lambda k: (lambda g: O.paint_all(g, k), 1), "drop repeated lines": lambda k: (O.drop_repeats, 0),
        "ring of figure": lambda k: (lambda g: O.ring(g, k), 1), "recolour one colour": None, "ring4 of a colour": None, "ring8 of a colour": None, "enlarge 2": lambda k: (O.enlarge2, 0),
        "move one step": None, "repeat once": None, "repeat 2x2": lambda k: (lambda g: O.twice(g, "both"), 0)}
def draw(kind):
    a, k = r.sample(range(10), 2)
    if kind == "recolour one colour": return (kind, a, k), lambda g: O.recolour(g, a, k), a
    if kind == "ring4 of a colour": return (kind, a, k), lambda g: O.ring_of_colour(g, a, k, False), a
    if kind == "ring8 of a colour": return (kind, a, k), lambda g: O.ring_of_colour(g, a, k, True), a
    if kind == "move one step": d = r.choice("udlr"); return (kind, d), lambda g: O.move(g, d), None
    if kind == "repeat once": d = r.choice(("side", "below")); return (kind, d), lambda g: O.twice(g, d), None
    f, coloured = KIND[kind](k); return ((kind, k) if coloured else (kind,)), f, None
train = {f.stem: json.loads(f.read_text()) for f in Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training").glob("*.json")}; T = [(t, g) for t, v in sorted(train.items()) for p in v["train"] if ok(g := A(p["input"]))]
seen = {A(p[w]).tobytes() + bytes(A(p[w]).shape) for v in train.values() for s in ("train", "test") for p in v[s] for w in ("input", "output")}
import gzip; paper = json.loads(gzip.decompress(Path("/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/new_tasks/exam/exam_paper.json.gz").read_bytes())); asked_there = {q["task"] for part in ("alone", "row", "found", "real") for q in paper[part] if q["place"] == "barc"}
lines = open("/data/minjun_dev/toy-NEO/arc/barc/data_100k.jsonl").readlines(); B = []
for j in r.sample(range(len(lines)), 3000):
    if f"line{j:05d}" in asked_there: continue
    try: x = json.loads(lines[j])["examples"][r.randrange(3)][0]; g = A([[int(c) for c in row] for row in x])
    except Exception: continue  # noqa: BLE001
    if g.ndim == 2 and ok(g) and g.min() >= 0 and g.max() <= 9 and g.tobytes() + bytes(g.shape) not in seen: B.append((j, g))
print("training grids", len(T), "BARC grids", len(B), "none of them in the exam's paper nor a grid of a training task", flush=True)
def works(f, g, need):
    if need is not None and (need not in g or need == O.ground(g)): return None                       # as in practice: a colour of the figure
    y = f(g); return None if y.shape == g.shape and (y == g).all() or y.size > 400 or y.size == 0 else y
jobs = []                                                                         # (question, shown pairs, asked grid, answer)
for kind in KIND:
    n = 0
    while n < many:
        name, f, need = draw(kind); at = [(t, g, y) for t, g in r.sample(T, len(T)) if (y := works(f, g, need)) is not None]; first = list({t: (t, g, y) for t, g, y in at}.values())[:8]; new = [(j, g, y) for j, g in r.sample(B, len(B)) if (y := works(f, g, need)) is not None][:4]
        if len(first) < 8 or not new: continue
        for j, g, y in new: jobs.append((kind, name, first, j, g, y)); n += 1
ops_ = {}
for kind, name, first, *_ in jobs: ops_.setdefault(name, first)
flat = [(n, i) for n in ops_ for i in range(8)]; codes = e.programs_of([{"input": ops_[n][i][1].tolist(), "output": ops_[n][i][2].tolist()} for n, i in flat], short=False); C = collections.defaultdict(list)
for (n, _), c in zip(flat, codes): C[n].append(tuple(map(int, c)))
trial = [(n, c, i) for n in ops_ for c in sorted(set(C[n])) for i in range(8)]; got = e.apply([(ops_[n][i][1].tolist(), c) for n, c, i in trial]); score = collections.Counter()
for (n, c, i), z in zip(trial, got): score[n, c] += z is not None and np.array_equal(A(z), ops_[n][i][2])
F = {n: max(sorted(set(C[n])), key=lambda c: (score[n, c], C[n].count(c))) for n in ops_}; print("operations", len(F), "different programs", len(set(F.values())), flush=True)
out = e.apply([(g.tolist(), F[name]) for kind, name, _, j, g, y in jobs]); right = collections.defaultdict(list); names = sorted(F); other = e.apply([(g.tolist(), F[r.choice([m for m in names if m[0] != kind])]) for kind, name, _, j, g, y in jobs]); wrong = []
for (kind, name, _, j, g, y), z, o in zip(jobs, out, other): right[kind].append(z is not None and np.array_equal(A(z), y)); wrong.append(o is not None and np.array_equal(A(o), y))
for k, v in right.items(): print(f"{k:24} {100 * np.mean(v):5.1f}  {len(v)}")
print(run, "mean of the kinds", round(100 * float(np.mean([np.mean(v) for v in right.values()])), 1), "| with the program of another kind", round(100 * float(np.mean(wrong)), 1), "| GiB", round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1))
Path(f"ask_barc_{run}.json").write_text(json.dumps({"right": {k: list(map(bool, v)) for k, v in right.items()}, "other": list(map(bool, wrong))}))
