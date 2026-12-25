"""CPU. What the added questions are made of.  draws.py <epoch>: one epoch in one process, every draw noted and compared with the workers' batches in out/new.json; who may be shown what is worked out again from the tasks' names
draws.py many <n>: n draws with random colours at equal shares, how often each operation is asked"""
import argparse, collections, json, os, random, sys, time; from pathlib import Path; sys.dont_write_bytecode = True
C = Path(__file__).resolve().parent; T = C.parent / "tree/mdlARC_neo_bank_beside/src"; RUN = "neo_on_arc_rearc_all6_s42"; W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / RUN
os.environ.update(json.loads((W / f"specs/neo/{RUN}.environment.json").read_text()), CUDA_VISIBLE_DEVICES="", MDLARC_NEO_BANK="8", MDLARC_NEO_BANK_WEIGHT="0.5"); sys.path.insert(0, str(T))
import numpy as np, torch, bank, bank_practice as BP, kinds, ops, output_rules, spliced_programs; torch.set_num_threads(4)
HELD = {1: {0, 9}, 4: {2, 6}, 6: {3, 4}, 8: {5, 7}}; KIND_OF_TURN = {1: "quarter", 3: "quarter", 2: "half turn", 4: "flip", 5: "flip", 6: "diagonal flip", 7: "diagonal flip"}


def never(kind, task):
    if kind[0] == "turn": return kind[1] in {KIND_OF_TURN[t] for t in output_rules.kept_back(task)}
    return spliced_programs.without_exchanges(task) if kind[0] == "exchange" else random.Random(f"never {kind} {task} v1").random() < 0.25


def many(job):
    seed, n = job; p, rng, c, kindsat = BP.practice(True), random.Random(seed), collections.Counter(), collections.Counter()
    for _ in range(n):
        look = rng.sample(range(10), 10); q = p.draw(rng.getrandbits(48), weights=[1 / 27] * 27, colours=look); o = p.bank.ops[q["op"]]; k = BP.DRAWN.index(q["kind"]); kindsat[k] += 1
        c[k, tuple(look[x] if isinstance(x, int) and i and (o[0] == "exchange" or o[0] == "paint" and i == 4) else f"={look[int(x[-1])]}" if isinstance(x, str) and "|=" in x else x for i, x in enumerate(o)), len(q["shown"])] += 1
    return c


if sys.argv[1] == "many":
    from multiprocessing import Pool
    BP.practice(True); n = int(sys.argv[2]); t = time.time()
    with Pool(24) as pool: c = sum(pool.map(many, [(s, n // 96) for s in range(96)], chunksize=1), collections.Counter())
    m = sum(c.values()); print(m, "draws,", round((time.time() - t) * 24 / m * 1000, 1), "ms each in one process"); by = collections.defaultdict(collections.Counter)
    for (k, o, s), v in c.items():
        if BP.DRAWN[k][0] == "exchange": o = ("exchange", *sorted(o[1:]))
        by[k][o] += v
    for k, v in sorted(by.items()): e = sum(v.values()) / len(v); print(f"{k:2} share {27 * sum(v.values()) / m:.2f} of an even one | operations as seen {len(v):3} | asked least and most, against the mean {min(v.values()) / e:.2f} {max(v.values()) / e:.2f}", BP.DRAWN[k], "least:", min(v, key=v.get) if min(v.values()) < .7 * e else "")
    sys.exit()

import build; build.resolve_device = lambda *a, **k: torch.device("cpu"); e = int(sys.argv[1])
o = json.loads((W / f"specs/neo/{RUN}.json").read_text())["defaults"] | dict(d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, pin_memory=False, num_workers=0, data_path=W / "assets/challenges.json", rearc_data_path=W / "assets/rearc_challenges.json")
_, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor; aug.prepare_training_schedule(loader.batch_sampler)
before = json.loads((C / "out/new.json").read_text())["added"]; share = next(q["share"] for q in before if q["epoch"] == e and "share" in q); right = 1.1 - torch.tensor(share, dtype=torch.double) * (1.1 * 27 - 27 * 0) / 1  # replaced below
rng = np.random.default_rng(1)
for x in (0, 1, 63, 148, 255, 317):
    r = torch.tensor(rng.random(27))
    if x == e: right = r
ds.bank_counts.copy_(torch.stack([right * 200, torch.full((27,), 200.0, dtype=torch.double)]))
noted, whole = [], BP.Practice.draw
def draw(self, *a, **k): q = whole(self, *a, **k); noted.append((q, k["colours"])); return q
BP.Practice.draw = draw; aug.set_epoch(e); loader.batch_sampler.set_epoch(e); mine = []
for b in loader:
    cu = b["cu_seqlens"].tolist(); n = len(b["bank_kinds"]); mine += [b["input_ids"][s:t].tolist() for s, t in zip(cu[-n - 1:-1], cu[-n:])]
theirs = [q["tokens"] for q in before if q["epoch"] == e and "kind" in q]; print("questions", len(mine), "| the same from one process and from eight", sum(x == y for x, y in zip(mine, theirs)), flush=True)
p = BP.practice(True); b = p.bank; have = collections.defaultdict(set)                     # is every grid really one of its task's own training grids?
for f in (W / "assets/challenges.json", W / "assets/rearc_challenges.json"):
    for t, v in json.loads(Path(f).resolve().read_text()).items():
        for q in v["train"]:
            for g in (q["input"], q.get("output")):
                if g: have[t].add(json.dumps(g))
arc = {f.stem for f in Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training").glob("*.json")}; other = {f.stem for f in Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation").glob("*.json")}
print("pool grids", len(b.grids), "| of the 400 training tasks", sum(t in arc for t, _ in b.grids), "| of evaluation tasks", sum(t in other for t, _ in b.grids), "| standing in that task's training pairs", sum(json.dumps(g.tolist()) in have[t] for t, g in b.grids), "| twice", len(b.grids) - len({json.dumps(g.tolist()) for _, g in b.grids}))
members = {k: [i for i, x in enumerate(b.ops) if kinds.general(x) == k] for k in BP.DRAWN + BP.HELD_OUT}; c = collections.Counter(); rows = {}
G = collections.defaultdict(list); old = [np.flatnonzero((b.table[:1738, i] != 0) & (b.table[:1738, i] != b.same[:1738])) for i in range(len(b.ops))]
for i, x in enumerate(b.ops):
    if len({b.task[g] for g in old[i]}) >= 4: G[kinds.general(x)].append(i)
parts = lambda x: {("act", x[0])} | ({("thing", x[1].split("|")[0]), ("which", x[1].split("|")[2])} if len(x) > 1 and isinstance(x[1], str) and "|" in x[1] else {("how", *x[1:])}) | ({("place", x[2]), ("colour", x[4])} if x[0] == "paint" else {("how", *x[2:])} if len(x) > 2 and "|" in str(x[1]) else set())  # noqa: E731
known = set().union(*map(parts, BP.KINDS)); practised = np.array([i for k in BP.KINDS for i in members[k]] + p.simple.tolist())                   # as measure_operations.py picks the new combinations
def overlap(k): w = [(i, g) for i in G[k][:10] for g in old[i][:100]]; return np.mean([(b.table[g, practised] == b.table[g, i]).any() for i, g in w])
combos = [k for k in G if k not in BP.KINDS and k not in BP.HELD_OUT and k[0] not in ("turn", "exchange") and parts(k) <= known and overlap(k) <= .75]; print("new combinations", len(combos))
said = collections.Counter()
def again(g): return bank.row(b.grids[g][1], b.ops)                                         # every operation carried out again on this grid
from multiprocessing import get_context
need = sorted({g for q, _ in noted for g in (*q["shown"], q["asked"])})
with get_context("fork").Pool(32) as pool: rows = dict(zip(need, pool.map(again, need, chunksize=8)))
row = rows.__getitem__
for q, look in noted:
    k, i, every = q["kind"], q["op"], [*q["shown"], q["asked"]]; ts = [b.task[g] for g in every]; c["a task twice"] += len(set(ts)) < len(ts); c["a task that never meets the kind"] += any(never(k, t) for t in ts); c["another kind"] += kinds.general(b.ops[i]) != k
    n = BP.DRAWN.index(k); c["a held-out colour"] += n in HELD and look[b.ops[i][-1]] in HELD[n]; c["colours not exchanged one to one"] += len(set(look)) < 10
    for g, t in zip(every, ts):
        r = row(g); c["another answer in the table"] += r[i] != b.table[g, i]
        c["a pair that a kind its task never meets makes too"] += any((r[members[j]] == r[i]).any() for j in BP.DRAWN if never(j, t))
        c["a pair that a held-out colour of a kind makes too"] += any(r[j] == r[i] for m, held in HELD.items() for j in members[BP.DRAWN[m]] if look[b.ops[j][-1]] in held)
    rs = [row(g) for g in every]; each = lambda ks: any(all(r[j] == r[i] for r in rs) for k in ks for j in (members.get(k) or G[k]))  # noqa: E731
    c["whole question is one held-out kind"] += each(BP.HELD_OUT); c["whole question is one new combination"] += each(combos)
    X = np.array(rs); fit = (X[:-1] == X[:-1, [i]]).all(0); c["another operation fits all shown pairs and answers otherwise"] += bool((fit & (X[-1] != X[-1, i]) & (X[-1] != 0)).any()); c["another fits all shown pairs and has no answer"] += bool((fit & (X[-1] == 0)).any())
    for m in [*BP.HELD_OUT, *combos]:
        for j in (members.get(m) or G[m]):
            if all(r[j] == r[i] for r in rs): said[str(b.ops[i]), str(b.ops[j])] += 1
c["pairs"] = sum(len(q["shown"]) + 1 for q, _ in noted); print(json.dumps({k: int(v) for k, v in c.items()}, indent=1))
print("asked as | also is"); [print(n, *w) for w, n in said.most_common(12)]; print(combos)
