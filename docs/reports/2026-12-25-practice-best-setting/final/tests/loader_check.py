"""CPU. The best setting's own loader and data, real epochs, from the source folder given.    loader_check.py <src> <questions a batch> <out.json> <epoch> [epoch ..]
Writes for every batch a digest of its ordinary sequences (tokens, places, borders, turns, tasks) and its sizes; and checks every added question from its tokens alone, in the colours the network sees."""
import argparse, collections, hashlib, json, multiprocessing, os, random, sys, time; from pathlib import Path; sys.dont_write_bytecode = True
src, n, out, epochs = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), [int(e) for e in sys.argv[4:]]
RUN = "neo_on_arc_rearc_all6_s42"; W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / RUN
os.environ.update(json.loads((W / f"specs/neo/{RUN}.environment.json").read_text()), CUDA_VISIBLE_DEVICES="", **({"MDLARC_NEO_BANK": str(n)} if n else {}))
sys.path.insert(0, str(src)); import torch, numpy as np, build, common; torch.set_num_threads(4); build.resolve_device = lambda *a, **k: torch.device("cpu")
spec = json.loads((W / f"specs/neo/{RUN}.json").read_text())
o = dict(spec["defaults"], d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, num_workers=8, pin_memory=False, data_path=W / "assets/challenges.json", rearc_data_path=W / "assets/rearc_challenges.json")
t0 = time.time(); _, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor
if hasattr(aug, "prepare_training_schedule"): aug.prepare_training_schedule(loader.batch_sampler)
print("built in", round(time.time() - t0), "s; ReARC", ds.has_rearc_train_sampling, "| bank", getattr(ds, "bank", 0), flush=True); assert getattr(ds, "bank", 0) == n
if n:
    import bank as B, bank_practice as BP, kinds, ops
    p = BP.practice(True); b = p.bank; owners = collections.defaultdict(set); held = [b.ops[i] for v in p.held.values() for i in v]; members = [[b.ops[i] for i in p.every[k]] for k in BP.DRAWN]

    def form(g):                                            # a grid without its orientation and its colours
        def named(h): m = {}; return json.dumps([[m.setdefault(int(c), len(m)) for c in r] for r in h])
        return min(named(h) for k in range(4) for h in (np.rot90(g, k), np.rot90(g, k).T))
    for t, g in b.grids: owners[form(g)].add(t)

    def grids_of(ids):
        got, row, g = [], [], []
        for t in ids:
            if t < 10: row.append(t); continue
            if row: g.append(row); row = []
            if t in (common.IO_SEPARATOR_TOKEN_ID, common.END_PAIR_TOKEN_ID): got.append(np.array(g, np.int8)); g = []
        return got

    def told(op, g):
        """Does this one operation make every output of its input?"""
        return all((z := B.result(ops.View(x), op)) is not None and z.shape == y.shape and bool((z == y).all()) for x, y in zip(g[::2], g[1::2]))

    def question(ids, turned, k, c):
        g = grids_of(ids); assert 4 <= len(g) <= 8 and len(g) % 2 == 0; kind = BP.DRAWN[k]; c["pairs shown", len(g) // 2 - 1] += 1
        back = next(d for d in range(8) if all(common.apply_dihedral_transform(common.apply_dihedral_transform(q, turned), d) == q for q in ([[1, 2, 3], [4, 5, 6]],)))
        g = [np.array(common.apply_dihedral_transform(x.tolist(), back), np.int8) for x in g]                       # as the bank has them, but for the colours
        c["not one operation in the colours seen"] += not any(told(op, g) for op in members[k])
        assert not any(told(op, g[j: j + 2]) for op in held for j in range(0, len(g), 2)), "a held-out colour of a kind"
        for x in g[::2]: tasks = owners[form(x)]; assert tasks and not all(BP.never(kind, t) for t in tasks), "on a grid whose task never meets the kind"
        if c["looked at closely"] < 300:                    # nothing that the asked grid's task never meets gives the answer
            c["looked at closely"] += 1; tasks = owners[form(g[-2])]; c["asked for something held out from the task"] += len(tasks) == 1 and any(told(op, g[-2:]) for j, q in enumerate(BP.DRAWN) if BP.never(q, *tasks) for op in members[j])

def look(seed):
    """One draw of the practice in random colours, every operation of the bank carried out again on its grids."""
    r = random.Random(seed); seen = r.sample(range(10), 10); q = p.draw(seed, weights=BP.shares(COUNTS), colours=seen); every = [*q["shown"], q["asked"]]; tasks = [b.task[g] for g in every]; i = q["op"]
    rows = np.array([B.row(b.grids[g][1], b.ops) for g in every]); same = rows == rows[:, [i]]; fits = same[:-1].all(0); bad = []
    if len(set(tasks)) < len(tasks) or any(BP.never(q["kind"], t) for t in tasks): bad.append("a task twice, or one that never meets the kind")
    if any(same[j][[o for k in (*BP.DRAWN, *BP.HELD_OUT) if k in BP.HELD_OUT or BP.never(k, t) for o in p.every[k]]].any() for j, t in enumerate(tasks)): bad.append("a pair that an operation its task never meets makes too")
    if same[:, [o for k, v in BP.HELD_COLOURS.items() for o in p.every[k] if seen[b.ops[o][-1]] in v]].any(): bad.append("a pair that a held-out colour of a kind makes too")
    if (fits & (rows[-1] != rows[-1, i]) & (rows[-1] != 0)).any(): bad.append("another operation fits what is shown and answers otherwise")
    return BP.DRAWN.index(q["kind"]), bad


if n:
    COUNTS = torch.stack([torch.linspace(0, 100, len(BP.DRAWN)), torch.full((len(BP.DRAWN),), 100.0)]).double(); many = 3000
    with multiprocessing.get_context("fork").Pool(24) as pool: drawn = pool.map(look, range(many), chunksize=25)
    by, want = collections.Counter(k for k, _ in drawn), (lambda w: w / w.sum())(1.1 - np.linspace(0, 1, 27))
    chi = sum((by[k] - many * w) ** 2 / (many * w) for k, w in enumerate(want)); bad = collections.Counter(x for _, v in drawn for x in v)
    print(f"{many} draws: faults {dict(bad)}; the kinds against shares worked out here, chi squared {chi:.1f} (26 degrees)", flush=True); assert not bad and chi < 54.1    # 54.1: one time in a thousand by chance
record = {}
for e in epochs:
    if n: ds.bank_counts.copy_(torch.stack([torch.linspace(0, 100, len(BP.DRAWN)) * (e % 2), torch.full((len(BP.DRAWN),), 100.0)]))      # odd epochs: kinds from 0% to 100% right; even: equal shares
    aug.set_epoch(e); loader.batch_sampler.set_epoch(e); rows, c, by, t0 = [], collections.Counter(), collections.Counter(), time.time()
    for batch in loader:
        cu = batch["cu_seqlens"]; many = len(cu) - 1; added = batch["bank_kinds"].tolist() if "bank_kinds" in batch else []; k = many - len(added); m = int(cu[k]); plan = batch["prefix_layout"]["code_once_plan"]
        h = hashlib.sha256(json.dumps([batch["task_ids"][:k], batch["splits"][:k]]).encode()); r = int((plan["pair_sequence"] < k).sum())
        for v in (batch["input_ids"][:m], batch["positions_3d"][:m], cu[: k + 1], batch["sep_indices"][:k], batch["dihedral_ids"][:k], batch["example_ids"][:k], plan["pair_sequence"][:r], plan["exec_rows"][plan["exec_rows"] < m]): h.update(v.numpy().tobytes())
        answers = (cu.diff() - batch["sep_indices"] - 1).tolist(); rows.append([h.hexdigest()[:16], k, m, sum(answers[:k]), len(added), int(cu[-1]) - m, sum(answers[k:]), len(plan["exec_rows"]), int((plan["exec_rows"] < m).sum())])
        if added:
            assert len(added) == min(n, k) and torch.equal(plan["added_pairs"], plan["pair_sequence"] >= k) and torch.equal(plan["exec_layout"]["added"], plan["exec_rows"] >= m)
            for i, kind in enumerate(added): question(batch["input_ids"][cu[k + i]: cu[k + i + 1]].tolist(), int(batch["dihedral_ids"][k + i]), kind, c); by[kind] += 1
        else: assert "added_pairs" not in plan and "added" not in plan["exec_layout"]
    a = np.array([r[1:] for r in rows]); record[e] = rows
    print("epoch", e, "| batches", len(rows), "| sequences, tokens, answer tokens", a[:, 0].sum(), a[:, 1].sum(), a[:, 2].sum(), "| added", a[:, 3].sum(), a[:, 4].sum(), a[:, 5].sum(), "| largest batch, tokens without and with", a[:, 1].max(), (a[:, 1] + a[:, 4]).max(),
          "| executor's tokens without and with", a[:, 7].max(), a[:, 6].max(), "|", round(time.time() - t0), "s", {str(k): v for k, v in c.items()}, "| by kind", [by[i] for i in range(27)] if n else "", flush=True)
out.write_text(json.dumps(record))
