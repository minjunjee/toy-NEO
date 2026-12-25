"""Own count (judge): does anything of the 400 evaluation tasks come out of the real training loader?
count_batches.py <source folder> <task file> <rearc file or -> <specification> <environment file> <first epoch> [epochs] [limit of batches]
Independent of batch_check.py and leaks.py: every evaluation pair and grid is put into a table in all 8 turns with the colours renamed in order of appearance; a pair out of the batches is looked up once as it stands.
The practised questions that MDLARC_NEO_BANK puts beside a batch are counted too, by taking them out of the same token stream (sequences whose task name is not in the task file)."""
import argparse, collections, json, os, sys, time; sys.dont_write_bytecode = True
from pathlib import Path
src, tasks, rearc, spec, env, first = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], json.loads(Path(sys.argv[4]).read_text()), json.loads(Path(sys.argv[5]).read_text()), int(sys.argv[6]); many = int(sys.argv[7]) if len(sys.argv) > 7 else 1; limit = int(sys.argv[8]) if len(sys.argv) > 8 else 10 ** 9
for k in [k for k in os.environ if k.startswith("MDLARC_NEO_")]: del os.environ[k]
os.environ.update(env, CUDA_VISIBLE_DEVICES=""); sys.path.insert(0, str(src))
import numpy as np, torch; torch.set_num_threads(4)
import build, common
build.resolve_device = lambda *a, **k: torch.device("cpu")
EV = {f.stem: json.loads(f.read_text()) for f in Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation").glob("*.json")}; assert len(EV) == 400
def key(gs):
    name = {}; out = []
    for g in gs:
        out.append((len(g), len(g[0]))); out.extend(name.setdefault(v, len(name)) for r in g for v in r)
    return tuple(out)
def turns(gs):
    for flip in (0, 1):
        for k in range(4): yield [np.rot90(np.array(g)[::-1] if flip else np.array(g), k).tolist() for g in gs]
pairs, grids = collections.defaultdict(set), collections.defaultdict(set)
for t, v in EV.items():
    for s in ("train", "test"):
        for i, p in enumerate(v[s]):
            for q in turns([p["input"], p["output"]]):
                pairs[key(q)].add((t, s, i))
                for w, g in zip(("input", "output"), q): grids[key([g])].add((t, s, i, w))
own = json.loads(tasks.read_text()); print(len(own), "tasks in the training file; of the evaluation set:", len(set(own) & set(EV)), "| keys:", {tuple(sorted(v)) for v in own.values()})
o = dict(spec["defaults"], **{k: v for k, v in spec["pretrain"].items() if k in ("epochs", "gradient_accumulation_steps")}, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, data_path=tasks, num_workers=0)
if rearc != "-": o.update(rearc_data_path=Path(rearc))
_, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor
if hasattr(aug, "prepare_training_schedule"): aug.prepare_training_schedule(loader.batch_sampler)
names = set(map(str, ds.task_ids)); print("tasks of the loader:", len(names), "of the evaluation set:", len(names & set(EV)), "| bank", getattr(ds, "bank", 0), "| spliced", getattr(ds, "spliced", 0))
NL, IO, END, START = common.NEXT_LINE_TOKEN_ID, common.IO_SEPARATOR_TOKEN_ID, common.END_PAIR_TOKEN_ID, common.START_TOKEN_ID
for e in range(first, first + many):
    aug.set_epoch(e); loader.batch_sampler.set_epoch(e); t0 = time.time(); n = collections.Counter(); seen = collections.defaultdict(set); g_seen = collections.defaultdict(set); size = {}; owner = collections.Counter()
    for bi, batch in enumerate(loader):
        if bi >= limit: break
        ids, at = batch["input_ids"].tolist(), batch["cu_seqlens"].tolist(); who = list(map(str, batch["task_ids"])); n["batches"] += 1
        assert len(who) == len(at) - 1
        for t, a, z in zip(who, at, at[1:]):
            n["sequences"] += 1; owner["evaluation" if t in EV else "known" if t in names else "other"] += 1; x, row, both = [], [], []
            for tok in ids[a:z]:
                if tok == START: continue
                if tok == NL: x.append(row); row = []
                elif tok in (IO, END):
                    if row: x.append(row); row = []
                    both.append(x); x = []
                    if tok == END:
                        assert len(both) == 2 and all(g and len({len(r) for r in g}) == 1 and all(0 <= c <= 9 for r in g for c in r) for g in both), (t, both)
                        n["pairs"] += 1; k = key(both)
                        if k in pairs: seen[k].add(t)
                        for g in both:
                            h = key([g])
                            if h in grids: g_seen[h].add(t); size[h] = len(g) * len(g[0])
                        both = []
                else: row.append(tok)
            assert not both and not x and not row, t
    c = {s: len({(t, i) for k in seen for t, q, i in pairs[k] if q == s}) for s in ("train", "test")}
    print(f"epoch {e}: {dict(n)} owners {dict(owner)} | evaluation pairs met: {c['train']} of 1363 demonstrations, {c['test']} of 419 tests ({time.time() - t0:.0f} s)")
    print("   they came in sequences of:", collections.Counter("evaluation task" if any(t in EV for t in ts) else " ".join(sorted(ts)[:2]) + f" = {sorted({x[0] for x in pairs[k]})[0]}, cells {len(k) - 2}" for k, ts in seen.items()).most_common(12))
    big = {h: ts for h, ts in g_seen.items() if size[h] >= 25 and len(set(h[1:])) > 2 and not any(t in EV for t in ts)}
    print("   single grids of 25 cells or more that also stand in an evaluation task:", len(big), "of", len(g_seen), "in all; tests' outputs among them:", len({x for h in big for x in grids[h] if x[1] == "test" and x[3] == "output"}), flush=True)
