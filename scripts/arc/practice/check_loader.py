"""CPU. Real epochs of the finished control's own loader, from the source folder given. usage: check_loader.py <src> <epoch>; switches from the environment, the rest from neo_on_arc_base_spliced_off_s42.
Prints a digest of every ordinary sequence with its code places, and checks every practice sequence: small, one operation, told by each pair alone, not kept back from a task whose grid it uses."""
import sys, os, json, argparse, hashlib, collections, time; sys.dont_write_bytecode = True
from pathlib import Path
RUN = "neo_on_arc_base_spliced_off_s42"; W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / RUN; os.environ.update(json.loads((W / f"specs/neo/{RUN}.environment.json").read_text())); os.environ.update(json.loads(os.environ.get("MORE", "{}")))      # MORE: switches that differ from the control's
sys.path.insert(0, sys.argv[1]); import torch, build, common; torch.set_num_threads(4); build.resolve_device = lambda *a, **k: torch.device("cpu")
spec = json.loads((W / f"specs/neo/{RUN}.json").read_text()); o = dict(spec["defaults"], epochs=330, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, num_workers=0, pin_memory=False, data_path=W / "assets/challenges.json")
_, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); e = int(sys.argv[2]); loader.augmentor.prepare_training_schedule(loader.batch_sampler); loader.augmentor.set_epoch(e); loader.batch_sampler.set_epoch(e)
import output_rules as R, spliced_programs as Z
def grids_of(ids):
    out, row, g = [], [], []
    for t in ids:
        if t < 10: row.append(t)
        else:
            if row: g.append(row); row = []
            if t in (common.IO_SEPARATOR_TOKEN_ID, common.END_PAIR_TOKEN_ID): out.append(g); g = []
    return out
form = lambda g: min(json.dumps(relabel(common.apply_dihedral_transform(g, k))) for k in range(8))      # a grid without its orientation and its colours
def relabel(g): m = {}; return [[m.setdefault(c, len(m)) for c in r] for r in g]
owners = collections.defaultdict(set)
for name, two in Z.grids(ds):
    for g in two: owners[form(g)].add(name)
h = hashlib.sha256(); c = collections.Counter(); ops = collections.Counter(); share, t0 = getattr(common, "PRACTICE", 0.0), time.time()
for b in loader:
    cu, plan = b["cu_seqlens"].tolist(), b["prefix_layout"]["code_once_plan"]; m = len(cu) - 1; k = next(n for n in range(m + 1) if n + round(share * n) == m); many = torch.bincount(plan["pair_sequence"], minlength=m).tolist(); at = [0]
    for n in many: at.append(at[-1] + n)
    prac, early = plan["exec_layout"].get("practice"), plan["exec_layout"]["early"]; c["batches"] += 1; rows = plan["exec_rows"]; c["joined to a task (apart, whole)"] += sum(int(x) for x in (torch.zeros(m).index_add(0, torch.bucketize(rows, torch.tensor(cu[1:]), right=True), (~early).float()) > 0)[:k]); c["largest batch"] = max(c["largest batch"], cu[-1])
    if prac is not None: assert int(prac.sum()) == int((plan["exec_rows"] >= cu[k]).sum()) and bool(early[prac].all())
    for i in range(m):
        ids = b["input_ids"][cu[i]:cu[i + 1]]; answer = len(ids) - int(b["sep_indices"][i]) - 1; kind = "ordinary" if i < k else "practice"; c[kind] += 1; c[kind + " tokens"] += len(ids); c[kind + " answer tokens"] += answer
        if i < k: h.update(ids.numpy().tobytes()); h.update(plan["code_place"][at[i]:at[i + 1]].numpy().tobytes()); continue
        g = grids_of(ids.tolist()); rules = [{(r[0], *sorted(r[1:])) for r in R.alike([g[j]], [g[j + 1]])} for j in (0, 2, 4)]; same = set.intersection(*rules); c["not told"] += len(same) != 1 or any(len(r) != 1 for r in rules); c["too large"] += max(len(x) * len(x[0]) for x in g) > 64
        rule = next(iter(same)); ops[rule[0] if rule[0] == "exchange" else f"turn {rule[1]}"] += 1; ops["kinds of exchange", rule] += rule[0] == "exchange"
        for j in (0, 2, 4):
            who = owners[form(g[j])]; assert who; bad = [(rule[1] in R.kept_back(t)) if rule[0] == "turn" else Z.without_exchanges(t) for t in who]; c["on a grid that only tasks have that keep it back"] += all(bad)
print(json.dumps(dict(c, digest=h.hexdigest()[:16], seconds=round(time.time() - t0), operations={k: v for k, v in sorted(ops.items(), key=str) if isinstance(k, str)}, different_exchanges=sum(isinstance(k, tuple) and v > 0 for k, v in ops.items()))))
