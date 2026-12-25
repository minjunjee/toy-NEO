"""run.sh neo_on_arc_rearc_spliced_off_added_practice_s42 <GPU> update.py <weights of run> <epoch>
What one update does to the task questions when the practice stands beside them. Data, order, losses and practice of the added run's own loader (its source, its switches), weights of any of the runs.
Half A of the sequences makes the update, half B says what it does to the ordinary loss (first order: gradient times step), apart for evaluation tasks' demonstrations, RE-ARC pairs and the 507 others.
The update of the matrices is the run's own function (normalised Muon, with the row scales stored in the checkpoint). Dropout is off so that the two passes differ by the practice alone."""
import argparse, collections, functools, json, os, random, sys, time
from pathlib import Path
import torch
RUN = "neo_on_arc_rearc_spliced_off_added_practice_s42"; W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"); C = Path(__file__).resolve().parent
assert sys.argv[1] == RUN; who, epoch = sys.argv[2], int(sys.argv[3]); many = int(sys.argv[4]) if len(sys.argv) > 4 else 1280
sys.path.insert(0, str(W / RUN / "src")); torch.cuda.set_per_process_memory_fraction(0.078)
import build, common, train
spec = json.loads((W / RUN / f"specs/neo/{RUN}.json").read_text()); A = W / RUN / "assets"
o = dict(spec["defaults"], epochs=330, checkpoint_path=None, num_workers=0, pin_memory=False, data_path=A / "challenges.json", rearc_data_path=A / "rearc_challenges.json", batch_size=2, compile_scope="none")
model, ds, loader, device, _ = build.build_model_and_data(argparse.Namespace(**o))
saved = torch.load(Path("/data/minjun_dev/toy-NEO/runs_mdlarc") / f"{who.replace('_', '-')}-d384-e330/pretrain/tiny.epoch{epoch:03d}.pt", map_location="cpu", weights_only=False); assert saved["epoch"] == epoch
model.load_state_dict(saved["model_state"]); model = model.to(device).train(); cfg = model.config
for m in model.modules():
    if isinstance(m, torch.nn.Dropout): m.p = 0.0
    if hasattr(m, "dropout_p"): m.dropout_p = 0.0
from torch.utils.checkpoint import checkpoint
for m in model.blocks: m.forward = functools.partial(checkpoint, m.forward, use_reentrant=False)          # less memory, the same gradient
loader.augmentor.prepare_training_schedule(loader.batch_sampler); loader.augmentor.set_epoch(epoch); loader.batch_sampler.set_epoch(epoch)
sol = json.loads((A / "solutions.json").read_text()); share = ds.spliced; collate = loader.collate_fn
group = lambda x: "evaluation tasks" if x.task_id in sol else "RE-ARC" if x.is_rearc else "others"
order = [i for b in loader.batch_sampler for i in b][:many]; half = {"A": order[:many // 2], "B": order[many // 2:]}
params = {n: p for n, p in model.named_parameters() if p.requires_grad}
muon = {n for m, k in model.named_modules() for n in [m + ".weight"] if n in params and train._is_muon_candidate(k, n, params[n])}
def loss_of(x):
    l = x["output_loss"] + cfg.mtp_weight * x["mtp_loss"]
    if x.get("loop_exit_loss") is not None: l = l + cfg.loop_exit_weight * x["loop_exit_loss"]
    if x.get("code_loss") is not None: l = l + x["code_loss"]
    if x.get("practice_loss") is not None: l = l + x["practice_loss"]
    if x.get("added_loss") is not None: l = l + x["added_loss"] + cfg.mtp_weight * x["added_mtp_loss"] + (x["added_code_loss"] if x.get("added_code_loss") is not None else 0)
    return l
def one(examples, practice):
    ds.spliced = share if practice else 0.0
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in collate(examples).items()}
    b["prefix_layout"] = to_device(b["prefix_layout"])
    with torch.autocast("cuda", torch.bfloat16):
        x = model(b["input_ids"], b["example_ids"], dihedral_ids=b.get("dihedral_ids"), pair_identity_ids=b.get("pair_identity_ids"), attention_mask=None, sep_indices=b["sep_indices"], positions_3d=b["positions_3d"],
                  cu_seqlens=b["cu_seqlens"], max_seqlen=int(b["max_seqlen"]), compute_training_metrics=False, prefix_layout=b["prefix_layout"])
        l = loss_of(x)
    n = float(x["num_output_tokens"]); (l * n / 1000).backward(); l = l.detach(); return n, float(l) * n, float(x["output_loss"].detach()) * n, (float(x["practice_loss"]) * n if x.get("practice_loss") is not None else 0.0), (float(x["added_loss"]) * n if x.get("added_loss") is not None else 0.0)
def to_device(v): return v.to(device) if torch.is_tensor(v) else {k: to_device(x) for k, x in v.items()} if isinstance(v, dict) else type(v)(to_device(x) for x in v) if isinstance(v, (list, tuple)) else v
skipped = collections.Counter()
def gradient(batches, practice):
    model.zero_grad(set_to_none=True); total = [0.0] * 5
    for ex in batches:
        try: r = one(ex, practice); total = [a + b for a, b in zip(total, r)]
        except torch.cuda.OutOfMemoryError: skipped[practice, len(ex)] += 1; torch.cuda.empty_cache(); raise SystemExit(f"out of my own memory cap with {len(ex)} sequences")
    g = {n: (p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p)) * 1000 / total[0] for n, p in params.items()}; return g, [t / total[0] for t in total[1:]], total[0]
t0 = time.time(); ex = {h: [ds[i] for i in v] for h, v in half.items()}; two = lambda v: [v[i:i + 5] for i in range(0, len(v), 5)]
size = lambda x: len(x.tokens) if getattr(x, "tokens", None) is not None else 0
plain, lp, np_ = gradient(two(ex["A"]), False); print("half A without practice: loss", lp, "tokens", np_, f"{time.time() - t0:.0f} s, GiB {torch.cuda.max_memory_reserved() / 2 ** 30:.1f}", flush=True)
both, lb, nb = gradient(two(ex["A"]), True); print("half A with practice: loss, of it output, short practice, added", lb, "tokens", nb, f"{time.time() - t0:.0f} s, GiB {torch.cuda.max_memory_reserved() / 2 ** 30:.1f}", flush=True)
tests = {}
for g in ("evaluation tasks", "RE-ARC", "others"):
    those = [x for x in ex["B"] if group(x) == g]; tests[g], l, n = gradient(two(those), False); print("half B", g, len(those), "sequences, loss", l[:2], "tokens", n, flush=True); tests[g]["tokens"] = n
n = {g: v.pop("tokens") for g, v in tests.items()}; tests["all ordinary"] = {k: sum(tests[g][k] * n[g] for g in n) / sum(n.values()) for k in params}
ds.spliced = share
names = [list(g["params"]) for g in saved["optimizer_state"]["param_groups"]]; stored = {}
groups_m, groups_a = train._build_param_groups(model, 0.1, 0.01, 0.01, 0.01, dihedral_embedding_weight_decay=0.0, include_muon=True, separate_attention_output=False, separate_loop=False)
back = {id(p): n for n, p in params.items()}
for g, ids in zip(list(groups_m) + list(groups_a), names, strict=True):
    for p, i in zip(g["params"], ids, strict=True): stored[back[id(p)]] = saved["optimizer_state"]["state"].get(i)
adam = [n for n in params if n not in muon]
def step(grad):
    out = {}
    for n in params:
        g = grad[n].clone(); s = stored[n]
        if n in muon:
            m, v = g.clone(), s["second_momentum_buffer"].to(device).float().clone(); q = n.endswith(".attention.qkv_proj.weight")
            if q: g, m, v = train._reshape_qkv_for_muon_update(g, m, v)
            out[n] = 0.004 * train._normuon_update(g, m, v, 0.95, 0.95, train._muon_shape_scale(g)).float().reshape_as(params[n])
        else: out[n] = 0.00072 * g / (s["exp_avg_sq"].to(device).float().sqrt() / (1 - 0.95 ** min(int(s["step"]), 10000)) ** .5 + 1e-8) if s is not None and "exp_avg_sq" in s else torch.zeros_like(g)
    return out
dot = lambda a, b, ns: float(sum((a[k] * b[k]).sum() for k in ns)); norm = lambda a, ns: dot(a, a, ns) ** .5
prac = {k: both[k] - plain[k] for k in params}; res = {"weights": who, "epoch": epoch, "loss without": lp, "loss with": lb, "sequences": many, "curve": {}}
print(f"length of the gradient, matrices: tasks {norm(plain, muon):.3f}, practice {norm(prac, muon):.3f}, cosine between them {dot(plain, prac, muon) / norm(plain, muon) / norm(prac, muon):.3f}")
base = step(plain); print(f"length of the step in the matrices without practice {norm(base, muon):.3f}")
for w in (0, .125, .25, .5, 1, 2):
    s = step({k: plain[k] + w * prac[k] for k in params}); row = {"step length": norm(s, muon), "cosine with the step without practice": dot(s, base, muon) / norm(s, muon) / norm(base, muon)}
    for g, t in tests.items(): row[g] = dot(s, t, muon) / dot(base, t, muon); row[g + ", all weights"] = dot(s, t, params) / dot(base, t, params)
    row["practice"] = dot(s, prac, muon) / dot(step(prac), prac, muon); res["curve"][w] = row; print(f"practice weight x{w}: " + ", ".join(f"{k} {v:.3f}" for k, v in row.items()), flush=True)
json.dump(res, open(C / f"out/update-{who}-e{epoch}-{many}.json", "w"), indent=1); print(f"{time.time() - t0:.0f} s, GiB {torch.cuda.max_memory_reserved() / 2 ** 30:.1f}")
