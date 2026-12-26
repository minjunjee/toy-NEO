"""compare_trial.py <whole|half> <file of trial_side.py>   the tree's batch and losses on the same tasks, weights and random numbers. On the processor unless gpu.sh gives a card"""
import os, sys, pickle, random; WAY, FILE = sys.argv[1:]; os.environ["HALF"] = str(int(WAY == "half")); import env
import torch; DEV = "cuda" if os.environ["CUDA_VISIBLE_DEVICES"] else "cpu"; torch.set_num_threads(4)
if DEV == "cpu": import cpu
else: torch.cuda.set_per_process_memory_fraction(8 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
import build, list_steps as ls, list_tasks as lt, tinytransformer as tt
T = torch.load(FILE, weights_only=False); D = [[*g] for _, g in pickle.load(open(env.ARC + "/data.pkl", "rb"))["train"]]
c = torch.load(env.RUN + "/tiny.epoch200.pt", map_location="cpu", weights_only=False); m = tt.TinyTransformer(build.build_checkpoint_config(c)); w = {k: v.float() if v.is_floating_point() else v for k, v in c["model_state"].items()}
m.load_state_dict({**w, **{"lists." + k: v for k, v in T["steps"].items()}, "lists.seen": torch.zeros((), dtype=torch.long)}); m.to(DEV).train(); s = m.lists
r = random.Random(3); picked = r.sample(range(len(D)), len(T["picked"])); assert picked == T["picked"]; q = lt.batch([D[t] for t in picked], r, lambda r: r.choice(D)[0][0], paste=True, half=WAY == "half")
def same(a, b, at=""):
    if isinstance(a, dict): return all(same(a[k], b[k], f"{at}.{k}") for k in a)
    ok = torch.equal(a, b) if torch.is_tensor(a) else a == b
    if not ok: print("  differs:", at)
    return ok
print(WAY, DEV, "the batch is the same tensor for tensor:", same(T["batch"], q), "| tokens read", len(q["alone"]["input_ids"]), "| cells asked", len(q["y"]))
for spare in [int(x) for x in os.environ.get("SPARES", "0,11,28").split(",")]:
    m.load_state_dict({**w, **{"lists." + k: v for k, v in T["steps"].items()}, "lists.seen": torch.zeros((), dtype=torch.long)})
    for t in T["runs"]:
        m.zero_grad(set_to_none=True); torch.manual_seed(11); b = ls.ready(ls.on(torch.device(DEV), q))
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"): l, v, h, parts = ls.losses(s, m, b, t["tries"], t["u"], spare=spare)
        l.backward(); g = {k: p.grad.cpu() for k, p in m.named_parameters() if p.grad is not None}; assert set(g) == set(t["grads"]), set(g) ^ set(t["grads"])
        off = max(float((g[k] - t["grads"][k]).norm() / t["grads"][k].norm().clamp(min=1e-12)) for k in g); s.after(v, h); all_ = (sum(float((g[k] - t["grads"][k]).square().sum()) for k in g) / sum(float(v_.square().sum()) for v_ in t["grads"].values())) ** .5
        print(f"  {spare} of 28 layers computed again, tries {t['tries']}: loss {float(l):.7f} trial {t['loss']:.7f} | over/own/foretell/guess", [f"{x:.6f}" for x in parts[:4].tolist()], "trial", [f"{x:.6f}" for x in t["parts"].tolist()], f"| same codes {torch.equal(h.cpu(), t['h'])} | relative difference of the whole gradient {all_:.1e}, of the worst tensor {off:.1e}, of the vectors {float((v.cpu() - t['v']).abs().max()):.1e} | codes after {float((s.codes.detach().cpu() - t['codes']).abs().max()):.1e} | marks right {int(parts[5])} empty {int(parts[6])} of {int(parts[9])}")
if DEV == "cuda": print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
