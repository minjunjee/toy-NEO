"""timing.py <updates> <GiB at most> [HALF=0|1 ROOM=<tokens, as list_tasks unless set; 1: all layers computed again> TASKS=24 in the environment]   the questions of the two steps alone, network and weights of epoch 200 of MANY: seconds and memory of an update (forward, tries, backward).
Tokens: those that go through the network with a gradient, which is what the memory is made of. TASKS below 24: a part of the usual update, to find the memory of a token on a card that is not free."""
import env, sys, time, os; import torch, numpy as np
torch.cuda.set_per_process_memory_fraction(float(sys.argv[2]) * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
import build, list_steps as ls, list_tasks as lt, tinytransformer as tt; N = int(sys.argv[1]); dev = torch.device("cuda")
lt.ROOM = int(os.environ.get("ROOM", lt.ROOM)); c = torch.load(env.RUN + "/tiny.epoch200.pt", map_location="cpu", weights_only=False); m = tt.TinyTransformer(build.build_checkpoint_config(c)); w = c["model_state"]; m.lists.begin(w["program.read"], w["program.write"]); m.load_state_dict({**{k: v for k, v in m.state_dict().items() if k.startswith("lists.")}, **w}); m.to(dev).train()
D = lt.ListTasks(questions=int(os.environ.get("TASKS", 24)) * 2 * 85, updates=85, seed=42, file=env.INDEX); L = lt.Listed(D, 200, 330, workers=4); L.start(230, 85, m, dev); T = {0: [], 1: []}; R = []; inner = lt.losses
def counted(steps, model, b, *a, **k):
    plan = lambda q: q["prefix_layout"]["code_once_plan"]; R.append([len(plan(b["alone"])["demo_rows"]) + (len(plan(b["half"])["demo_rows"]) if "half" in b else 0), 3 * len(plan(b["bare"])["exec_rows"])]); return inner(steps, model, b, *a, **k)
lt.losses = counted; first = torch.cuda.memory_allocated()
out = 0
for i in range(N):
    m.zero_grad(set_to_none=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    try: L.update(True)
    except torch.OutOfMemoryError: R.pop(); out += 1; L.at += 1; continue                              # a small limit beside a training: only the updates that fit are counted
    torch.cuda.synchronize(); T[L.done % 2].append(time.time() - t); L.after(); R[-1].append((torch.cuda.max_memory_allocated() - first) / 2**30)
f = lambda v: f"{np.mean(v[2:]):.3f} s (median {np.median(v[2:]):.3f}, slowest {max(v[2:]):.3f})"; R = np.array(R); n = R[:, :2].sum(1); s, z = np.polyfit(n, R[:, 2], 1)
print(f"HALF={ls.HALF} states kept for {lt.ROOM} tokens, {D.tasks} tasks an update, {N} updates, {out} of them did not fit: with tries {f(T[1])}, without {f(T[0])}, waited {L.waited:.1f} s; peak {R[:, 2].max():.2f} GiB over the weights at {int(n[R[:, 2].argmax()])} tokens; "
      f"tokens an update {n.mean():.0f} (most {n.max():.0f}; reading {R[:, 0].mean():.0f}, steps {R[:, 1].mean():.0f}); memory = {z:.2f} GiB + {s * 1024 * 1000:.1f} MiB a thousand tokens; at 59116 tokens {z + s * 59116:.1f}, at 92751 {z + s * 92751:.1f} GiB; reserved {torch.cuda.max_memory_reserved() / 2**30:.2f}"); print(L.report())
