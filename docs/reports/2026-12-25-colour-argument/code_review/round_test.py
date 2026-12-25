"""Evaluation rounds the colour embeddings to half precision and training does not. How often does that alone change a pick? Real embeddings of four finished networks, random questions and key matrices."""
import torch, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(4)
for run in ("neo-on-arc-base-s42", "neo-on-arc-base-s43", "neo-on-arc-rearc-s42", "neo-on-arc-rearc-spliced-off-s43"):
    try: e = torch.load(f"/data/minjun_dev/toy-NEO/runs_mdlarc/{run}-d384-e330/pretrain/tiny.pt", map_location="cpu", weights_only=False, mmap=True)["model_state"]["token_embedding.weight"][:10].float()
    except FileNotFoundError: print(run, "missing"); continue
    flips, n, moved = 0, 0, 0.0
    for _ in range(20):
        key, none, ask = torch.randn(384, 32) * 384 ** -0.5, torch.randn(1, 32), F.normalize(torch.randn(20000, 32), dim=-1)
        def pick(w):
            k = F.normalize(torch.cat((F.rms_norm(w, (384,)) @ key, none)), dim=-1); return (ask @ k.t()).argmax(1)
        flips += int((pick(e) != pick(e.bfloat16().float())).sum()); n += len(ask)
    c = F.normalize(e, dim=-1); off = (c @ c.t()).fill_diagonal_(0)
    print(f"{run}: {flips} of {n} picks differ after rounding ({100 * flips / n:.3f}%); largest cosine between two colours {float(off.max()):.2f}; lengths {float(e.norm(dim=1).min()):.2f} to {float(e.norm(dim=1).max()):.2f}")
