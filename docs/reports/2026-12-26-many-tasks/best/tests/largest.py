"""CPU. SEED=<s> python -B largest.py <tree> <epochs>: tokens of the ordinary and of the practised questions of every batch: the largest of each and together, and with the largest practice that any batch had"""
import sys; sys.dont_write_bytecode = True
import harness as H, re
tree, epochs = sys.argv[1], [int(e) for e in sys.argv[2].split(",")]; H.switches(); sys.path.insert(0, tree + "/src")
import torch, build; torch.set_num_threads(4); build.resolve_device = lambda *a, **k: torch.device("cpu")
bank = [l.split("right_by_kind=")[1] for l in open(H.LOG) if l.startswith("bank epoch=")]
model, ds, loader, lengths, args = H.made(tree, data_path=H.WORK / "assets/challenges.json", rearc_data_path=H.WORK / "assets/rearc_challenges.json", num_workers=8, pin_memory=False, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8)
rows = []
for e in epochs:
    if e % 30 == 0 and rows: print(e, max(rows)[:1], max(r[0] + r[1] for r in rows), flush=True)
    ds.bank_counts.zero_()
    for b in bank[:e]: ds.bank_counts.mul_(0.5).add_(torch.tensor([[int(x) for x in p.split("/")] for p in b.split(",")], dtype=torch.double).T)
    loader.augmentor.set_epoch(e); loader.batch_sampler.set_epoch(e)
    for i, b in enumerate(loader):
        if i >= lengths[e]: break
        n = len(b["cu_seqlens"]) - 1 - len(b["bank_kinds"]); rows.append((int(b["cu_seqlens"][n]), int(b["cu_seqlens"][-1] - b["cu_seqlens"][n]), e + 1, i))
a, p, t = max(rows), max(rows, key=lambda r: r[1]), max(rows, key=lambda r: r[0] + r[1]); print(f"{len(epochs)} epochs, {len(rows)} batches: most ordinary tokens {a}, most practised {p}, largest together {sum(t[:2])} {t}; the bound: {a[0] + p[1]}")
