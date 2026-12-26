"""(b) CPU. python -B b_kinds.py <tree> <epochs>: how far the practised questions hang on what a network has right. Whole epochs of seed 42, once with the shares of its finished run and once with those the finished run of seed 43 had by then: which questions are the same?"""
import sys, re; sys.dont_write_bytecode = True
import harness as H
tree, epochs = sys.argv[1], [int(e) for e in sys.argv[2].split(",")]; H.switches(); sys.path.insert(0, tree + "/src")
import torch, build; torch.set_num_threads(4); build.resolve_device = lambda *a, **k: torch.device("cpu")
def counts(log, e):
    kept = torch.zeros(2, 27, dtype=torch.double)
    for l in [l for l in open(log) if l.startswith("bank epoch=")][:e]: kept.mul_(0.5).add_(torch.tensor([[int(x) for x in p.split("/")] for p in l.split("right_by_kind=")[1].split(",")], dtype=torch.double).T)
    return kept
model, ds, loader, lengths, args = H.made(tree, data_path=H.WORK / "assets/challenges.json", rearc_data_path=H.WORK / "assets/rearc_challenges.json", num_workers=8, pin_memory=False, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8)
for e in epochs:
    got = []
    for log in (H.LOG, str(H.LOG).replace("_s42", "_s43")):
        ds.bank_counts.copy_(counts(log, e)); loader.augmentor.set_epoch(e); loader.batch_sampler.set_epoch(e); a, b = [], []
        for i, x in enumerate(loader):
            if i >= lengths[e]: break
            s = [t.numpy().tobytes() for t, *_ in H.segments(x)]; m = len(s) - len(x["bank_kinds"]); a += s[:m]; b += s[m:]
        got.append((a, b))
    print(f"epoch {e + 1}: ordinary questions the same {sum(x == y for x, y in zip(got[0][0], got[1][0]))} of {len(got[0][0])}, practised {sum(x == y for x, y in zip(got[0][1], got[1][1]))} of {len(got[0][1])}", flush=True)
