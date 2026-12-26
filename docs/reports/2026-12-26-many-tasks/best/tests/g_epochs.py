"""CPU. python -B g_epochs.py <tree> <epochs of the whole run>: the figures of the log's line "bank epoch=1" for a training of so many epochs, from the loader alone: they hang on the length of the training (the colours are planned over all of its epochs), in the original code too"""
import sys; sys.dont_write_bytecode = True
import harness as H
tree, epochs = sys.argv[1], int(sys.argv[2]); H.switches(); sys.path.insert(0, tree + "/src")
import torch, build; torch.set_num_threads(4); build.resolve_device = lambda *a, **k: torch.device("cpu")
model, ds, loader, lengths, args = H.made(tree, data_path=H.WORK / "assets/challenges.json", rearc_data_path=H.WORK / "assets/rearc_challenges.json", num_workers=8, pin_memory=False, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, epochs=epochs)
loader.augmentor.set_epoch(0); loader.batch_sampler.set_epoch(0); tokens = theirs = pairs = 0
for i, b in enumerate(loader):
    if i >= lengths[0]: break
    long = b["cu_seqlens"].diff() - b["sep_indices"] - 1; tokens += int(long[len(long) - len(b["bank_kinds"]):].sum()); p = b["prefix_layout"]["code_once_plan"]["added_pairs"]; theirs += int(p.sum()); pairs += len(p)
print(f"{tree.rstrip('/').split('/')[-1]}, {epochs} epochs: bank epoch=1 tokens={tokens} pairs={theirs}/{pairs}")
