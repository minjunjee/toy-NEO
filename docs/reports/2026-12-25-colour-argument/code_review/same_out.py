import sys, time
from setup import *
args, (model, dataset, loader, *_ ) = built(sys.argv[1], d_model=96, n_heads=4, d_ff=192, batch_size=8, dropout=0.0, embedding_dropout=0.0, attention_dropout=0.0)
torch.cuda.set_per_process_memory_fraction(0.05); model.cuda().train(); out = []
move = lambda v: v.cuda() if torch.is_tensor(v) else v  # noqa: E731
for b in epoch(loader, 30, 6):
    model.zero_grad()
    with torch.autocast("cuda", torch.bfloat16): o = model(**{k: move(b[k]) for k in ("input_ids", "example_ids", "sep_indices", "positions_3d", "cu_seqlens", "max_seqlen", "dihedral_ids", "prefix_layout")}, compute_training_metrics=True)
    o["loss"].backward(); out.append(({k: v.detach().cpu() for k, v in o.items() if torch.is_tensor(v)}, {n: p.grad.cpu() for n, p in model.named_parameters() if p.grad is not None}))
torch.save(out, sys.argv[2])
