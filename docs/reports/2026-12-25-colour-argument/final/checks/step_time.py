"""Seconds of a forward and backward pass at the real width on real batches of the base setting, 3 sequences each and at most 4,500 tokens, not compiled; the switches from the environment. step_time.py <tree>"""
import sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "review"))
from setup import *
args, (model, dataset, loader, *_ ) = built(sys.argv[1], batch_size=3, num_task_embedding_latents=3072)
torch.cuda.set_per_process_memory_fraction(0.055); model.cuda().train(); batches = [b for b in epoch(loader, 9, 60) if len(b["input_ids"]) <= 4500]      # larger ones do not fit in 5 GiB; torch.manual_seed(0)
move = lambda v: v.cuda() if torch.is_tensor(v) else v  # noqa: E731
times = []
for turn in range(2):
    for b in batches:
        torch.cuda.synchronize(); t = time.time(); model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16): o = model(**{k: move(b[k]) for k in ("input_ids", "example_ids", "sep_indices", "positions_3d", "cu_seqlens", "max_seqlen", "dihedral_ids", "prefix_layout")})
        o["loss"].backward(); torch.cuda.synchronize(); times.append(time.time() - t)
import common
times = times[len(batches):]; print(f"{common.GROUP_SEQUENCE_FORMAT[-34:]}: {1000 * sum(times) / len(times):.1f} ms a pass, median {1000 * sorted(times)[len(times) // 2]:.1f}, {sum(len(b['input_ids']) for b in batches)} tokens in {len(batches)} batches, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.3f} GiB")
