import sys, time
from setup import *
args, (model, dataset, loader, *_ ) = built(sys.argv[1], d_model=48, n_heads=4, d_ff=64)
for share in (0.0, 1.0, 0.0, 1.0):
    dataset.argument_carry = share; it = epoch(loader, 9, 25); next(it); t = time.time(); n = sum(1 for _ in it); print(f"carry {share:g}: {1000 * (time.time() - t) / n:.0f} ms a batch of 32 on one core")
