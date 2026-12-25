"""Edges: a sequence with no demonstration; what the checkpoint says when nothing was carried."""
import sys, tempfile, types
sys.path.insert(0, sys.argv[1] + "/src")
import torch, common, carried_programs as c
p = dict(input=[[1, 2]], output=[[2, 1]])
tokens, sep = common.encode_context([], p)
for share in (0.0, 1.0):
    try: print("no demonstration, share", share, c.renamed(tokens, sep, share, 0)[1])
    except Exception as e: print("no demonstration, share", share, type(e).__name__, e)
from setup import built
args, (model, dataset, loader, *_ ) = built(sys.argv[1], d_model=48, n_heads=4, d_ff=64)
import train; from pathlib import Path
dataset.argument_carry = 0.0                      # as in a data set that build.py's branch for task variations makes, which never sets it
with tempfile.TemporaryDirectory(dir=".") as t:
    train.maybe_save_model(model, dataset, Path("x"), Path(t) / "a.pt"); print("nothing carried, the checkpoint says", torch.load(Path(t) / "a.pt", weights_only=False)["argument"])
