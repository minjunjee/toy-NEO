"""share.py <run> <tree>   Answer tokens of the ordinary and of the added sequences in 60 real batches at epoch 120 of a finished run, on the CPU."""
import argparse, json, os, sys; sys.dont_write_bytecode = True
run, tree = sys.argv[1:3]; E = "/data/minjun_dev/toy-NEO/arc/external"
os.environ.update(json.load(open(f"{E}/mdl_work/{run}/specs/neo/{run}.environment.json")), CUDA_VISIBLE_DEVICES=""); sys.path.insert(0, f"{E}/{tree}/src")
from pathlib import Path
import torch; torch.set_num_threads(4); torch.compile = lambda fn, **k: fn
import build
build.resolve_device = lambda *a, **k: torch.device("cpu"); E = Path(E); spec = json.loads((E / "mdlARC/specs/data_squeeze/arc1_d384x6.json").read_text())
o = dict(spec["defaults"], epochs=330, seed=42, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, data_path=E / "mdl_work/neo_on_arc_base_s42/assets/challenges.json", num_workers=0)
model, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor
if hasattr(aug, "prepare_training_schedule"): aug.prepare_training_schedule(loader.batch_sampler)
aug.set_epoch(120); loader.batch_sampler.set_epoch(120); a = [0, 0]; n = [0, 0]; L = [0, 0]; big = []
for i, b in zip(range(60), loader):
    cu, sep = b["cu_seqlens"].tolist(), b["sep_indices"].tolist(); big.append(cu[-1])
    for s, (l, r) in enumerate(zip(cu, cu[1:])): k = s >= 32; a[k] += r - l - 1 - sep[s]; n[k] += 1; L[k] += r - l
w = float(os.environ.get("MDLARC_NEO_PRACTICE_WEIGHT", 1)) if float(os.environ.get("MDLARC_NEO_PRACTICE", 0)) else 1.0
print(run, "sequences", n, "tokens", L, "answer tokens a batch", [round(x / 60) for x in a], "weight of an added token", w, "| ordinary share of the answers' loss weight", round(a[0] / (a[0] + w * a[1]), 3), "biggest batch", max(big))
