"""usage: cost.py <two grids a batch> <bank>   Tokens of real training batches of the base setting, on the CPU. Nothing is kept."""
import argparse, json, os, sys, time; sys.dont_write_bytecode = True
two, bank = sys.argv[1:3]; HERE = os.path.dirname(os.path.abspath(__file__)); E = "/data/minjun_dev/toy-NEO/arc/external"
os.environ.update(json.load(open(E + "/mdl_work/neo_on_arc_base_spliced_off_all6_s42/specs/neo/neo_on_arc_base_spliced_off_all6_s42.environment.json")), CUDA_VISIBLE_DEVICES="", MDLARC_NEO_BANK=bank, MDLARC_NEO_TWO_GRIDS=two)
from pathlib import Path; sys.path[:0] = [HERE + "/b/src", HERE]
import torch; torch.set_num_threads(4); torch.compile = lambda fn, **k: fn
import build
build.resolve_device = lambda *a, **k: torch.device("cpu"); E = Path(E)
spec = json.loads((E / "mdlARC/specs/data_squeeze/arc1_d384x6.json").read_text())
o = dict(spec["defaults"], epochs=330, seed=42, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, data_path=E / "mdl_work/neo_on_arc_base_s42/assets/challenges.json", num_workers=0)
model, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor
if hasattr(aug, "prepare_training_schedule"): aug.prepare_training_schedule(loader.batch_sampler)
aug.set_epoch(120); loader.batch_sampler.set_epoch(120); it = iter(loader); next(it)          # the first batch pays for compiling
got = {"ordinary": [0, 0, 0], "two grids": [0, 0, 0]}; biggest = 0; longest = 0; t0 = time.time()
for i, b in zip(range(100), it):
    cu, sep, z = b["cu_seqlens"].tolist(), b["sep_indices"].tolist(), b["positions_3d"].reshape(-1, 3)[:, 2]
    biggest = max(biggest, cu[-1])
    for s, (l, r) in enumerate(zip(cu, cu[1:])):
        k = got["two grids" if int(z[l:r].max()) >= 1000 else "ordinary"]; k[0] += 1; k[1] += r - l; k[2] += r - l - 1 - sep[s]; longest = max(longest, (r - l) if int(z[l:r].max()) >= 1000 else 0)
print(json.dumps(dict(two=two, bank=bank, batches=100, seconds_a_batch=round((time.time() - t0) / 100, 4), biggest_batch=biggest, longest_two_grid_sequence=longest, **{k: dict(sequences=v[0], tokens=v[1], after_separator=v[2]) for k, v in got.items()})))
