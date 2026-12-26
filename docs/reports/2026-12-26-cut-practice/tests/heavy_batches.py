"""heavy_batches.py <src> <folder with the results of batch_sizes.py, new*.json> <out.pt>: the heaviest batches of all 330 epochs, built by the run's own loader, the lightest first, and at the end six of them with 16 questions instead of 12. For memory.sh."""
import argparse, glob, json, os, sys; sys.dont_write_bytecode = True
E = "/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42"; src, sizes, out = sys.argv[1:4]
os.environ.update(json.load(open(E + "/specs/neo/neo_on_arc_rearc_bank_all6_s42.environment.json")), CUDA_VISIBLE_DEVICES="", MDLARC_NEO_BANK="12")
from pathlib import Path; sys.path.insert(0, src)
import torch, build; torch.set_num_threads(6)
build.resolve_device = lambda *a, **k: torch.device("cpu"); spec = json.load(open(E + "/specs/neo/neo_on_arc_rearc_bank_all6_s42.json"))
o = dict(spec["defaults"], epochs=330, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, data_path=Path(E) / "assets/challenges.json", num_workers=0, rearc_data_path=Path(E) / "assets/rearc_challenges.json")
_, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor
if hasattr(aug, "prepare_training_schedule"): aug.prepare_training_schedule(loader.batch_sampler)
R = [r for f in glob.glob(sizes + "/new*.json") for r in json.load(open(f))]; total = lambda r: r[2] + r[3]  # noqa: E731
pick = {tuple(r) for v in (sorted(R, key=lambda r: -total(r))[:24], sorted(R, key=lambda r: -r[2])[:10], sorted(R, key=lambda r: -r[3])[:4], [r for r in R if r[0] == 1 and r[1] < 8]) for r in v}; kept, made = [], {}
def build_(r):
    aug.set_epoch(r[0] - 1); loader.batch_sampler.set_epoch(r[0] - 1); rows = made.setdefault(r[0], list(loader.batch_sampler))[r[1]]; return loader.collate_fn([ds[i] for i in rows])
for r in sorted(pick, key=total):
    x = build_(r); assert int(x["cu_seqlens"][-1]) == total(r), (r, int(x["cu_seqlens"][-1])); kept.append(((*r, 12), x))
ds.bank = 16
for r in sorted(pick, key=lambda r: -total(r))[:6]: x = build_(r); kept.append(((r[0], r[1], r[2], int(x["cu_seqlens"][-1]) - r[2], r[4], 16), x))
torch.save(kept, out); print(len(kept), "batches, as large as in the count; the largest of 12 questions", max(total(r) for r in pick), "tokens, with 16", max(total(k) for k, _ in kept if k[5] == 16))
