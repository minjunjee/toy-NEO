"""tests/batch_sizes.py <src> <questions a batch> <seed> <first epoch> <last epoch> <out.json>: tokens of every training batch of these epochs, built by the run's own loader on the processor. For the bound of the memory."""
import argparse, json, os, sys, time; sys.dont_write_bytecode = True
E = "/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42"; src, n, seed, a, b, out = sys.argv[1:7]
os.environ.update(json.load(open(E + "/specs/neo/neo_on_arc_rearc_bank_all6_s42.environment.json")), CUDA_VISIBLE_DEVICES="", MDLARC_NEO_BANK=n)
from pathlib import Path; sys.path.insert(0, src)
import torch, build; torch.set_num_threads(1)
build.resolve_device = lambda *a, **k: torch.device("cpu")
spec = json.load(open(E + "/specs/neo/neo_on_arc_rearc_bank_all6_s42.json"))
o = dict(spec["defaults"], epochs=330, seed=int(seed), d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, data_path=Path(E) / "assets/challenges.json", num_workers=0, rearc_data_path=Path(E) / "assets/rearc_challenges.json")
_, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor
if hasattr(aug, "prepare_training_schedule"): aug.prepare_training_schedule(loader.batch_sampler)
rows = []
for e in range(int(a) - 1, int(b)):
    aug.set_epoch(e); loader.batch_sampler.set_epoch(e); t = time.time()
    for i, x in enumerate(loader):
        c = x["cu_seqlens"].tolist(); k = len(c) - 1 - int(n); rows.append((e + 1, i, c[k], c[-1] - c[k], max(q - p for p, q in zip(c, c[1:]))))
    print("epoch", e + 1, "batches", i + 1, "most tokens", max(r[2] + r[3] for r in rows if r[0] == e + 1), round(time.time() - t), "s", flush=True)
json.dump(rows, open(out, "w"))          # epoch, batch, ordinary tokens, practice tokens, longest sequence
