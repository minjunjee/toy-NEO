"""Shared by my tests: the base run's data and settings through the tree's own build function, on the CPU, with a small network."""
import argparse, json, sys
from pathlib import Path
import torch
W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work")
def built(src, run="neo_on_arc_base_s42", device="cpu", **more):
    sys.path.insert(0, str(Path(src) / "src"))
    import build
    build.resolve_device = lambda *a, **k: torch.device(device)
    spec = json.loads((W / run / f"specs/neo/{run}.json").read_text())
    options = dict(spec["defaults"], epochs=330, checkpoint_path=None, num_workers=0, pin_memory=False, data_path=W / run / "assets/challenges.json", save_path=None, num_task_embedding_latents=8,
                   **({"rearc_data_path": W / run / "assets/rearc_challenges.json"} if (W / run / "assets/rearc_challenges.json").exists() else {}))
    options.update(more)
    torch.manual_seed(0)
    args = argparse.Namespace(**options)
    return args, build.build_model_and_data(args)
def epoch(loader, e, many=10 ** 9):
    loader.augmentor.prepare_training_schedule(loader.batch_sampler); loader.augmentor.set_epoch(e); loader.batch_sampler.set_epoch(e)
    for k, b in zip(range(many), loader): yield b
