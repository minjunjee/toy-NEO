"""CPU. Batches of a run's own loader, sequence by sequence with the group each belongs to, for grad_share.py.    grad_batches.py <run, for its settings and data> <src> <questions a batch, 0: as the run> <batches> <out folder> <epoch> ..."""
import argparse, json, os, sys; from pathlib import Path; sys.dont_write_bytecode = True
run, src, n, many, out, epochs = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]), [int(e) for e in sys.argv[6:]]
W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / run; env = json.loads((W / f"specs/neo/{run}.environment.json").read_text()); os.environ.update(env, CUDA_VISIBLE_DEVICES="", **({"MDLARC_NEO_BANK": str(n)} if n else {}))
sys.path.insert(0, str(src)); import torch, build, common; torch.set_num_threads(4); build.resolve_device = lambda *a, **k: torch.device("cpu")
spec = json.loads((W / f"specs/neo/{run}.json").read_text()); A = W / "assets"
o = dict(spec["defaults"], d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, num_workers=4, pin_memory=False, data_path=A / "challenges.json", rearc_data_path=A / "rearc_challenges.json" if (A / "rearc_challenges.json").exists() else None)
_, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor
if hasattr(aug, "prepare_training_schedule"): aug.prepare_training_schedule(loader.batch_sampler)
for e in epochs:
    aug.set_epoch(e); loader.batch_sampler.set_epoch(e); got = []
    for number, b in enumerate(loader):
        if number == many: break
        cu = b["cu_seqlens"].tolist(); m = len(cu) - 1; layout = b["prefix_layout"]["code_once_plan"]["exec_layout"]; rows = b["prefix_layout"]["code_once_plan"]["exec_rows"]; group = ["ordinary"] * m
        for name in ("added", "practice"):
            if name in layout:
                for i in torch.bucketize(rows[layout[name]], torch.tensor(cu[1:]), right=True).unique().tolist(): group[i] = "bank" if "bank_kinds" in b else name
        if "bank_kinds" not in b and int(env.get("MDLARC_NEO_BANK", 0)): group[-int(env["MDLARC_NEO_BANK"]):] = ["bank"] * int(env["MDLARC_NEO_BANK"])
        got.append([(b["input_ids"][s:t].clone(), b["positions_3d"][s:t].clone(), int(sep), g) for s, t, sep, g in zip(cu, cu[1:], b["sep_indices"].tolist(), group)])
    torch.save(got, out / f"{run}-{n}-{e}.pt"); print(run, e, len(got), "batches", {g: sum(x[3] == g for b in got for x in b) for g in ("ordinary", "added", "practice", "bank")}, flush=True)
