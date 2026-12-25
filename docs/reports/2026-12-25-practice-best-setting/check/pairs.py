"""CPU. How many of the demonstration pairs that move the running mean and the use of the codes belong to the questions? One epoch of the real loader."""
import argparse, json, os, sys; from pathlib import Path; sys.dont_write_bytecode = True
RUN = "neo_on_arc_rearc_all6_s42"; W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / RUN
os.environ.update(json.loads((W / f"specs/neo/{RUN}.environment.json").read_text()), CUDA_VISIBLE_DEVICES="", MDLARC_NEO_BANK="8", MDLARC_NEO_BANK_WEIGHT="0.5"); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tree/mdlARC_neo_bank_beside/src"))
import torch, build; torch.set_num_threads(4); build.resolve_device = lambda *a, **k: torch.device("cpu")
o = json.loads((W / f"specs/neo/{RUN}.json").read_text())["defaults"] | dict(d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, pin_memory=False, num_workers=8, data_path=W / "assets/challenges.json", rearc_data_path=W / "assets/rearc_challenges.json")
_, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor; aug.prepare_training_schedule(loader.batch_sampler); aug.set_epoch(5); loader.batch_sampler.set_epoch(5); rows, kept = [], []
for b in loader:
    p = b["prefix_layout"]["code_once_plan"]["added_pairs"]; cu = b["cu_seqlens"]; k = len(cu) - 1 - len(b["bank_kinds"]); a = cu.diff() - b["sep_indices"] - 1
    if len(kept) < 10: c = cu.tolist(); kept.append([(b["input_ids"][c[i]: c[i + 1]].clone(), b["positions_3d"][c[i]: c[i + 1]].clone(), int(b["sep_indices"][i]), "bank" if i >= k else "ordinary") for i in range(len(c) - 1)])
    rows.append([int(p.sum()), len(p), int(a[k:].sum()), int(a.sum())])
torch.save(kept, Path(__file__).resolve().parent / 'tmp/batches.pt'); r = torch.tensor(rows).double(); print("pairs of questions", int(r[:, 0].sum()), "of", int(r[:, 1].sum()), f"= {float(r[:, 0].sum() / r[:, 1].sum()):.3f} of all | a batch: {r[:, 0].mean():.1f} of {r[:, 1].mean():.1f} | answer tokens {float(r[:, 2].sum() / r[:, 3].sum()):.3f} of all")
