"""CPU. Batches of real epochs from a source folder, through the run's own loader.   batches.py <src> <questions, 0: the control's switches alone> <out.npz> <epoch> ..
Kept: one digest for every ORDINARY sequence with its place in the batch (tokens, positions, separator, orientation, task, split), and every added question whole."""
import argparse, hashlib, json, os, sys, time; from pathlib import Path; sys.dont_write_bytecode = True
src, n, out, epochs = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), [int(e) for e in sys.argv[4:]]
RUN = "neo_on_arc_rearc_all6_s42"; W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / RUN
os.environ.update(json.loads((W / f"specs/neo/{RUN}.environment.json").read_text()), CUDA_VISIBLE_DEVICES="", **({"MDLARC_NEO_BANK": str(n), "MDLARC_NEO_BANK_WEIGHT": "0.5"} if n else {}))
sys.path.insert(0, str(src)); import numpy as np, torch, build
torch.set_num_threads(4); build.resolve_device = lambda *a, **k: torch.device("cpu")
o = json.loads((W / f"specs/neo/{RUN}.json").read_text())["defaults"] | dict(d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, pin_memory=False, data_path=W / "assets/challenges.json", rearc_data_path=W / "assets/rearc_challenges.json")
t = time.time(); _, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor; aug.prepare_training_schedule(loader.batch_sampler)
print("built", round(time.time() - t), "s, workers", loader.num_workers, "batches", len(loader), flush=True); rows, added, rng = [], [], np.random.default_rng(1)
for e in epochs:
    if n: right = torch.tensor(rng.random(27)); ds.bank_counts.copy_(torch.stack([right * 200, torch.full((27,), 200.0, dtype=torch.double)])); share = 1.1 - right; share = (share / share.sum()).tolist()
    t = time.time(); aug.set_epoch(e); loader.batch_sampler.set_epoch(e)
    for j, b in enumerate(loader):
        cu, many = b["cu_seqlens"].tolist(), len(b["bank_kinds"]) if "bank_kinds" in b else 0; k = len(cu) - 1 - many
        for i in range(k):
            s = slice(cu[i], cu[i + 1]); h = hashlib.sha256(json.dumps([b["task_ids"][i], b["splits"][i], bool(b["has_output"][i]), int(b["sep_indices"][i]), int(b["dihedral_ids"][i]), b["example_ids"][i].tolist()]).encode())
            for v in (b["input_ids"], b["positions_3d"]): h.update(v[s].numpy().tobytes())
            rows.append((e, j, i, cu[i + 1] - cu[i], h.hexdigest()))
        for i in range(many):
            s = slice(cu[k + i], cu[k + i + 1]); added.append(dict(epoch=e, batch=j, kind=int(b["bank_kinds"][i]), turned=int(b["dihedral_ids"][k + i]), sep=int(b["sep_indices"][k + i]), tokens=b["input_ids"][s].tolist(), beside=b["task_ids"][i], positions=hashlib.sha256(b["positions_3d"][s].numpy().tobytes()).hexdigest()))
    print("epoch", e, len(rows), "sequences so far,", len(added), "questions", round(time.time() - t), "s", flush=True)
    if n: added.append(dict(epoch=e, share=share))
out.write_text(json.dumps(dict(rows=rows, added=added)))
