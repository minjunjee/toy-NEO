"""What the tests share: the loader of the finished run neo_on_arc_rearc_bank_all6_s42 as launch_run.py and train.py make it, on the CPU, and a small network on small files."""
import argparse, json, os, sys
from pathlib import Path
E = Path("/data/minjun_dev/toy-NEO/arc/external"); LIKE = "neo_on_arc_rearc_bank_all6_s" + os.environ.get("SEED", "42"); WORK = E / "mdl_work" / LIKE; POOL = "/data/minjun_dev/toy-NEO/arc/barc/packed"; HERE = Path(__file__).resolve().parent; OUT = HERE.parent / "out"
LOG = Path("/data/minjun_dev/toy-NEO/runs_mdlarc") / f"{LIKE}.log"
SPEC = json.load(open(WORK / f"specs/neo/{LIKE}.json"))["defaults"]
SMALL = dict(num_workers=0, pin_memory=False, d_model=64, n_heads=4, d_ff=128, n_layers=4, loop_iterations=6, loop_start_layer=1, loop_end_layer=3, num_task_embedding_latents=8, batch_size=8)
def switches(**more):
    for k in [k for k in os.environ if k.startswith("MDLARC_NEO_")]: del os.environ[k]
    os.environ.update(json.load(open(WORK / f"specs/neo/{LIKE}.environment.json")), **{k: str(v) for k, v in more.items()})
def further(n, ids="many.txt", **more): return dict(MDLARC_NEO_MORE=n, MDLARC_NEO_MORE_FROM=POOL, MDLARC_NEO_MORE_IDS=f"{POOL}/{ids}", **more)
def small_files(folder, tasks, generated, pairs=20):
    """the smallest tasks of the finished run and the smallest RE-ARC ones with a few pairs; made once"""
    folder = Path(folder); a, b = folder / "challenges.json", folder / "rearc_challenges.json"
    if not b.exists():
        folder.mkdir(parents=True, exist_ok=True); cells = lambda t: sum(len(g) * len(g[0]) for p in t["train"] for g in (p["input"], p["output"])); t = json.load(open(WORK / "assets/challenges.json")); a.write_text(json.dumps({k: t[k] for k in sorted(t, key=lambda k: cells(t[k]))[:tasks]}))
        t = {k: {**v, "train": v["train"][:pairs]} for k, v in json.load(open(WORK / "assets/rearc_challenges.json")).items()}; b.write_text(json.dumps({k: t[k] for k in sorted(t, key=lambda k: cells(t[k]))[:generated]}))
    return dict(data_path=a, rearc_data_path=b)
def cpu(tt, build):
    """packed attention computed a segment at a time, in any precision"""
    import torch, torch.nn.functional as F
    def by_segment(self, queries, keys, values, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p, is_causal):
        parts, q, k, v = [], queries, keys, values
        for a, b, c, d in zip(cu_seqlens_q[:-1].tolist(), cu_seqlens_q[1:].tolist(), cu_seqlens_k[:-1].tolist(), cu_seqlens_k[1:].tolist()):
            mask = torch.arange(d - c)[None] <= torch.arange(b - a)[:, None] + (d - c) - (b - a) if is_causal else None
            parts.append(F.scaled_dot_product_attention(q[a:b].transpose(0, 1)[None], k[c:d].transpose(0, 1)[None], v[c:d].transpose(0, 1)[None], attn_mask=mask, dropout_p=dropout_p)[0].transpose(0, 1))
        return torch.cat(parts)
    tt.MultiHeadSelfAttention._apply_varlen_flash_attention = by_segment
    tt.MultiHeadSelfAttention._has_selected_varlen_flash_attention = tt.TinyTransformer._has_varlen_flash_attention = lambda self: True
    build.resolve_device = lambda *a, **k: torch.device("cpu")
def made(tree, **options):
    """(model, dataset, loader, batches of every epoch, args) as train._train_single_model has them before its first epoch"""
    import torch, build, train
    args = argparse.Namespace(**{**SPEC, "checkpoint_path": None, **options}); model, ds, loader, *_ = build.build_model_and_data(args)
    loader.batch_sampler.drop_last = True; loader.augmentor.prepare_training_schedule(loader.batch_sampler); lengths = []
    for e in range(args.epochs): loader.batch_sampler.set_epoch(e); lengths.append(train._full_accumulation_minibatches(len(loader), args.gradient_accumulation_steps))
    return model, ds, loader, lengths, args
def quiet(more_tasks, ds, lengths, accumulation, seed):
    """more_tasks.further without loader processes"""
    import torch
    f = more_tasks.further(ds, lengths, accumulation, seed); f.loader = torch.utils.data.DataLoader(f.dataset, batch_size=None, sampler=f.sampler, generator=torch.Generator()); return f
def segments(b):
    """the sequences of a batch: (tokens, separator, turn)"""
    cu = b["cu_seqlens"].tolist(); return [(b["input_ids"][cu[i]:cu[i + 1]], int(b["sep_indices"][i]), int(b["dihedral_ids"][i])) for i in range(len(cu) - 1)]
