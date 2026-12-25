"""usage: dump.py <tree/src> <out.pt> <two grids switch, - for unset> <bank> <all|step>   What the source of a tree gives in the base setting, on the CPU: the real training loader, a training step, evaluation prompts, decoding."""
import argparse, json, os, sys, time; sys.dont_write_bytecode = True
src, out, two, bank, read = sys.argv[1:6]; HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.update(json.load(open("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_all6_s42/specs/neo/neo_on_arc_base_spliced_off_all6_s42.environment.json")), CUDA_VISIBLE_DEVICES="", MDLARC_NEO_BANK=bank, MDLARC_NEO_PROGRAM_READ=read)
os.environ.pop("MDLARC_NEO_TWO_GRIDS", None)
if two != "-": os.environ["MDLARC_NEO_TWO_GRIDS"] = two
from pathlib import Path; sys.path[:0] = [src, HERE]
import torch; torch.set_num_threads(4); torch.compile = lambda fn, **k: fn
import build, common, evaluate, tinytransformer as tt, stand_in
build.resolve_device = lambda *a, **k: torch.device("cpu"); E = Path("/data/minjun_dev/toy-NEO/arc/external"); got = {}; t0 = time.time()
spec = json.loads((E / "mdlARC/specs/data_squeeze/arc1_d384x6.json").read_text())
o = dict(spec["defaults"], epochs=330, seed=42, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None, data_path=E / "mdl_work/neo_on_arc_base_s42/assets/challenges.json", num_workers=0)
model, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor
if hasattr(aug, "prepare_training_schedule"): aug.prepare_training_schedule(loader.batch_sampler)
if two not in ("-", "0"): ds.two_grids = 0                                       # the switch is on, no step is added: what an ordinary sequence becomes
aug.set_epoch(120); loader.batch_sampler.set_epoch(120); batches = []
for i, b in enumerate(loader):
    if i == 40: break
    batches.append(b)
got["batches"] = batches; got["weights"] = {k: v.clone() for k, v in model.state_dict().items()}; got["tables"] = {k: v.clone() for k, v in model.blocks[0].attention.rope.named_buffers()}
print("batches", len(batches), "sequences", sum(len(b["cu_seqlens"]) - 1 for b in batches), "tokens", sum(int(b["cu_seqlens"][-1]) for b in batches), round(time.time() - t0), "s", flush=True)
b = min(batches, key=lambda b: int(b["cu_seqlens"][-1])); keys = ("input_ids", "example_ids", "dihedral_ids", "sep_indices", "positions_3d", "cu_seqlens", "max_seqlen", "prefix_layout")
stand_in.install(tt, model); model.train()                                         # dropout as in training, from one seed
torch.manual_seed(5); r = model(**{k: b[k] for k in keys if k in b}, compute_training_metrics=True); r["loss"].backward()
got["step"] = {k: v.detach() for k, v in r.items() if isinstance(v, torch.Tensor)}; got["gradients"] = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
print("training step on", int(b["cu_seqlens"][-1]), "tokens, loss", float(r["loss"]), "gradients", len(got["gradients"]), round(time.time() - t0), "s", flush=True)
model.eval()
ds = common.ARCExampleDataset(Path(o["data_path"]), splits=("test",), attention_pattern="pair_group", inference_demo_policy="leave_one_out", augmentation_sampling_mode="context_palette", seed=42, max_augments=80)
attempts = evaluate._build_inference_attempts(ds, "test", sorted(ds.test_pairs_by_task)[:120], None, 4, True); assert attempts; asked = sorted(attempts, key=lambda a: len(a.prompt))[:24]
got["prompts"] = [(a.task_id, a.pair_index, a.prompt, a.positions, a.dihedral_index, a.color_mapping) for a in attempts]
got["decoded"] = evaluate.batched_greedy_generate(model, [a.prompt for a in asked], [a.task_embedding_ids for a in asked], torch.device("cpu"), max_new_tokens=60, cached_positions=[a.positions for a in asked], dihedral_ids=[a.dihedral_index for a in asked], temperature=0.0)
pre = evaluate._prefill_prompts(model, [a.prompt for a in asked], [a.task_embedding_ids for a in asked], torch.device("cpu"), max_new_tokens=60, dihedral_ids=[a.dihedral_index for a in asked])
got["prefill"] = dict(logits=pre.outputs["logits"], keys=list(pre.outputs["past_key_values"]), demo=pre.prompt_demo_mask, cross=pre.prompt_cross_mask, state=pre.initial_state)
print("prompts", len(attempts), "decoded", len(asked), round(time.time() - t0), "s")
torch.save(got, out)
