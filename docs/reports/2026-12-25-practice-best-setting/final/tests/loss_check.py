"""GPU. Is the ordinary part of the loss, and its gradient, what it was?   loss_check.py run <src> <questions 0|3> <weight> <out.pt> [reversed]   then   loss_check.py compare <folder>
The control's network at epoch 50, dropout off, the four shortest ordinary sequences of a real batch and three questions beside them."""
import json, os, sys; from pathlib import Path; sys.dont_write_bytecode = True
import torch
if sys.argv[1] == "compare":
    d = {f.stem: torch.load(f) for f in Path(sys.argv[2]).glob("*.pt")}; far = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
    for n, v in d.items(): print(f"{n:22}", {k: round(x, 6) for k, x in v["parts"].items()})
    c = d["control"]["ordinary"]; print("the control twice", f"{far(d['again']['ordinary'], c):.1e}", "| mine without questions against the control", f"{far(d['mine0']['ordinary'], c):.1e}", "| ordinary parts of the loss with questions beside them, largest difference", max(abs(d["mine3"]["parts"][k] - d["control"]["parts"][k]) / d["control"]["parts"][k] for k in ("output_loss", "mtp_loss", "loop_exit_loss", "code_loss")))
    print("gradient of the ordinary part: the control's batch in another order", f"{far(d['reversed']['ordinary'], c):.1e}", "| mine with questions beside it", f"{far(d['mine3']['ordinary'], c):.1e}", "| size of the questions' own gradient beside it", round(float(d["mine3"]["added"].norm() / c.norm()), 2))
    print("whole gradient against ordinary + added", f"{far(d['mine3']['whole'], d['mine3']['ordinary'] + d['mine3']['added']):.1e}", "| added at weight 1 against twice that at 0.5", f"{far(d['mine3w1']['added'], 2 * d['mine3']['added']):.1e}"); sys.exit()
src, n, weight, out = sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]; RUN = "neo_on_arc_rearc_all6_s42"; D = Path("/data/minjun_dev/toy-NEO")
os.environ.update(json.loads((D / f"arc/external/mdl_work/{RUN}/specs/neo/{RUN}.environment.json").read_text()), **({"MDLARC_NEO_BANK": str(n), "MDLARC_NEO_BANK_WEIGHT": weight} if n else {}))
sys.path.insert(0, src); import common, tinytransformer as tt; from build import build_checkpoint_config
torch.cuda.set_per_process_memory_fraction(0.065); saved = torch.load(D / f"runs_mdlarc/{RUN.replace('_', '-')}-d384-e330/pretrain/tiny.epoch050.pt", map_location="cpu", weights_only=False)
cfg = build_checkpoint_config(saved); cfg.dropout = cfg.embedding_dropout = cfg.attention_dropout = 0.0; model = tt.TinyTransformer(cfg); model.load_state_dict(saved["model_state"]); model.cuda().train(); assert all(m.p == 0 for m in model.modules() if isinstance(m, torch.nn.Dropout))
batch = torch.load(Path(__file__).parent / f"grad/{RUN}-8-50.pt", weights_only=False)[0]; pick = lambda g, k: sorted((s for s in batch if s[3] == g), key=lambda s: len(s[0]))[:k]  # noqa: E731
seqs = pick("ordinary", 4)[:: -1 if "reversed" in sys.argv else 1] + pick("bank", n); ids = torch.cat([s[0] for s in seqs]); cu = torch.tensor([0] + [len(s[0]) for s in seqs]).cumsum(0).int(); sep = torch.tensor([s[2] for s in seqs], dtype=torch.int32)
layout = common.packed_prefix_layout_for_batch(ids, cu, sep, "pair_group")
if n: plan = layout["code_once_plan"]; plan["exec_layout"]["added"] = plan["exec_rows"] >= int(cu[4]); plan["added_pairs"] = plan["pair_sequence"] >= 4
move = lambda v: {k: move(x) for k, x in v.items()} if isinstance(v, dict) else v.cuda() if torch.is_tensor(v) else v  # noqa: E731
with torch.autocast("cuda", torch.bfloat16): r = model(input_ids=ids.cuda(), example_ids=torch.zeros((len(seqs), 2), dtype=torch.int32).cuda(), dihedral_ids=torch.zeros(len(seqs), dtype=torch.int32).cuda(), sep_indices=sep.cuda(), positions_3d=torch.cat([s[1] for s in seqs]).cuda(), cu_seqlens=cu.cuda(), max_seqlen=int(cu.diff().max()), prefix_layout=move(layout))
ps = [p for p in model.parameters() if p.requires_grad]; gradient = lambda x: torch.cat([(torch.zeros_like(p) if g is None else g).float().flatten() for g, p in zip(torch.autograd.grad(x, ps, retain_graph=True, allow_unused=True), ps)]).cpu()  # noqa: E731
ordinary = r["output_loss"] + 0.3 * r["mtp_loss"] + 0.3 * r["loop_exit_loss"] + r["code_loss"]; got = dict(ordinary=gradient(ordinary), whole=gradient(r["loss"]), parts={k: float(r[k].detach()) for k in ("loss", "output_loss", "mtp_loss", "loop_exit_loss", "code_loss", "added_loss", "added_mtp_loss", "added_code_loss") if r.get(k) is not None})
if n: got["added"] = gradient(r["added_loss"] + 0.3 * r["added_mtp_loss"] + r["added_code_loss"])
torch.save(got, out); print(src[-30:], n, weight, len(ids), "tokens, GiB", round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
