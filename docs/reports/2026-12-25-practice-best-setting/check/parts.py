"""GPU 1. Is what the new code back-propagates the ordinary loss of the control's OWN code plus the questions' at their weight?
parts.py new <tree>: the tree's own train_one_epoch, two batches gathered into one update, in an epoch where the loss of the later tokens is being faded; keeps the batches and the gradient before the update.
parts.py old: the finished control's code, which knows nothing of questions: the ordinary sequences alone, then the questions alone, each part put together by hand; compared with it."""
import argparse, json, os, sys; from pathlib import Path; sys.dont_write_bytecode = True
C, RUN, D = Path(__file__).resolve().parent, "neo_on_arc_rearc_all6_s42", Path("/data/minjun_dev/toy-NEO"); W = D / "arc/external/mdl_work" / RUN; new = sys.argv[1] == "new"; EPOCH, DECAY, WEIGHT, N = 280, (0.5, 1.0, 0.0), float(os.environ.get("WEIGHT", "0.5")), 3
os.environ.update(json.loads((W / f"specs/neo/{RUN}.environment.json").read_text()), **({"MDLARC_NEO_BANK": str(N), "MDLARC_NEO_BANK_WEIGHT": str(WEIGHT)} if new else {})); sys.path.insert(0, str(Path(sys.argv[2]) if new else W / "src"))
import torch, build, common, train, tinytransformer as tt; torch.cuda.set_per_process_memory_fraction(0.07); saved = torch.load(D / f"runs_mdlarc/{RUN.replace('_', '-')}-d384-e330/pretrain/tiny.epoch200.pt", map_location="cpu", weights_only=False)
cfg = build.build_checkpoint_config(saved); cfg.dropout = cfg.embedding_dropout = cfg.attention_dropout = 0.0; model = tt.TinyTransformer(cfg); model.load_state_dict(saved["model_state"]); model.cuda().train(); torch.backends.cuda.matmul.allow_tf32 = False
kept = C / "tmp/parts.pt"; grads = lambda: torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).float().flatten() for p in model.parameters()]).cpu()  # noqa: E731
if new:
    tasks, rearc = (json.loads((W / f"assets/{f}").resolve().read_text()) for f in ("challenges.json", "rearc_challenges.json")); cells = lambda t: sum(len(g) * len(g[0]) for p in t["train"] for g in (p["input"], p["output"]))  # noqa: E731
    ours = [t for t in sorted(tasks, key=lambda t: cells(tasks[t])) if not (D / f"arc/ARC-AGI/data/evaluation/{t}.json").exists()][:8]; made = {t: {**v, "train": sorted(v["train"], key=lambda p: sum(len(p[k]) * len(p[k][0]) for k in p))[:40]} for t, v in rearc.items()}; few = sorted(made, key=lambda t: cells(made[t]))[:8]
    (C / "tmp/few.json").write_text(json.dumps({t: tasks[t] for t in ours})); (C / "tmp/few_rearc.json").write_text(json.dumps({t: made[t] for t in few}))
    o = json.loads((W / f"specs/neo/{RUN}.json").read_text())["defaults"] | dict(checkpoint_path=None, num_workers=0, pin_memory=False, batch_size=4, gradient_accumulation_steps=2, data_path=C / "tmp/few.json", rearc_data_path=C / "tmp/few_rearc.json")
    _, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor; aug.prepare_training_schedule(loader.batch_sampler); aug.set_epoch(EPOCH); loader.batch_sampler.set_epoch(EPOCH)
    seen, whole, clip = [], tt.TinyTransformer.forward, torch.nn.utils.clip_grad_norm_; got = {}
    def forward(self, ids, *a, **k): out = whole(self, ids, *a, **k); seen.append(dict(ids=ids.cpu(), cu=k["cu_seqlens"].cpu(), sep=k["sep_indices"].cpu(), pos=k["positions_3d"].cpu(), right=out["added_right"].tolist(), logged={n: float(out[n].detach()) for n in ("output_loss", "mtp_loss", "loop_exit_loss", "code_loss", "added_loss", "added_mtp_loss", "added_code_loss")}, sums=out["added_sums"].tolist())); return out
    tt.TinyTransformer.forward = forward
    def stop(ps, *a, **k): got["grad"] = grads(); return clip(ps, *a, **k)
    train.nn.utils.clip_grad_norm_ = stop
    train.train_one_epoch(model, loader, torch.optim.SGD(model.parameters(), lr=0.0), torch.device("cuda"), 1.0, gradient_accumulation_steps=2, epoch=EPOCH, steps_per_epoch=2, total_epochs=330, mtp_decay=DECAY, train_log_mode="epoch", log_location="terminal")
    torch.save(dict(batches=seen, grad=got["grad"], counts=ds.bank_counts.clone()), kept); print("tokens", [len(b["ids"]) for b in seen], "GiB", round(torch.cuda.max_memory_reserved() / 2 ** 30, 1)); sys.exit()
d = torch.load(kept, weights_only=False); total = torch.zeros_like(d["grad"]); ordinary = total.clone(); far = lambda a, b: f"{float((a - b).norm() / b.norm()):.1e}"  # noqa: E731
def run(b, which):
    cu = b["cu"].tolist(); at = [slice(cu[i], cu[i + 1]) for i in which]; ids = torch.cat([b["ids"][s] for s in at]).cuda(); lens = torch.tensor([0] + [s.stop - s.start for s in at]).cumsum(0).int()
    with torch.autocast("cuda", torch.bfloat16): out = model(ids, torch.zeros((len(at), 2), dtype=torch.int32).cuda(), dihedral_ids=torch.zeros(len(at), dtype=torch.int32).cuda(), sep_indices=b["sep"][which].cuda(), positions_3d=torch.cat([b["pos"][s] for s in at]).cuda(), cu_seqlens=lens.cuda(), max_seqlen=int(lens.diff().max()))
    return out
for j, b in enumerate(d["batches"]):
    n = len(b["sep"]); k = n - N; fade = train._mtp_loss_multiplier((EPOCH + j / 2) / 330, DECAY); model.zero_grad(); o = run(b, list(range(k))); tokens, later = o["num_output_tokens"].detach(), o["mtp_token_counts"].detach(); pairs = len(o["code_raw"])
    loss = o["output_loss"] + 0.3 * fade * o["mtp_loss"] + cfg.loop_exit_weight * o["loop_exit_loss"] + o["code_loss"]; (loss / 2).backward(); mine = grads(); raw = [o["code_raw"]]; chosen = [o["code_chosen"]]
    print("batch", j, "| fade", round(fade, 3), "exit weight", cfg.loop_exit_weight, "| ordinary parts, new code against the control's:", {p: f"{abs(b['logged'][p] - float(o[p])) / float(o[p]):.0e}" for p in ("output_loss", "mtp_loss", "loop_exit_loss", "code_loss")}); model.zero_grad(); q = run(b, list(range(k, n)))
    m, many = q["num_output_tokens"], len(q["code_raw"]); parts = dict(added_loss=WEIGHT * (q["output_loss"] + cfg.loop_exit_weight * q["loop_exit_loss"]) * m / tokens, added_mtp_loss=WEIGHT * (q["mtp_losses"] * q["mtp_token_counts"] / later).mean(), added_code_loss=WEIGHT * q["code_loss"] * many / pairs)
    ((parts["added_loss"] + 0.3 * fade * parts["added_mtp_loss"] + parts["added_code_loss"]) / 2).backward(); ordinary += mine; total += mine + grads()
    print("   questions: tokens", int(m), "of", int(tokens), "| pairs", many, "of", pairs, "| by hand and logged", {p: (round(float(v.detach()), 5), round(b["logged"][p], 5)) for p, v in parts.items()}, "| right, told", b["right"][-N:], "by the control's code", [int(run(b, [i])["output_loss"].detach() * 0 + 1) and bool((lambda r: (r["logits"].argmax(-1)[r["num_output_tokens"] * 0 + int(b["sep"][i]):-1] == b["ids"][b["cu"][i] + int(b["sep"][i]) + 1: b["cu"][i + 1]].cuda()).all())(run(b, [i]))) for i in range(k, n)])
    model.program.count(torch.cat([raw[0], q["code_raw"]]), torch.cat([chosen[0], q["code_chosen"]]), 2)
print("gradient of the update: new code against the control's code by hand", far(d["grad"], total), "| if the questions were left out", far(d["grad"], ordinary), "| if they weighed twice as much", far(d["grad"], ordinary + 2 * (total - ordinary)), "| GiB", round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
A = torch.stack([ordinary, total - ordinary], 1).double(); print("the gradient as a mix of ordinary and questions' (1, 1 is right)", [round(float(v), 4) for v in torch.linalg.lstsq(A.T @ A, A.T @ d["grad"].double()).solution])
