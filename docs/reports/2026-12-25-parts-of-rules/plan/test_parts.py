"""The switch MDLARC_NEO_PARTS on, in the base setting's own loader, CPU.   test_parts.py batches <tree/src> <out.pt> [off|list|told] [steps a batch]     |     test_parts.py compare <off.pt> <on.pt>
 batches: the first 40 batches of epoch 120 of the finished run's setting, the start weights, and with the switch on the loss by parts against a plain count by hand
 compare: the finished run's 32 + 12 sequences of every batch are the same token for token; the start weights are the same but for the row of the empty cell"""
import argparse, json, os, sys, time; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if sys.argv[1] == "compare":
    import torch
    a, b = (torch.load(p, weights_only=False) for p in sys.argv[2:4]); seqs = new = 0
    for x, y in zip(a["batches"], b["batches"], strict=True):
        n = len(x["cu_seqlens"]) - 1; t = int(x["cu_seqlens"][-1]); seqs += n; new += len(y["cu_seqlens"]) - 1 - n
        assert torch.equal(x["input_ids"], y["input_ids"][:t]) and torch.equal(x["positions_3d"], y["positions_3d"][:t]) and torch.equal(x["sep_indices"], y["sep_indices"][:n]) and torch.equal(x["cu_seqlens"], y["cu_seqlens"][: n + 1]) and x["task_ids"] == y["task_ids"][:n]
    wide = [k for k in a["weights"] if a["weights"][k].shape != b["weights"][k].shape]
    for k, v in a["weights"].items():
        w = b["weights"][k]; assert torch.equal(v, w[: len(v)] if k in wide else w), k
        if k in wide: assert torch.allclose(w[14], v[:10].mean(0))
    print("the same", seqs, "sequences token for token,", new, "added after them; start weights the same,", len(wide), "tables with one row more:", wide); sys.exit()
src, out, arm, n = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]; E = "/data/minjun_dev/toy-NEO/arc/external"; RUN = "neo_on_arc_base_spliced_off_bank_all6_s42"
os.environ.update(json.load(open(f"{E}/mdl_work/{RUN}/specs/neo/{RUN}.environment.json")), CUDA_VISIBLE_DEVICES="")
if arm != "off": os.environ.update(MDLARC_NEO_PARTS=arm, MDLARC_NEO_PARTS_SHARE="0.14", MDLARC_NEO_TWO_GRIDS=n)
from pathlib import Path; sys.path[:0] = [src, HERE + "/../sequence"]
import torch, torch.nn.functional as F; torch.set_num_threads(4); torch.compile = lambda fn, **k: fn
import build, common, tinytransformer as tt, stand_in
build.resolve_device = lambda *a, **k: torch.device("cpu"); t0 = time.time(); spec = json.loads((Path(E) / "mdlARC/specs/data_squeeze/arc1_d384x6.json").read_text())
o = dict(spec["defaults"], epochs=330, seed=42, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, dropout=0.0, embedding_dropout=0.0, attention_dropout=0.0, checkpoint_path=None, data_path=Path(E) / "mdl_work/neo_on_arc_base_s42/assets/challenges.json", num_workers=0)
model, ds, loader, *_ = build.build_model_and_data(argparse.Namespace(**o)); aug = loader.augmentor
if hasattr(aug, "prepare_training_schedule"): aug.prepare_training_schedule(loader.batch_sampler)
aug.set_epoch(120); loader.batch_sampler.set_epoch(120); batches = []
for i, b in enumerate(loader):
    if i == 40: break
    batches.append(b)
torch.save(dict(batches=batches, weights={k: v.clone() for k, v in model.state_dict().items()}), out); many = sum(len(b["cu_seqlens"]) - 1 for b in batches); tokens = sum(int(b["cu_seqlens"][-1]) for b in batches)
print(arm, "batches", len(batches), "sequences", many, "tokens a batch", tokens // len(batches), "with the empty cell", sum(int((b["input_ids"] == 14).any()) for b in batches), "batches", round(time.time() - t0), "s", flush=True)
b = batches[0]; keys = ("input_ids", "example_ids", "dihedral_ids", "sep_indices", "positions_3d", "cu_seqlens", "max_seqlen", "prefix_layout")
stand_in.install(tt, model); model.train(); r = model(**{k: b[k] for k in keys if k in b}, compute_training_metrics=True); r["loss"].backward(); cu, seps = b["cu_seqlens"].tolist(), b["sep_indices"].tolist(); added = int(n) if arm != "off" else 0
if arm == "off": json.dump({k2: float(r[k2].detach()) - (float(r["code_loss"].detach()) if k2 == "loss" else 0) for k2 in ("output_loss", "mtp_loss", "loop_exit_loss", "loss")}, open(HERE + "/out/loss_off.json", "w"))
def shares(b):
    a = (b["cu_seqlens"][1:] - b["cu_seqlens"][:-1] - b["sep_indices"] - 1).tolist(); k = len(a) - added; return sum(a[: k - 12]), sum(a[k - 12: k]), sum(a[k:])
if added:
    raw, cnt = [], []
    for s, e, q in zip(cu[:-1], cu[1:], seps):
        raw.append(float(F.cross_entropy(r["logits"].detach()[s + q: e - 1], b["input_ids"][s + q + 1: e], reduction="sum"))); cnt.append(e - s - q - 1)
    k = len(raw) - added; hand = 0.86 * sum(raw[:k]) / sum(cnt[:k]) + 0.14 * sum(raw[k:]) / sum(cnt[k:]); print("loss of the answers", round(float(r["output_loss"].detach()), 6), "by hand, 86 to 14", round(hand, 6)); assert abs(hand - float(r["output_loss"].detach())) < 1e-4
    heads = []                                                                          # the later tokens, by hand from the hidden states' heads is what _compute_mtp_loss does; here: scaling one arm's weight to nothing gives the finished run's own numbers
    plain = {k2: (v if k2 != "prefix_layout" else {**v, "code_once_plan": {**v["code_once_plan"], "exec_layout": {**v["code_once_plan"]["exec_layout"], "weight": (v["code_once_plan"]["exec_layout"]["weight"] == 1).float()}}}) for k2, v in ((k2, b[k2]) for k2 in keys if k2 in b)}
    block = torch.zeros(15); block[14] = -1e9                                           # the 14 tokens of the finished run alone: an untrained 15th takes a little probability from the others
    hooks = [h.register_forward_hook(lambda m, i, o: o + block.to(o)) for h in (model.lm_head, *model.lm_head_mtp)]; only = model(**plain); [h.remove() for h in hooks]; old = json.load(open(HERE + "/out/loss_off.json"))
    for name in ("output_loss", "mtp_loss", "loop_exit_loss", "loss"):
        now, was = float(only[name].detach()) - (float(only["code_loss"].detach()) if name == "loss" else 0), old[name]
        print("  with weight 0 for the added ones", name, round(now, 6), "| installed tree, the same batch without them", round(was, 6)); assert abs(now - was) < 2e-5 * max(1, was)
    assert model.lm_head.weight.grad[14].abs().sum() > 0 and model.token_embedding.weight.grad[14].abs().sum() > 0
q = [shares(b) for b in batches]; T = [sum(v) / len(q) for v in zip(*q)]; w = 0.14 / 0.86 * (T[0] + T[1]) / T[2] if added else 0; whole = T[0] + T[1] + w * T[2]; print("answer tokens a batch: ordinary, bank, added", [round(v) for v in T], "| share of the answers' loss", [round(100 * v / whole, 1) for v in (T[0], T[1], w * T[2])], "| weight of an added token", round(w, 2))
bad = [m for m, p in model.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]; assert not bad, bad; print("all gradients there and finite", round(time.time() - t0), "s")
