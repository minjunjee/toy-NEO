"""(c) CPU, double precision. python -B c_loss.py <tree>: one epoch of train.train_one_epoch with the further questions, network kept still (learning rate 0), dropout off, no clipping. Every update's gradient is worked out apart:
    sum over its 4 batches of [L(ordinary questions) + 0.5 * L(practised questions)] / 4  +  0.6 * L(further questions)
The three kinds are cut out of their batches and go through the network each alone, as plain batches that know neither practice nor further questions. L(s) of a set of sequences = answer tokens' cross entropy, worked out from the logits, + 0.3 * fade * loss of the
later tokens + 0.3 * loss after the earlier loops, a mean over answer tokens, + codebook loss, a mean over pairs. For the practised ones the sums are divided by the ordinary numbers of tokens and pairs, as in the finished run."""
import sys, io, contextlib, copy, re; sys.dont_write_bytecode = True
import harness as H
tree = sys.argv[1]; H.switches(**H.further(100, "few.txt", MDLARC_NEO_MORE_WEIGHT=0.6, MDLARC_NEO_MORE_TOKENS=6000)); sys.path.insert(0, tree + "/src")
import torch, torch.nn.functional as F, build, train, neo_program, more_tasks as M, common as C, tinytransformer as tt; torch.set_num_threads(8); H.cpu(tt, build)
model, ds, loader, lengths, args = H.made(tree, **{**H.SMALL, **H.small_files(H.OUT / "small40", 40, 12), "epochs": 5, "dropout": 0.0, "embedding_dropout": 0.0, "attention_dropout": 0.0, "mtp_decay": [0.0, 0.5, 0.2]}); model.double()
E, n = 1, args.gradient_accumulation_steps; loader.batch_sampler.set_epoch(E); loader.augmentor.set_epoch(E); steps = lengths[E]; more = H.quiet(M, ds, lengths, n, 42); first = copy.deepcopy(model); batches = [b for b, _ in zip(loader, range(steps))]
opt = torch.optim.SGD(model.parameters(), lr=0.0); got = []; opt.step = lambda *a, **k: got.append(({k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}, model.program.centre.clone(), model.program.usage.clone()))
text = io.StringIO()
with contextlib.redirect_stdout(text): train.train_one_epoch(model, loader, opt, torch.device("cpu"), 0.0, gradient_accumulation_steps=n, epoch=E, steps_per_epoch=steps, total_epochs=5, mtp_decay=args.mtp_decay, more=more, train_log_mode="10_steps", log_location="terminal")
log = text.getvalue(); print(log); model = first; prog = model.program; model.train(); fade = neo_program.FADE ** (1 / (n + 1)); heads = {}; mtp = tt.TinyTransformer._compute_mtp_loss
def noted(self, *a, **k): r = mtp(self, *a, **k); heads["last"] = r[1:]; return r
tt.TinyTransformer._compute_mtp_loss = noted
def cut(b, rows):
    """some sequences of a batch as a batch of their own"""
    s = [(b["input_ids"][b["cu_seqlens"][i]:b["cu_seqlens"][i + 1]], b["positions_3d"][b["cu_seqlens"][i]:b["cu_seqlens"][i + 1]]) for i in rows]; cu = torch.tensor([0] + [len(t) for t, _ in s]).cumsum(0).to(b["cu_seqlens"].dtype); t, sep = torch.cat([t for t, _ in s]), b["sep_indices"][rows]
    return dict(input_ids=t, positions_3d=torch.cat([p for _, p in s]), cu_seqlens=cu, sep_indices=sep, example_ids=b["example_ids"][rows], dihedral_ids=b["dihedral_ids"][rows], max_seqlen=int(cu.diff().max()), prefix_layout=C.packed_prefix_layout_for_batch(t, cu, sep, "pair_group"))
def L(b, mult, tokens=None, pairs=None, later=None):
    """(loss, answer tokens, pairs, tokens of each later head, raw, chosen); divided by its own numbers, or by the given ones"""
    out = model(b["input_ids"], b["example_ids"], dihedral_ids=b["dihedral_ids"], sep_indices=b["sep_indices"], positions_3d=b["positions_3d"], cu_seqlens=b["cu_seqlens"], max_seqlen=b["max_seqlen"], prefix_layout=b["prefix_layout"]); assert "added_loss" not in out
    at = torch.cat([torch.arange(int(c) + int(s), int(d) - 1) for c, d, s in zip(b["cu_seqlens"][:-1], b["cu_seqlens"][1:], b["sep_indices"])]); ce = F.cross_entropy(out["logits"][at], b["input_ids"][at + 1], reduction="sum"); k, p = len(at), len(out["code_raw"]); means, many = heads["last"]
    loss = ce / (tokens or k) + 0.3 * mult * (means * many / (many if later is None else later(many, k))).mean() + 0.3 * out["loop_exit_loss"] * k / (tokens or k) + out["code_loss"] * p / (pairs or p); return loss, k, p, many, out["code_raw"], out["code_chosen"]
def note(raw, chosen): m = raw.float().mean(0); prog.centre.copy_(m if int(prog.batches_seen) == 0 else fade * prog.centre + (1 - fade) * m); prog.batches_seen += 1; prog.usage.mul_(fade).add_(torch.bincount(chosen.flatten(), minlength=prog.entries).to(prog.usage.dtype) / chosen.numel(), alpha=1 - fade)
apart = {}; sums = [0.0, 0.0, 0.0]; tokens = [0, 0, 0]
for u in range(steps // n):
    model.zero_grad(); mult = train._mtp_loss_multiplier((E + n * u / steps) / 5, args.mtp_decay); ds2 = more.dataset; ex = ds2[E, u]["parts"]; all_ = [(b, i) for b in ex for i in range(len(b["task_ids"]))]
    d = {k: torch.cat([b[k] for b in ex]) for k in ("input_ids", "positions_3d", "sep_indices", "example_ids", "dihedral_ids")}; d["cu_seqlens"] = torch.cat([torch.zeros(1, dtype=torch.int32)] + [b["cu_seqlens"].diff() for b in ex]).cumsum(0).to(torch.int32)
    if u < 2:                                                                                      # all further questions of the update as ONE batch, for comparison: only the loss of the later tokens hangs, a little, on how they are dealt out into parts
        L(cut(d, list(range(len(all_)))), mult)[0].backward(); one = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]); model.zero_grad()
    answers, pairs = (sum(f(b) for b in ex) for f in (lambda b: int((b["cu_seqlens"].diff() - b["sep_indices"] - 1).sum()), lambda b: len(b["prefix_layout"]["code_once_plan"]["pair_sequence"]))); raws, chosens = [], []
    for b in ex:
        loss, k, p, many, raw, chosen = L(cut(b, list(range(len(b["task_ids"])))), mult, answers, pairs, lambda many, k: many * answers / k); (0.6 * loss).backward(); sums[2] += float(loss.detach()); tokens[2] += k; raws.append(raw); chosens.append(chosen)
    if u < 2: parts = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]) / 0.6; print(f"update {u + 1}: {len(ex)} parts of {[int(b['cu_seqlens'][-1]) for b in ex]} tokens; their gradient differs from that of all in one batch by {float((parts - one).norm() / one.norm()):.1e}")
    note(torch.cat(raws), torch.cat(chosens))
    for j, b in enumerate(batches[n * u:n * u + n]):
        mult = train._mtp_loss_multiplier((E + (n * u + j) / steps) / 5, args.mtp_decay); m = len(b["task_ids"]) - len(b["bank_kinds"])
        a, k, p, later, r1, c1 = L(cut(b, list(range(m))), mult); (a / n).backward(); q, k2, _, _, r2, c2 = L(cut(b, list(range(m, len(b["task_ids"])))), mult, k, p, lambda *_: later); (0.5 * q / n).backward(); note(torch.cat((r1, r2)), torch.cat((c1, c2))); sums[0] += float(a.detach()) / n; sums[1] += float(q.detach()) / n; tokens[0] += k; tokens[1] += k2
    g, centre, usage = got[u]; assert torch.allclose(centre, prog.centre, atol=1e-6) and torch.allclose(usage, prog.usage, atol=1e-7), "running means"
    off = {k: float((p.grad - g[k]).norm() / (g[k].norm() + 1e-12)) for k, p in model.named_parameters() if p.grad is not None}; assert {k for k, p in model.named_parameters() if p.grad is not None} == g.keys(); apart = {k: max(v, apart.get(k, 0.0)) for k, v in off.items()}
U = steps // n; print(f"{U} updates of {n} batches; mean loss of the ordinary {sums[0] / U:.4f} ({tokens[0]} answer tokens), the practised {sums[1] / U:.4f} ({tokens[1]}), the further ones {sums[2] / U:.4f} ({tokens[2]})")
total = float(re.search(r"^epoch=2 lr=\S+ .*total_loss=([\d.]+)", log, re.M)[1]); theirs = float(re.search(r"^more epoch=2 .*total_loss=([\d.]+)", log, re.M)[1]); print(f"log: total_loss {total} against {sums[0] / U + 0.5 * sums[1] / U:.4f} by hand (ordinary + 0.5 practised); more total_loss {theirs} against {sums[2] / U:.4f}")
assert abs(total - (sums[0] + 0.5 * sums[1]) / U) < 2e-4 and abs(theirs - sums[2] / U) < 2e-4; print(f"largest relative difference of a parameter's gradient from ordinary + 0.5 practised + 0.6 further: {max(apart.values()):.1e} (the codebook reckons in single precision); the three largest", sorted(apart.items(), key=lambda x: -x[1])[:3], "of", len(apart), "| without the codebook's own", max(v for k, v in apart.items() if not k.startswith("program."))); assert max(apart.values()) < 1e-5 and len(got) == U; print("ALL PASSED")
