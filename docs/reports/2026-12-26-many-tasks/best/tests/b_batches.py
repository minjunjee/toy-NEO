"""(b) CPU. python -B b_batches.py <tree> <further 0|1> <epochs a,b,..> <out.json>: a fingerprint of every ordinary batch, practised questions in it, of whole epochs at full size, as neo_on_arc_rearc_bank_all6_s42 had them: which kinds are practised
hangs on what the network had right, and that is read from the log of the finished run. What is counted here is compared with that log. With further = 1 the further questions run beside, as in train_one_epoch."""
import sys, json, hashlib, re, time; sys.dont_write_bytecode = True
import harness as H
tree, more, epochs, out = sys.argv[1], int(sys.argv[2]), [int(e) for e in sys.argv[3].split(",")], sys.argv[4]; H.switches(**(H.further(4000) if more else {})); sys.path.insert(0, tree + "/src")
import torch, build; torch.set_num_threads(4); build.resolve_device = lambda *a, **k: torch.device("cpu")
bank = [re.match(r"bank epoch=(\d+) questions=(\d+) tokens=(\d+) loss=\S+ pairs=(\d+)/(\d+) .* right_by_kind=(\S+)", l).groups() for l in open(H.LOG) if l.startswith("bank epoch=")]; assert [int(b[0]) for b in bank] == list(range(1, len(bank) + 1))
def feed(h, v):
    if isinstance(v, torch.Tensor): h.update(str((v.dtype, tuple(v.shape))).encode()); h.update(v.contiguous().numpy().tobytes())
    elif isinstance(v, dict):
        for k in sorted(v): h.update(k.encode()); feed(h, v[k])
    else: h.update(repr(v).encode())
model, ds, loader, lengths, args = H.made(tree, data_path=H.WORK / "assets/challenges.json", rearc_data_path=H.WORK / "assets/rearc_challenges.json", num_workers=8, pin_memory=False, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8)
state = lambda: hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:16]; print("batches an epoch", sorted(set(lengths)), "initial network", hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()[:16], "random state", state(), flush=True)
if more: import more_tasks; f = more_tasks.further(ds, lengths, args.gradient_accumulation_steps, int(args.seed))
res = dict(updates=lengths[0] // args.gradient_accumulation_steps)
for e in epochs:
    t = time.time(); rows, kinds, asked = [], torch.zeros(27, dtype=torch.long), 0; ds.bank_counts.zero_(); tokens = answers = theirs = pairs = their_pairs = biggest = 0
    for b in bank[:e]: ds.bank_counts.mul_(0.5).add_(torch.tensor([[int(x) for x in p.split("/")] for p in b[5].split(",")], dtype=torch.double).T)
    if more: f.sampler.epoch = e; it = iter(f.loader)
    loader.augmentor.set_epoch(e); loader.batch_sampler.set_epoch(e)
    for i, b in enumerate(loader):
        if i >= lengths[e]: break
        if more and i % args.gradient_accumulation_steps == 0: asked += next(it)["asked"]
        h = hashlib.sha256(); feed(h, b); rows.append(h.hexdigest()); kinds += torch.bincount(b["bank_kinds"], minlength=27); long = b["cu_seqlens"].diff() - b["sep_indices"] - 1; own = len(long) - len(b["bank_kinds"])
        tokens += int(b["cu_seqlens"][-1]); biggest = max(biggest, int(b["cu_seqlens"][-1])); answers += int(long[:own].sum()); theirs += int(long[own:].sum()); p = b["prefix_layout"]["code_once_plan"]["added_pairs"]; pairs += len(p); their_pairs += int(p.sum())
    log = bank[e]; want = [int(p.split("/")[1]) for p in log[5].split(",")]; same = want == kinds.tolist() and (int(log[2]), int(log[3]), int(log[4])) == (theirs, their_pairs, pairs)
    res[e] = dict(rows=rows, tokens=tokens, answers=answers, practised_answers=theirs, biggest=biggest, as_logged=same); json.dump(res, open(out, "w"))
    print(f"epoch {e + 1}: {len(rows)} batches, {tokens} tokens, answers {answers} ordinary and {theirs} practised, largest batch {biggest}, practised of each kind, answer tokens and pairs as in the log of the finished run: {same}; further beside {asked}; {time.time() - t:.0f} s, random state {state()}", flush=True)
