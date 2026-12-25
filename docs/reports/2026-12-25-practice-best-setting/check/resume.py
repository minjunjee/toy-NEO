"""GPU 1. Three epochs that start from the finished base run (so that questions are answered right and the shares move), then the third again from the checkpoint after the second.   resume.py <tree src>
Compared token for token: the ordinary sequences and the questions of the third epoch; the counts in the checkpoint; the shares; the counts by kind of the last log line."""
import argparse, contextlib, hashlib, io, json, os, re, sys; from pathlib import Path; sys.dont_write_bytecode = True
C, RUN, D = Path(__file__).resolve().parent, "neo_on_arc_rearc_all6_s42", Path("/data/minjun_dev/toy-NEO"); W = D / "arc/external/mdl_work" / RUN; O = C / "tmp/resume"; O.mkdir(exist_ok=True)
os.environ.update(json.loads((W / f"specs/neo/{RUN}.environment.json").read_text()), MDLARC_NEO_BANK="4", MDLARC_NEO_BANK_WEIGHT="0.5"); sys.path.insert(0, sys.argv[1])
import torch, build, train, bank_practice as BP; torch.cuda.set_per_process_memory_fraction(0.07)
o = json.loads((W / f"specs/neo/{RUN}.json").read_text())["defaults"] | dict(epochs=3, normuon_lr=4e-4, num_workers=4, batch_size=4, gradient_accumulation_steps=2, data_path=C / "tmp/few.json", rearc_data_path=C / "tmp/few_rearc.json", save_path=O / "a.pt", rolling_checkpoint_every=0, kept_checkpoint_every=1, train_log_mode="epoch",
     checkpoint_path=D / "runs_mdlarc/neo-on-arc-base-spliced-off-bank-all6-s42-d384-e330/pretrain/tiny.pt", checkpoint_mode="finetune", inherit_checkpoint_rearc_data_path=False)
seen, take = [], train._DeviceBatchIterator.__next__; dig = lambda t: hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()[:12]  # noqa: E731
def noted(self):
    b = take(self); cu = b["cu_seqlens"].tolist(); n = len(b["bank_kinds"]); seen.append([dig(b["input_ids"][cu[i]: cu[i + 1]]) for i in range(len(cu) - 1)] + [n]); return b
train._DeviceBatchIterator.__next__ = noted
def go(**more):
    seen.clear(); said = io.StringIO()
    with contextlib.redirect_stdout(said): c = argparse.Namespace(**{**o, **more}); model, ds, loader, device, path = build.build_model_and_data(c); train.train_model(c, model=model, dataloader=loader, dataset=ds, device=device, data_path=path)
    return list(seen), re.findall(r"^bank epoch=.*right_by_kind=(\S+)$", said.getvalue(), re.M), model
a, logs, _ = go(); per = len(a) // 3; kept = [next(iter(O.glob(f"a.epoch*{e}.pt"))) for e in (1, 2)]; had = [torch.load(k, map_location="cpu", weights_only=False) for k in kept]
hand = torch.zeros(2, 27, dtype=torch.double); wrong = []
for e in range(2):
    hand = hand / 2 + torch.tensor([[int(v) for v in x.split("/")] for x in logs[e].split(",")], dtype=torch.double).T; wrong.append(bool((hand != had[e]["bank_counts"]).any()))
print("batches an epoch", per, "| right by epoch", [sum(int(x.split("/")[0]) for x in l.split(",")) for l in logs], "| counts in the checkpoints other than by hand", wrong, "| shares from", *(round(f(BP.shares(hand)), 3) for f in (min, max)))
here = set(json.loads((C / "tmp/few.json").read_text())) | set(json.loads((C / "tmp/few_rearc.json").read_text())); had[1]["task_ids"] = [t for t in had[1]["task_ids"] if t in here]; torch.save(had[1], O / "from.pt")
b, again, _ = go(checkpoint_path=O / "from.pt", checkpoint_mode="resume", save_path=O / "b.pt", kept_checkpoint_every=0); last = a[-per:]; assert len(b) == per, (len(b), per)
print("epoch 3 from the checkpoint: ordinary sequences the same", sum(x[:-1 - x[-1]] == y[:-1 - y[-1]] for x, y in zip(last, b)), "of", per, "batches; questions the same", sum(p == q for x, y in zip(last, b) for p, q in zip(x[-1 - x[-1]: -1], y[-1 - y[-1]: -1])), "of", sum(x[-1] for x in last), "| right by kind the same", logs[-1] == again[-1])
