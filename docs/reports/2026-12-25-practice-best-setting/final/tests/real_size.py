"""GPU. The real network and the best setting's code path with RE-ARC pairs, on the 30 smallest tasks: goes on from the finished base run with practice, so that questions are answered right and the shares of the kinds move.
Four epochs, and again from the checkpoint after the second. Checked: the counts in every checkpoint follow from the log lines, the next epoch asks a kind as often as its share says, a resumed run asks the same questions."""
import argparse, contextlib, io, json, os, re, sys; from pathlib import Path; sys.dont_write_bytecode = True
T = Path(__file__).resolve().parent; D = Path("/data/minjun_dev/toy-NEO"); W = D / "arc/external/mdl_work"; R = "neo_on_arc_rearc_all6_s42"; out = T / "real"; out.mkdir(exist_ok=True)
os.environ.update(json.loads((W / f"{R}/specs/neo/{R}.environment.json").read_text()), MDLARC_NEO_BANK="2", MDLARC_NEO_BANK_WEIGHT="0.5"); sys.path.insert(0, str(T.parent / "tree/mdlARC_neo_bank_beside/src"))
import torch, build, train, bank_practice as BP; torch.cuda.set_per_process_memory_fraction(0.065)
if not (out / "rearc.json").exists():
    names = list(json.loads((T / "check1/small.json").read_text())); more = json.loads((W / f"{R}/assets/rearc_challenges.json").read_text()); small = {t: dict(more[t], train=[p for p in more[t]["train"] if len(str(p)) < 1500]) for t in more if t in names}; (out / "rearc.json").write_text(json.dumps({t: v for t, v in small.items() if len(v["train"]) >= 60}))
print("tasks with generated pairs", len(json.loads((out / "rearc.json").read_text())))
o = dict(json.loads((W / f"{R}/specs/neo/{R}.json").read_text())["defaults"], epochs=4, batch_size=2, gradient_accumulation_steps=4, normuon_lr=4e-4, num_workers=4, scale_augmentation=False, data_path=T / "check1/small.json", rearc_data_path=out / "rearc.json", save_path=out / "tiny.pt", rolling_checkpoint_every=0, kept_checkpoint_every=1, train_log_mode="epoch",
         checkpoint_path=D / "runs_mdlarc/neo-on-arc-base-spliced-off-bank-all6-s42-d384-e330/pretrain/tiny.pt", checkpoint_mode="finetune", inherit_checkpoint_rearc_data_path=False)
def go(**more):
    said = io.StringIO(); print("go", more, flush=True)
    with contextlib.redirect_stdout(said): c = argparse.Namespace(**dict(o, **more)); model, ds, loader, device, path = build.build_model_and_data(c); train.train_model(c, model=model, dataloader=loader, dataset=ds, device=device, data_path=path)
    got = {}
    for line in said.getvalue().splitlines():
        if line.startswith(("Bank", "bank epoch")) or re.match(r"epoch=\d+ lr", line) or "epoch_stats" in line: print(line[:420])
        if m := re.match(r"bank epoch=(\d+) .*right_by_kind=(\S+)", line): got[int(m[1])] = torch.tensor([[int(v) for v in x.split("/")] for x in m[2].split(",")], dtype=torch.double).T
    return got
got = go(); kept = torch.zeros(2, len(BP.DRAWN), dtype=torch.double); chi = []
for e in range(1, 5):
    if e > 1: want = torch.tensor(BP.shares(kept)) * got[e][1].sum(); chi.append((float(((got[e][1] - want) ** 2 / want).sum()), round(float(want.min()), 1), round(float(want.max()), 1)))
    kept = kept * BP.FADE + got[e]; f = next(iter([*out.glob(f"tiny.epoch*{e}.pt")]), out / "tiny.pt"); assert torch.equal(torch.load(f, map_location="cpu", weights_only=False)["bank_counts"], kept), (e, f)
print("counts in all four checkpoints follow from the log | how far the questions of epochs 2 to 4 are from their shares, chi squared of 26 degrees of freedom (38.9 is the 5% point), with the smallest and largest number expected", chi)
# The run went on from one that knew 400 tasks and its checkpoint names them all; a resumed run wants every task it names, so the list is cut to the tasks of this test.
had = torch.load(next(out.glob("tiny.epoch*2.pt")), map_location="cpu", weights_only=False); here = json.loads((T / "check1/small.json").read_text()); had["task_ids"] = [t for t in had["task_ids"] if t in here]; torch.save(had, out / "from.pt")
second = go(checkpoint_path=out / "from.pt", checkpoint_mode="resume", save_path=out / "again.pt", kept_checkpoint_every=0)
print("resumed: the same questions of every kind in epoch 3", torch.equal(second[3][1], got[3][1]), "| answered right", int(second[3][0].sum()), "and", int(got[3][0].sum()), "of", int(got[3][1].sum()), "| epoch 4", torch.equal(second[4][1], got[4][1]))
