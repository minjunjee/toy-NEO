"""resume.py <control|begun|again> <folder>   the real build and the real training loop, full width, the real checkpoint of epoch 100, on the CPU in full precision; epochs 101 and 102 cut to 3 updates of 2 batches of 2 sequences.
control: neo_on_arc_rearc_s42 simply resumed.   begun: START + CENTRE.   again: begun's checkpoint of epoch 101 resumed. Writes what stood before the first batch, every loss, and the end."""
import argparse, json, os, sys
from pathlib import Path
KIND, OUT = sys.argv[1], Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
B = Path("/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair")
F = B / "final"
W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_s42")
P = "/data/minjun_dev/toy-NEO/runs_mdlarc/neo-on-arc-rearc-s42-d384-e330/pretrain/tiny.epoch100.pt"
env = json.loads((B / "try/runs/centre100/environment.json").read_text())
if KIND == "control": env = {k: v for k, v in env.items() if "ARGUMENT" not in k}
os.environ.update(env); os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.environ["TREE_SRC"]); sys.path.insert(1, str(B / "judge"))
import torch, build, train, tinytransformer as tt, cpu
torch.set_num_threads(4); torch.use_deterministic_algorithms(True); build.resolve_device = lambda *a, **k: torch.device("cpu"); cpu.use(tt); train._normuon_supported = lambda d: (True, "")
spec = json.loads((B / "try/runs/centre100/source/specs/trial.json").read_text())["defaults"]
MICRO, ACCUM, UPDATES = 2, 2, 3
args = argparse.Namespace(**dict(spec, batch_size=MICRO, gradient_accumulation_steps=64 // MICRO, epochs=330, num_workers=0, pin_memory=False, persistent_workers=False, prefetch_factor=None, data_path=W / "assets/challenges.json", rearc_data_path=W / "assets/rearc_challenges.json",
                                 save_path=OUT / "tiny.pt", rolling_checkpoint_every=101 if KIND == "begun" else 0, kept_checkpoint_every=0, checkpoint_epochs=[], train_log_file=None,
                                 checkpoint_mode="resume", checkpoint_path=dict(control=Path(P), begun=None, again=F / "work/resume/begun/tiny.rolling.pt")[KIND]))
model, dataset, loader, device, data_path = build.build_model_and_data(args)
said = dict(losses=[], questions=[], tables=[])
class Finished(Exception): pass
one, forward, first = train.train_one_epoch, model.forward, {}
names = {id(p): n for n, p in model.named_parameters()}


def snapshot(optimizer, scheduler):
    state = {}
    for g in optimizer.param_groups:
        for p in g["params"]:
            state[names[id(p)]] = dict({k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in optimizer.state[p].items()}, _lr=g["lr"], _group=g["group_name"], _wd=g["weight_decay"], _more={k: v for k, v in g.items() if k != "params"})
    schedule = [[b * f for b, f in zip(scheduler.base_lrs, train._expand_lr_factors(l, len(scheduler.base_lrs)))] for l in (lambda_(e / 2) for lambda_ in [train._base_lr_schedule(args, optimizer)] for e in range(200, 661))]
    return dict(optimizer=state, model={k: v.clone() for k, v in model.state_dict().items()}, rng=torch.get_rng_state(), schedule=schedule, muon=(optimizer._muon_step, optimizer._muon_total_steps))


def cut(*given, **more):
    if more["epoch"] >= 102: raise Finished
    if not first: first.update(snapshot(more["optimizer"], more["scheduler"]))
    more.update(gradient_accumulation_steps=ACCUM, steps_per_epoch=ACCUM * UPDATES)
    said.setdefault("start_step", []).append((more["epoch"], more["start_step"]))
    got = one(*given, **more); now["opt"], now["sch"] = more["optimizer"], more["scheduler"]; return got


def heard(input_ids, *a, **k):
    got = forward(input_ids, *a, **k)
    if model.training:
        ends, seps = k["cu_seqlens"].tolist(), k["sep_indices"].tolist()
        said["losses"].append((float(got["loss"].detach()), float(got["output_loss"].detach())))
        said["questions"].append([input_ids[a:b].tolist() for a, b in zip(ends[:-1], ends[1:])]); said["tables"].append(None if "argument_table" not in k["prefix_layout"]["code_once_plan"] else k["prefix_layout"]["code_once_plan"]["argument_table"].tolist())
        print(KIND, len(said["losses"]), said["losses"][-1], flush=True)
    return got


now = {}
model.forward = heard; train.train_one_epoch = cut
try: train.train_model(args, model, loader, dataset, device, data_path)
except Finished: pass
torch.save(dict(first=first, end=snapshot(now["opt"], now["sch"]), said=said), OUT / "seen.pt"); print("done", KIND, flush=True)
