"""small_run.py <tree> <name> <epochs> [stop after epoch]   the real train.train_model (NorMuon, schedule, checkpoints, further questions) on a small network and 16 small tasks. The switches of the two steps come from the environment.
FROM=<checkpoint>: go on from it, as mdlarc_neo_go_on.sh does. CPU=1: on the processor in full precision, attention a segment at a time, where numbers repeat exactly. Everything of the run -> scratch/small/<name>/ (tiny.pt, a checkpoint an epoch, seen.json, log.txt)"""
import sys, json, argparse, os, contextlib; sys.dont_write_bytecode = True
BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); C = os.path.abspath(BUILD + "/../../many_tasks/final/checks/cpu"); sys.path.insert(0, C)
import harness as H
tree, name, epochs, stop = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0; CPU = os.environ.get("CPU") == "1"; OUT = f"{os.environ.get('SMALL', BUILD + '/scratch/small')}/{name}"; os.makedirs(OUT, exist_ok=True)
card, own = os.environ.get("CUDA_VISIBLE_DEVICES", ""), {k: v for k, v in os.environ.items() if k.startswith("MDLARC_NEO_LISTS")}; pool = BUILD + "/scratch/pool"
H.switches(**{"MDLARC_NEO_MORE": 24, "MDLARC_NEO_MORE_FROM": pool, "MDLARC_NEO_MORE_IDS": pool + "/many.txt", **own}); os.environ["CUDA_VISIBLE_DEVICES"] = card
sys.path.insert(0, tree + "/src"); import torch, build, train, hashlib; from pathlib import Path
if CPU:
    import tinytransformer as tt, torch.nn.functional as F; torch.set_num_threads(8); exec("def by_segment" + open(C + "/cpu_training.py").read().split("def by_segment")[1].split("build.resolve_device")[0])
    build.resolve_device = lambda *a, **k: torch.device("cpu"); train._normuon_supported = lambda device: (True, ""); torch.compile = lambda f=None, **k: f if f is not None else (lambda g: g)
else: torch.cuda.set_per_process_memory_fraction(9 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
tasks = json.load(open(H.WORK / "assets/challenges.json")); cells = lambda t: sum(len(g) * len(g[0]) for p in t["train"] for g in (p["input"], p["output"])); MANY_ = int(os.environ.get("KNOWN", 16 if CPU else 40))
data = Path(OUT) / "tasks.json"; data.write_text(json.dumps({k: tasks[k] for k in sorted(tasks, key=lambda k: cells(tasks[k]))[:MANY_]}))
o = dict(json.load(open(H.WORK / f"specs/neo/{H.LIKE}.json"))["defaults"], data_path=data, num_workers=0 if CPU else 2, pin_memory=not CPU, d_model=96, n_heads=4, d_ff=192, n_layers=4, loop_start_layer=1, loop_end_layer=3, num_task_embedding_latents=8, epochs=epochs, batch_size=4 if CPU else 8,
         compile_scope=os.environ.get("SCOPE", "none"), checkpoint_path=Path(os.environ["FROM"]) if os.environ.get("FROM") else None, save_path=Path(OUT) / "tiny.pt", train_log_file=None, rolling_checkpoint_every=1, kept_checkpoint_every=1, checkpoint_keep_last=None)
seen = []; move = train._move_batch_to_device
def noted(b, device): seen.append(hashlib.sha256(b["input_ids"].numpy().tobytes()).hexdigest()[:16]); return move(b, device)
train._move_batch_to_device = noted; listed = []
if own.get("MDLARC_NEO_LISTS", "0") != "0":
    import list_tasks; item = list_tasks.Listed.update
    def update(self, use_amp):
        q = self.batches; got = next(q); self.batches = iter([got]); listed.append(hashlib.sha256(b"".join(got[k].numpy().tobytes() for k in ("marks", "y", "x2", "y2", "put")) + got["alone"]["input_ids"].numpy().tobytes() + (got["half"]["input_ids"].numpy().tobytes() if "half" in got else b"")).hexdigest()[:16]); item(self, use_amp); self.batches = q
    list_tasks.Listed.update = update
args = argparse.Namespace(**o); model, ds, loader, device, path = build.build_model_and_data(args); one = train.train_one_epoch
def epoch(*a, **k):
    if stop and k["epoch"] == stop: json.dump(dict(seen=seen, lists=listed), open(f"{OUT}/seen.json", "w")); raise SystemExit("stopped here")
    return one(*a, **k)
train.train_one_epoch = epoch; train.train_model(args, model=model, dataloader=loader, dataset=ds, device=device, data_path=path); json.dump(dict(seen=seen, lists=listed), open(f"{OUT}/seen.json", "w"))
