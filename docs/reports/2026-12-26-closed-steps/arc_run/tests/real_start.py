"""real_start.py <run folder of the launcher (ONLY_FILES=1)> [checkpoint]   processor: the training of that folder as launch_run.py starts it, full network, all data, the real checkpoint of epoch 200 (or its own [checkpoint]), stopped
before its first batch. Checks list_start.py on a checkpoint made on a card: seed, data, optimizer, schedule, random state, first update."""
import sys, os, json, runpy; W = os.path.abspath(sys.argv[1]); N = os.path.basename(W); sys.dont_write_bytecode = True; assert "/closed_steps_test/" in W, "only in the test folder"
for k in [k for k in os.environ if k.startswith("MDLARC_NEO_")]: del os.environ[k]
os.environ.update({**json.load(open(f"{W}/specs/neo/{N}.environment.json")), "MDLARC_RUNS_DIR": W.split("/work/")[0] + "/runs", "CUDA_VISIBLE_DEVICES": ""}); os.chdir(W); sys.path[:0] = [W, W + "/src"]
import torch, build, train; build.resolve_device = lambda *a, **k: torch.device("cpu"); train._normuon_supported = lambda d: (True, ""); torch.compile = lambda f=None, **k: f if f is not None else (lambda g: g)
REF = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.environ["MDLARC_NEO_LISTS_START"]
def epoch(*a, **k):
    lists, o = k["lists"], k["optimizer"]; model = k["model"]; c = torch.load(REF, map_location="cpu", weights_only=False); w = model.state_dict(); old = c["model_state"]
    same = all(torch.equal(w[n], v) for n, v in old.items()); st = c["optimizer_state"]["state"]; ps = [p for g in o.param_groups for p in g["params"]]; avg = all(torch.equal(o.state[ps[i]][n], v) for i, s in st.items() for n, v in s.items() if torch.is_tensor(v) and v.dim() > 0)
    print(json.dumps(dict(epoch=k["epoch"] + 1, tensors_there=len(old), checkpoint=REF, all_the_same=same, averages=len(st), averages_the_same=avg, new=[n for n in w if n not in old], groups=[(g["group_name"], len(g["params"]), round(g["lr"], 8)) for g in o.param_groups], begun=lists.begun, updates=lists.dataset.updates), indent=1)); raise SystemExit("stopped before the first batch")
train.train_one_epoch = epoch
spec = f"{W}/specs/neo/{N}.json"
if len(sys.argv) > 2: d = json.load(open(spec)); d["checkpoint"] = os.path.abspath(sys.argv[2]); spec = spec[:-5] + ".again.json"; json.dump(d, open(spec, "w"))
if os.environ.get("SEED"): d = json.load(open(spec)); d["defaults"]["seed"] = int(os.environ["SEED"]); spec = spec[:-5] + ".seed.json"; json.dump(d, open(spec, "w"))          # another seed than MANY's: has to be refused
sys.argv = [W + "/launch_run.py", "--config", spec, "--train-stage", "pretrain"]; runpy.run_path(sys.argv[0], run_name="__main__")
