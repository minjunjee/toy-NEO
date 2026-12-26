"""(d) CPU, full precision, NorMuon told that the CPU will do. python -B d_resume.py <tree>: train.train_model on small files for 4 epochs, and the same stopped after 2 and gone on from its checkpoint: the same ordinary, practised and further questions, batch by
batch, the same log and the same weights. Going on with other further questions, or without, is refused."""
import sys, json, argparse, os, subprocess, re; sys.dont_write_bytecode = True
import harness as H
tree, part = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "all"; OUT = H.OUT / "resume"; OUT.mkdir(parents=True, exist_ok=True); files = H.small_files(H.OUT / "small16", 16, 5)
if part == "all":
    def run(p, **e): r = subprocess.run([sys.executable, "-B", __file__, tree, p], env={**os.environ, **e}, capture_output=True, text=True); (OUT / f"{p}.log").write_text(r.stdout + r.stderr); return r
    gone = {p: run(p) for p in ("straight", "stopped", "goes_on")}; assert gone["straight"].returncode == 0 == gone["goes_on"].returncode and "stopped here" in gone["stopped"].stderr, [r.stderr[-1500:] for r in gone.values()]
    d = {p: json.load(open(OUT / f"{p}.json")) for p in gone}; s = d["straight"]["seen"]; assert d["stopped"]["seen"] + d["goes_on"]["seen"] == s and len(set(s)) == len(s) == 2 * len(d["stopped"]["seen"]), "other batches"
    say = lambda p: [re.sub(r" waited=\S+", "", l) for l in gone[p].stdout.splitlines() if re.match(r"(more |bank |codebook|epoch=\d+ lr)", l)]; a, b = say("straight"), say("stopped") + say("goes_on"); print("\n".join(a[-5:]))
    print(f"{len(s)} batches and parts, all different, the same in the run that was stopped after epoch 2; log lines equal: {sum(x == y for x, y in zip(a, b))} of {len(a)}; weights at the end differ by at most {d['goes_on']['apart']}; checkpoint: {d['goes_on']['more']}, {d['goes_on']['bank']}"); assert a == b and d["goes_on"]["apart"] == 0
    for p, e in (("other_weight", dict(MDLARC_NEO_MORE_WEIGHT="0.5")), ("other_pool", dict(MDLARC_NEO_MORE_IDS=H.POOL + "/few.txt")), ("without", dict(MDLARC_NEO_MORE="0"))):
        r = run(p, OTHER=json.dumps(e)); assert r.returncode and "The checkpoint was trained with the further questions" in r.stderr, r.stderr[-800:]; print("refused:", p)
    print("ALL PASSED"); sys.exit()
H.switches(**{**H.further(24), **json.loads(os.environ.get("OTHER", "{}"))}); sys.path.insert(0, tree + "/src")
import torch, build, train, hashlib, tinytransformer as tt; torch.set_num_threads(8); H.cpu(tt, build); train._normuon_supported = lambda device: (True, ""); torch.compile = lambda f=None, **k: f if f is not None else (lambda g: g)
o = {**H.SPEC, **H.SMALL, **files, "epochs": 4, "compile_scope": "none", "checkpoint_path": OUT / "stopped/tiny.rolling.pt" if part not in ("straight", "stopped") else None, "save_path": OUT / part / "tiny.pt", "train_log_file": None, "rolling_checkpoint_every": 2, "kept_checkpoint_every": 0, "checkpoint_keep_last": None}
seen = []; move = train._move_batch_to_device
def noted(b, device): seen.append(hashlib.sha256(b["input_ids"].numpy().tobytes() + repr((b.get("share"), b["task_ids"], b.get("bank_kinds"))).encode()).hexdigest()[:16]); return move(b, device)
train._move_batch_to_device = noted; args = argparse.Namespace(**o); model, ds, loader, device, path = build.build_model_and_data(args); one = train.train_one_epoch
def epoch(*a, **k):
    if part == "stopped" and k["epoch"] == 2: json.dump(dict(seen=seen), open(OUT / "stopped.json", "w")); raise RuntimeError("stopped here")
    return one(*a, **k)
train.train_one_epoch = epoch; train.train_model(args, model=model, dataloader=loader, dataset=ds, device=device, data_path=path)
c = torch.load(OUT / part / "tiny.pt", weights_only=False, map_location="cpu"); d = dict(seen=seen, more=c["more"], bank=c["bank"])
if part == "goes_on": s = torch.load(OUT / "straight/tiny.pt", weights_only=False, map_location="cpu"); d["apart"] = max(float((c["model_state"][k].float() - v.float()).abs().max()) for k, v in s["model_state"].items())
json.dump(d, open(OUT / f"{part}.json", "w"))
