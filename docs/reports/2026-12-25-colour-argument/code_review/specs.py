import json
from pathlib import Path
d = json.loads(Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_s42/specs/neo/neo_on_arc_base_s42.json").read_text())
d["defaults"].update(epochs=6, batch_size=8, gradient_accumulation_steps=2, d_model=96, n_heads=4, d_ff=192, num_workers=2, max_augments=8)
d["pretrain"].update(epochs=6, checkpoint_epochs=[3]); d.update(skip_data_build=True, score_results=False, validate_cuda=False)
d["eval_defaults"].update(max_augments=4, batch_size=32)
for name in ("whole", "resumed", "again"):
    s = json.loads(json.dumps(d)); s["run_name"] = name
    if name == "resumed": s["checkpoint"] = "RUNS/whole/pretrain/tiny.epoch03.pt"
    Path(f"e2e/specs/{name}.json").write_text(json.dumps(s, indent=1).replace("RUNS", str(Path("runs").resolve())))
