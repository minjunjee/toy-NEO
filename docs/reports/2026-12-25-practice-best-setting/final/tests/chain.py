"""Writes a small copy of what the launcher hands to launch_run.py: ordinary and generated tasks as in tmp/few*.json, and three tasks of the TRAINING set in the place of the evaluation tasks, with their own answers."""
import json; from pathlib import Path
C = Path(__file__).resolve().parent; K = C / "chain/work"; D = Path("/data/minjun_dev/toy-NEO"); R = "neo_on_arc_rearc_bank_all6_s42"
few, rearc = (json.loads((C / f"tmp/{f}.json").read_text()) for f in ("few", "few_rearc")); cells = lambda t: sum(len(g) * len(g[0]) for p in t["train"] + t["test"] for g in p.values())  # noqa: E731
arc = {f.stem: json.loads(f.read_text()) for f in (D / "arc/ARC-AGI/data/training").glob("*.json")}; pick = [t for t in sorted(arc, key=lambda t: cells(arc[t])) if t not in rearc and t not in few][:3]
(K / "assets").mkdir(exist_ok=True); (K / "specs/neo").mkdir(parents=True, exist_ok=True)
(K / "assets/challenges.json").write_text(json.dumps({**few, **{t: {"train": arc[t]["train"], "test": [{"input": p["input"]} for p in arc[t]["test"]]} for t in pick}})); (K / "assets/rearc_challenges.json").write_text(json.dumps(rearc))
(K / "assets/solutions.json").write_text(json.dumps({t: [p["output"] for p in arc[t]["test"]] for t in pick})); print("asked", pick, [cells(arc[t]) for t in pick])
o = json.loads((D / "arc/external/mdl_work/neo_on_arc_rearc_all6_s42/specs/neo/neo_on_arc_rearc_all6_s42.json").read_text()); o["run_name"] = R.replace("_", "-") + "-d384-e4"; o["defaults"].update(epochs=4, batch_size=4, gradient_accumulation_steps=2, kept_checkpoint_every=2, num_workers=2); o["pretrain"]["epochs"] = 4; o["eval_defaults"].update(max_augments=2, batch_size=8)
(K / f"specs/neo/{R}.json").write_text(json.dumps(o, indent=2)); (K / "src/common.py").open("a").write("\ntorch.cuda.set_per_process_memory_fraction(0.07)\n")
