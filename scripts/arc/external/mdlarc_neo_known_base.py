"""The files of one training of mdlarc_neo_known_base_run.sh. python mdlarc_neo_known_base.py <known|new> <run folder> <first network> <epochs> <seed> <batch> <views> <kept 0|1>       standard library only

Everything is taken from the finished run it is compared with, never typed again: its task file, its specification, its switches. What has to be different is changed here and printed, and anything else that differs
stops the start. The solutions are only copied: the evaluation program reads them when it counts the score."""
import copy
import json
import os
import shutil
import sys
from pathlib import Path

EXTERNAL = Path("/data/minjun_dev/toy-NEO/arc/external")
FILES, FINISHED = EXTERNAL / "mdl_work/twostage_base/assets", EXTERNAL / "mdl_work"
RECIPE = {"epochs": 180, "normuon_lr": 0.0008, "adamw_lr": 0.00014, "gradient_accumulation_steps": 1}         # of configs/arc_mdl/twostage_base.json, checked below
read = lambda f: json.loads(Path(f).read_text())  # noqa: E731
pair = lambda p: json.dumps([p["input"], p["output"]])  # noqa: E731


def switches(like, bank):
    """those of the finished run, against what this shell has set"""
    there = read(FINISHED / like / f"specs/neo/{like}.environment.json")
    if bank is not None and "MDLARC_NEO_BANK" in there:
        there["MDLARC_NEO_BANK"] = str(bank)
    here = {k: v for k, v in os.environ.items() if k.startswith("MDLARC_NEO_") and k != "MDLARC_NEO_BOOK_KEPT"}
    if here != there:
        sys.exit(f"the switches are not those of {like}: " + "; ".join(f"{k} is {there.get(k)} there and {here.get(k)} here" for k in sorted({*there, *here}) if there.get(k) != here.get(k)))


def tasks(like):
    """(known, asked), checked: the two together are the task file of the finished run, no evaluation task and no test answer is where it must not be"""
    known, asked = read(FILES / "challenges.json"), read(FILES / "priv_challenges.json")
    evaluation = {f.stem for f in Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation").glob("*.json")}
    if set(asked) != evaluation or len(asked) != 400 or set(known) & evaluation:
        sys.exit("the evaluation tasks are not apart from the known ones")
    if any("output" in p for t in asked.values() for p in t["test"]):
        sys.exit("a test output is in the file of the evaluation tasks")
    if {**known, **asked} != read(FINISHED / like / "assets/challenges.json"):
        sys.exit(f"known and evaluation tasks together are not the task file of {like}")
    wanted = {pair(p) for t in asked.values() for p in t["train"]}
    twins = sorted({name for name, t in known.items() for p in t["train"] if pair(p) in wanted})
    print(f"{len(known)} known tasks with {sum(len(t['train']) for t in known.values())} pairs; none of the 400 evaluation tasks is among them. Together with these ({sum(len(t['train']) for t in asked.values())} demonstrations) "
          f"they are the task file of {like}. Known tasks that share a whole pair with an evaluation task, as in every run so far: {twins}")
    return known, asked


def differences(here, there):
    flat = lambda d, p="": {k: v for a, b in d.items() for k, v in (flat(b, f"{p}{a}.") if isinstance(b, dict) and b else {p + a: b}).items()}  # noqa: E731
    a, b = flat(here), flat(there)
    return {k: (b.get(k), a.get(k)) for k in sorted({*a, *b}) if a.get(k) != b.get(k)}


def main():
    stage, work, network, epochs, seed, batch, views, kept = sys.argv[1], Path(sys.argv[2]), sys.argv[3], *map(int, sys.argv[4:9])
    name = work.name; first = name.removesuffix("_learned_replayed").removesuffix("_learned_replayed_free")
    like = "neo_on_arc_base_spliced_off_bank_all6_s42" if "_bank_" in name else "neo_on_arc_base_spliced_off_all6_s42"
    bank = None if "_bank_" not in name else 12 * batch // 32
    switches(like, bank)
    known, asked = tasks(like)
    (work / "assets").mkdir(parents=True); (work / "specs/neo").mkdir(parents=True, exist_ok=True)
    for f in ("priv_challenges.json", "solutions.json"):
        shutil.copy(FILES / f, work / "assets" / f)
    (work / "assets/challenges.json").write_text(json.dumps(known if stage == "known" else {**known, **asked}))
    theirs = read(FINISHED / like / f"specs/neo/{like}.json"); spec = copy.deepcopy(theirs)
    # style finetune only names the file the evaluation reads: priv_challenges.json. The training file is challenges.json in both styles.
    spec.update(run_name=name.replace("_", "-") + f"-d384-e{epochs}", skip_data_build=True, enable_finetune=False)
    spec["dataset"]["style"] = "finetune"
    spec["defaults"].update(epochs=epochs, seed=seed, batch_size=batch, gradient_accumulation_steps=2 * 32 // batch)
    spec["pretrain"]["epochs"] = epochs
    spec["evals"] = {"read_only" if stage == "known" else "final": {"checkpoint": "pretrain.final", "mode": "full-decode"}}
    if views != 80:
        spec["eval_defaults"].update(max_augments=views, batch_size=32)
    if stage == "new":
        two = read("/home/minjun_dev/toy-NEO/configs/arc_mdl/twostage_base.json")["finetune_defaults"]
        if two != RECIPE:
            sys.exit(f"the recipe of the two-stage run without codes is {two}, not {RECIPE}")
        if not Path(network).is_file():
            sys.exit(f"no first network {network}")
        # reset_training_state: a stage that starts from a network but has its own optimizer, schedule and epochs
        spec["pretrain"] = {**RECIPE, "gradient_accumulation_steps": 32 // batch, "epochs": epochs, "checkpoint_epochs": [], "reset_training_state": True}
        spec["checkpoint"] = network
        spec["defaults"]["epochs"] = read(FINISHED / like / f"specs/neo/{like}.json")["defaults"]["epochs"]
    (work / f"specs/neo/{name}.json").write_text(json.dumps(spec, indent=2))
    given = {k: v for k, v in sorted(os.environ.items()) if k.startswith("MDLARC_NEO_")}
    (work / f"specs/neo/{name}.environment.json").write_text(json.dumps(given, indent=1) + "\n")
    print(f"switches: those of {like}" + (f", but {bank} practised questions beside every batch of {batch}" if batch != 32 and bank else "") + (f", and MDLARC_NEO_BOOK_KEPT={kept}" if stage == "new" else ""))
    print("specification, theirs -> ours: " + "; ".join(f"{k} {a!r} -> {b!r}" for k, (a, b) in differences(spec, theirs).items()))
    pairs = sum(len(t["train"]) for t in known.values()) + (0 if stage == "known" else sum(len(t["train"]) for t in asked.values())); step = spec["pretrain"].get("gradient_accumulation_steps", spec["defaults"]["gradient_accumulation_steps"])
    each = pairs // batch // step * step
    print(f"an epoch: {pairs} sequences, {each} batches, {each // step} updates" + (f", {each * bank} practised questions ({each * bank * epochs // 22} a kind over the whole training)" if bank else "") + f"; {each // step * epochs} updates in {epochs} epochs")


if __name__ == "__main__":
    main()
