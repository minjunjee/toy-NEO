# the ordinary evaluation at full width on a real network with CENTRE (the trial's checkpoint of epoch 115), on 24 training tasks that play open questions, in 4 views: 12 whose rule paints one new colour and 12 whose rule names none, all of them right on 13 or more of 16 new grids in the marks. So nearly all should be solved. eval_full.sh <GPU>
F=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final; X=$F/work/sandbox/external; W=$F/work/eval_full; T=$F/../try/runs/centre100; PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 x GPU-37da427c-e23c-7d0f-9283-075083ce9ac9); export CUDA_VISIBLE_DEVICES=${U[$1]} OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 MDLARC_RUNS_DIR=$W/runs
rm -rf $W; mkdir -p $W/assets $W/runs $W/specs; rsync -a --exclude assets --exclude __pycache__ $F/tree/ $W/; ln -sfn $X/mdlARC/assets_tmp $W/assets_tmp; cp $X/mdl_work/repro_rearc/assets/*.json $W/assets/
python3 - $W $T <<'P'
import json, sys
W, F = sys.argv[1], sys.argv[1] + "/../.."; raw = "/data/minjun_dev/toy-NEO/data/external/ARC-AGI/data/training/%s.json"
ok = json.load(open(F + "/marks/out/marks-centre100-epoch115.json"))["answers"]; named = json.load(open(F + "/marks/named.json")); tasks, answers, groups = {}, {}, {}
colours = lambda ps, k: [{c for r in p[k] for c in r} for p in ps]
for t in sorted(ok):
    d = json.load(open(raw % t)); every = d["train"] + d["test"]; new = set.intersection(*colours(every, "output")) - set().union(*colours(every, "input")); g = "one new colour" if len(new) == 1 and len(named[t]) == 1 else "no colour" if not named[t] else None
    if g is None or ok[t].count("1") < 13 or max(len(p[k]) * len(p[k][0]) for p in every for k in p) > 225 or list(groups.values()).count(g) == 12: continue
    groups[t] = g; tasks[t] = {"train": d["train"], "test": [{"input": p["input"]} for p in d["test"]]}; answers[t] = [p["output"] for p in d["test"]]
print({g: [t for t in groups if groups[t] == g] for g in set(groups.values())}); json.dump(groups, open(W + "/groups.json", "w"))
for n in list(json.load(open(W + "/assets/challenges.json"))):
    if n.endswith("x"): tasks[n] = json.load(open(W + "/assets/challenges.json"))[n]
json.dump(tasks, open(W + "/assets/challenges.json", "w")); json.dump(answers, open(W + "/assets/solutions.json", "w"))
d = json.load(open("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_s42/specs/neo/neo_on_arc_rearc_s42.json"))
d.update(run_name="eval-full", eval_only=True, checkpoint=sys.argv[2] + "/pretrain/tiny.epoch115.pt", validate_cuda=False); d["eval_defaults"].update(max_augments=4, batch_size=16)
d["evals"] = {"final": {"checkpoint": "checkpoint", "mode": "full-decode"}}; json.dump(d, open(sys.argv[1] + "/specs/eval.json", "w"), indent=1)
P
cd $W; unset ${!MDLARC_NEO_@}; while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $T/environment.json); env | grep MDLARC_NEO_ARG
$PY -B -c 'import runpy, sys, torch; torch.cuda.set_per_process_memory_fraction(0.06); sys.argv = ["launch_run.py", "--config", "specs/eval.json"]; runpy.run_path("launch_run.py", run_name="__main__")'; echo "exit $?"
python3 - $W <<'P'
import json, sys
W = sys.argv[1]; g = json.load(open(W + "/groups.json")); s = json.load(open(W + "/runs/eval-full/evals/final/submission.json")); a = json.load(open(W + "/assets/solutions.json"))
solved = {t: all(y in (x["attempt_1"], x["attempt_2"]) for x, y in zip(s[t], a[t])) for t in g}; print({k: f"{sum(solved[t] for t in g if g[t] == k)} of {sum(v == k for v in g.values())}" for k in set(g.values())}, "not solved:", [t for t in g if not solved[t]])
P
