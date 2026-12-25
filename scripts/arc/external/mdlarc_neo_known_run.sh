#!/bin/bash
# mdlarc_neo_known_run.sh <name> <GPU 0-3> <known: arc|arc_barc> [epochs on known tasks] [epochs on new tasks] [training seed]
# NEO in the best setting that meets the evaluation tasks only after it has learned the known ones (docs/reports/2026-12-25-new-tasks-plan.md). Two trainings in a row on one GPU:
#   known    neo_on_arc_rearc_s42 with the demonstrations of the 400 evaluation tasks left out of its training, nothing else changed; then all 400 with every weight as it is. The network is
#            pretrain/tiny.pt as usual: scripts/arc/lists/new_tasks.py asks it whether known codes, put together anew, solve what it does not read
#   new      <name>_learned: 180 epochs on the demonstrations of the 400, with the recipe of the two-stage runs without codes, then all 400 again. The codebook stays as it was before
#            (MDLARC_NEO_BOOK_KEPT=1, mdlarc_neo_kept.patch), so a new task can only be written in known codes. Left free, every code that no new task uses is moved onto a new vector
# Both evaluations are votes over 80 views without likelihood, as in the other runs of NEO. What is known:
#   arc        907 tasks: ARC-AGI-1 training with RE-ARC, ConceptARC, the other tasks of ARC-AGI-2; 330 epochs. Two stages without codes, by votes: 41.00, then 76.88
#   arc_barc   the same and 2,721 BARC tasks; 75 epochs with as many updates
# ONLY=known stops after the first. ONLY=new starts the second alone from the network of <name>, which stays as it is; with KEPT=0 the codebook is free, and the run is called <name>_learned_free.
# If a training breaks off: the second starts again with ONLY=new; for the first, move mdl_work/<name> to another name and give the same command. To stop one, use its name, not the printed pid,
# which is the shell that joins the two: pkill -f "[l]aunch_run.py --config.*<name>"
# VIEWS=2 decodes 2 views instead of 80, for a short test of the whole chain: VIEWS=2 mdlarc_neo_known_run.sh try_arc_s42 0 arc 2 1
# Refused when a file is missing, or when the GPU is held by another run or has less than the 57 GiB free that decoding needs. With WAIT=1 it looks again every five minutes instead:
#   WAIT=1 nohup scripts/arc/external/mdlarc_neo_known_run.sh neo_on_arc_rearc_known_arc_s42 2 arc > /data/minjun_dev/toy-NEO/runs_mdlarc/wait_known_arc.log 2>&1 &
set -e
unset ${!MDLARC_NEO_@}
[[ $2 =~ ^[0-3]$ ]] || { echo "GPU 0 to 3 only"; exit 1; }
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; W=$E/mdl_work/$1; C=$E/mdlARC_neo_kept; PY=$E/venv_mdl211/bin/python; HERE=$(cd "$(dirname "$0")" && pwd)
case "$3" in arc) A=$E/mdl_work/twostage_rearc/assets; SPEC=twostage_rearc_b16; USUAL=330;; arc_barc) A=$E/mdl_work/twostage_rearc_barc/assets; SPEC=twostage_rearc_barc_b16; USUAL=75;; *) echo "known: arc or arc_barc"; exit 1;; esac
[[ $1 =~ _$3_s[0-9]+$ ]] || { echo "the name $1 does not end in _$3_s<seed>"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
EPOCHS=${4:-$USUAL}; SECOND=${5:-180}; SEED=${6:-42}; ONLY=${ONLY:-both}; KEPT=${KEPT:-1}; NEED=57
[[ $KEPT == 1 ]] && NEXT=$1_learned || NEXT=$1_learned_free
FIRST=$R/${1//_/-}-d384-e$EPOCHS/pretrain/tiny.pt
started() {                                                                      # has this been started before?
  if [ "$ONLY" = new ]; then [ -f $FIRST ] || { echo "no first network $FIRST"; return 0; }                    # one that broke off may start again
    pgrep -u "$(id -u)" -f "launch_run.py --config.*$NEXT[ .]" > /dev/null && { echo "$NEXT runs, or waits for the first training"; return 0; }
    [ -f $W/runs/${NEXT//_/-}-d384-e$SECOND/evals/after_sleep/score.json ] && { echo "$NEXT is finished"; return 0; }
  else [ -d $W ] && { echo "$W exists"; return 0; }; fi
  return 1
}
[[ $ONLY =~ ^(known|new|both)$ ]] || { echo "ONLY is known or new, both unless set"; exit 1; }
started && exit 1
for F in challenges.json priv_challenges.json solutions.json rearc_challenges.json; do [ -e $A/$F ] || { echo "no $A/$F"; exit 1; }; done
ready() {
  local P FREE
  for P in $(pgrep -u "$(id -u)" -f "launch_run.py --config"); do grep -qz "^CUDA_VISIBLE_DEVICES=${U[$2]}" /proc/$P/environ 2>/dev/null && { echo "GPU $2 is held by pid $P"; return 1; }; done
  FREE=$(nvidia-smi --id=${U[$2]} --query-gpu=memory.free --format=csv,noheader,nounits 2>&1)
  [[ $FREE =~ ^[0-9]+$ ]] || { echo "nvidia-smi does not tell the free memory of GPU $2: $FREE"; return 1; }
  [ $((FREE / 1024)) -ge $NEED ] || { echo "GPU $2 has $((FREE / 1024)) GiB free, this run needs $NEED"; return 1; }
}
# No evaluation task may be among the known ones. Some share a pair with a known task of another name; the runs without codes had the same files, so they stay and are counted apart.
$PY - $A <<'PY'
import json, sys
known, asked = (json.load(open(f"{sys.argv[1]}/{n}.json")) for n in ("challenges", "priv_challenges"))
if len(asked) != 400 or set(known) & set(asked):
    sys.exit(f"{len(set(known) & set(asked))} of {len(asked)} evaluation tasks are in the training file")
if any("output" in p for t in asked.values() for p in t["test"]):
    sys.exit("a test output is in the file of the evaluation tasks")
have = {json.dumps([p["input"], p["output"]]): name for name, t in known.items() for p in t["train"] + [p for p in t.get("test", []) if "output" in p]}
pairs = {a: [have.get(json.dumps([p["input"], p["output"]])) for p in t["train"]] for a, t in asked.items()}
print(f"{len(known)} tasks in the training file, none of the 400 evaluation tasks; sharing a pair with one of them:", {a: f"{sum(map(bool, h))} of {len(h)} with {next(filter(None, h))}" for a, h in pairs.items() if any(h)})
PY
until ready "$@"; do [ -n "$WAIT" ] || exit 1; echo "$(TZ=Asia/Seoul date +%H:%M) $1 waits"; sleep ${EVERY:-300}; done
started && exit 1
if [ ! -d $C ]; then                                                             # under another name until the patch is in, so that a copy half made is not taken for the whole
  rm -rf "${E:?}/mdlARC_neo_kept.new"; rsync -a --exclude runs --exclude assets --exclude __pycache__ $E/mdlARC_neo_program/ $C.new/; patch -d $C.new -p1 < $HERE/mdlarc_neo_kept.patch; mv $C.new $C
fi
CUDA_VISIBLE_DEVICES= $PY -I $HERE/mdlarc_neo_kept_check.py $C $E/mdlARC_neo_program || exit 1
if [ "$ONLY" != new ]; then
  rsync -a --exclude runs --exclude assets --exclude __pycache__ $C/ $W/
  ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
  mkdir -p $W/specs/neo $W/assets
  cp $A/challenges.json $A/priv_challenges.json $A/solutions.json $W/assets/; ln -s $(readlink -f $A/rearc_challenges.json) $W/assets/rearc_challenges.json
fi
$PY - "$1" $NEXT $SPEC $EPOCHS $SECOND $SEED ${VIEWS:-80} $FIRST $ONLY <<'PY'
import copy, json, sys
from pathlib import Path
name, later, spec, epochs, second, seed, views, first, only = *sys.argv[1:4], *map(int, sys.argv[4:8]), *sys.argv[8:10]
d = json.loads(Path(f"/home/minjun_dev/toy-NEO/configs/arc_mdl/{spec}.json").read_text())
d.update(run_name=name.replace("_", "-") + f"-d384-e{epochs}", skip_data_build=True)
d["defaults"].update(epochs=epochs, seed=seed)
d["pretrain"]["epochs"], d["finetune_defaults"]["epochs"] = epochs, second
d["eval_defaults"].update(batch_size=96, inference_rescore=False)
if views != 80:
    d["eval_defaults"].update(max_augments=views, batch_size=32)
one, two = copy.deepcopy(d), copy.deepcopy(d)
one.update(enable_finetune=False, evals={"read_only": d["evals"]["read_only"]})
del one["finetunes"], one["finetune_defaults"]
two.update(run_name=later.replace("_", "-") + f"-d384-e{second}", finetune_only=True, checkpoint=first, evals={"after_sleep": d["evals"]["after_sleep"]})
folder = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / name / "specs/neo"
for n, s in ((name, one), (later, two)):
    if (n == name and only != "new") or (n == later and only != "known"):
        (folder / f"{n}.json").write_text(json.dumps(s, indent=2))
PY
cd $W
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32 MDLARC_NEO_OUTPUT_RULES=0
switches() { $PY -c 'import json, os, sys; json.dump({k: v for k, v in sorted(os.environ.items()) if k.startswith("MDLARC_NEO_")}, open(sys.argv[1], "w"), indent=1)' specs/neo/$1.environment.json; echo >> specs/neo/$1.environment.json; }
[ "$ONLY" = new ] || switches $1
[ "$ONLY" = known ] || MDLARC_NEO_BOOK_KEPT=$KEPT switches $NEXT
MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} nohup bash -c '
[ "$1" = new ] || "$2" launch_run.py --config "specs/neo/$3.json" > "$5/$3.log" 2>&1
[ "$1" = known ] && exit
[ -f "$6" ] || { echo "no network came out, so the new tasks are not learned" >> "$5/$3.log"; exit 1; }
MDLARC_NEO_BOOK_KEPT=$7 "$2" launch_run.py --config "specs/neo/$4.json" > "$5/$4.log" 2>&1
' both "$ONLY" "$PY" "$1" "$NEXT" "$R" "$FIRST" "$KEPT" > /dev/null 2>&1 &
echo "$1 ($3, seed $SEED; $([ "$ONLY" = new ] || echo "$EPOCHS epochs on known tasks")$([ "$ONLY" = both ] && echo ", then ")$([ "$ONLY" = known ] || echo "$SECOND on new ones")) on GPU $2 pid $!, log $R/$([ "$ONLY" = new ] && echo $NEXT || echo $1).log"
