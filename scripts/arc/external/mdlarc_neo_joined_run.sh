#!/bin/bash
# mdlarc_neo_joined_run.sh <name> <GPU 0-3> <form> [epochs] [epochs of the sleep] [training seed]
# One run of the plan docs/reports/2026-12-24-composable-codes-plan.md, in the modified copy mdlARC_neo_joined (mdlARC_neo_spliced with mdlarc_neo_joined.patch):
# pretraining without the evaluation tasks, their answers by reading only, 180 epochs on their demonstrations, their answers again. The first night:
#   rearc      NEO on training tasks that come back: RE-ARC, 380 tasks x 10 questions an epoch
#   own        NEO on tasks put together from 530 parts of the programs of these tasks, 152 families x 25 questions an epoch; the asked task is shown with four pairs of its own
#   beside     the same questions; the asked task is shown with one pair of each of four other tasks, two that share its front and two that share its back
#   again      as beside, but the 152 families of the first epoch come in every epoch, with new pairs
# For later nights:
#   orderless  as beside, but every iteration reads all six codes at once
#   halves     as beside, but the executor is handed codes 1 to 3 of the two that share the front and codes 4 to 6 of the two that share the back alone
#   plain      Looped mdlARC without a program on the questions of `own`
# All forms have the same number of sequences and none is trained on the 20 kept-out tasks. The model code and the files come from mdlarc_neo_joined_make.sh (JOINED below).
# NEO is judged by votes over 80 views, as before; `plain` is ranked by likelihood too, as the two-stage run it is compared with, and reports both.
# VIEWS=2 in the environment decodes 2 views, for a short test of the whole chain: VIEWS=2 mdlarc_neo_joined_run.sh try_beside_s42 0 beside 2 1
# It then needs 57 GiB all the same. The run is refused when its data are not there yet, or when the GPU is held by another run or has less memory free. With WAIT=1 in the
# environment it looks again every five minutes instead, and starts once nothing stands in the way. No two runs should wait for the same GPU:
#   WAIT=1 nohup scripts/arc/external/mdlarc_neo_joined_run.sh joined_rearc_s42 2 rearc > /data/minjun_dev/toy-NEO/runs_mdlarc/wait_joined_rearc_s42.log 2>&1 &
set -e
[ "$2" -ge 0 ] && [ "$2" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
case "$3" in rearc|own|beside|again|orderless|halves|plain) ;; *) echo "form rearc, own, beside, again, orderless, halves or plain"; exit 1;; esac
[[ $1 == *_$3_* ]] || { echo "the name $1 does not say _$3_"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; J=${JOINED:-/data/minjun_dev/toy-NEO/arc/joined}; W=$E/mdl_work/$1; C=$E/mdlARC_neo_joined
EPOCHS=${4:-330}; SLEEP=${5:-180}; SEED=${6:-42}; NEED=57
[ -d $W ] && { echo "$W exists"; exit 1; }
A=$J/assets_stream; [ $3 = rearc ] && A=$J/assets_rearc
STREAM=$J/stream_packed; [ $3 = again ] && STREAM=$J/stream_again_packed
ready() {                                                                       # can the run start now? If not it says why
  local F P FREE
  [ -f $C/src/joined_stream.py ] || { echo "no $C yet: mdlarc_neo_joined_make.sh"; return 1; }
  for F in challenges.json priv_challenges.json solutions.json rearc_challenges.json; do [ -e $A/$F ] || { echo "no $A/$F yet: mdlarc_neo_joined_make.sh"; return 1; }; done
  [ $3 = rearc ] || [ -e $STREAM/about.json ] || { echo "no $STREAM/about.json yet: mdlarc_neo_joined_make.sh"; return 1; }
  for P in $(pgrep -u "$(id -u)" -f "launch_run.py --config"); do grep -qz "^CUDA_VISIBLE_DEVICES=${U[$2]}" /proc/$P/environ 2>/dev/null && { echo "GPU $2 is held by pid $P"; return 1; }; done
  FREE=$(nvidia-smi --id=${U[$2]} --query-gpu=memory.free --format=csv,noheader,nounits 2>&1)
  [[ $FREE =~ ^[0-9]+$ ]] || { echo "nvidia-smi does not tell the free memory of GPU $2: $FREE"; return 1; }
  [ $((FREE / 1024)) -ge $NEED ] || { echo "GPU $2 has $((FREE / 1024)) GiB free, this run needs $NEED"; return 1; }
}
until ready "$@"; do [ -n "$WAIT" ] || exit 1; echo "$(TZ=Asia/Seoul date +%H:%M) $1 waits"; sleep ${EVERY:-300}; done
[ $3 = rearc ] || $E/venv_mdl211/bin/python - $STREAM/about.json $EPOCHS <<'PY'
import json, sys
about = json.load(open(sys.argv[1]))
if about["families an epoch"] != 152 or about["files"] < int(sys.argv[2]):
    sys.exit(f"the stream has {about['files']} epochs of {about['families an epoch']} families, this run needs {sys.argv[2]} of 152")
PY
[ -d $W ] && { echo "$W exists"; exit 1; }
rsync -a --exclude runs --exclude assets --exclude __pycache__ $C/ $W/
ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
mkdir -p $W/specs/neo $W/assets
cp $A/challenges.json $A/priv_challenges.json $A/solutions.json $W/assets/; ln -s $(readlink -f $A/rearc_challenges.json) $W/assets/rearc_challenges.json
$E/venv_mdl211/bin/python - $1 $3 $EPOCHS $SLEEP $SEED ${VIEWS:-80} <<'PY'
import json, sys
from pathlib import Path
name, form, epochs, sleep, seed, views = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:])
d = json.loads(Path("/home/minjun_dev/toy-NEO/configs/arc_mdl/twostage_rearc_b16.json").read_text())
d.update(run_name=name.replace("_", "-") + f"-d384-e{epochs}", skip_data_build=True)
d["defaults"].update(epochs=epochs, seed=seed)
d["pretrain"]["epochs"], d["finetune_defaults"]["epochs"] = epochs, sleep
d["eval_defaults"].update(batch_size=96, inference_rescore=form == "plain")
if views != 80:
    d["eval_defaults"].update(max_augments=views, batch_size=32)
(Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / name / "specs/neo" / f"{name}.json").write_text(json.dumps(d, indent=2))
PY
cd $W
[ $3 = plain ] || export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32
ASK=$3; case $3 in again|orderless) ASK=beside;; esac
if [ $3 = rearc ]; then export MDLARC_NEO_JOINED_LIKE=0.36; else export MDLARC_NEO_JOINED=$STREAM MDLARC_NEO_JOINED_ASK=$ASK; fi
[ $3 = orderless ] && export MDLARC_NEO_PROGRAM_READ=all
$E/venv_mdl211/bin/python -c 'import json, os, sys; json.dump({k: v for k, v in sorted(os.environ.items()) if k.startswith("MDLARC_NEO_")}, open(sys.argv[1], "w"), indent=1)' specs/neo/$1.environment.json; echo >> specs/neo/$1.environment.json
MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} nohup $E/venv_mdl211/bin/python launch_run.py --config specs/neo/$1.json > $R/$1.log 2>&1 &
echo "$1 ($3; $EPOCHS epochs, sleep $SLEEP, seed $SEED) on GPU $2 pid $!"
