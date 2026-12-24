#!/bin/bash
# mdlarc_neo_primitives_measure.sh <run> <GPU 0-3 | cpu> [checkpoint, a path] [name of the results] [more arguments of mdl_primitives.py]
# Is a code of a run of NEO on ARC one primitive that tasks share? (docs/reports/2026-12-23-neo-on-arc-design.md, section 11)
# docs/reports/neo-on-arc/<name>-primitives.json, and with every single answer runs_mdlarc/programs/<name>-primitives.json. 400 tasks and 16 grids of each
# take 5 GiB of a GPU and 2 to 6 minutes, depending on what else runs there. On the CPU, which leaves the GPUs to the training runs, it asks 60 small tasks
# and 5 small grids unless told otherwise, about 15 minutes.
#   mdlarc_neo_primitives_measure.sh neo_on_arc_base_spliced_s42 1
#   mdlarc_neo_primitives_measure.sh neo_on_arc_base_spliced_s42 cpu <runs>/neo-on-arc-base-spliced-s42-d384-e330/pretrain/tiny.epoch150.pt neo_on_arc_base_spliced_s42_e150
# A run that did not write down its switches (before 2026-12-23 20:59) is taken for NEO with 512 codes; PROGRAM=vectors in the environment says otherwise.
set -e
[ "$2" = cpu ] || { [ "$2" -ge 0 ] && [ "$2" -le 3 ]; } || { echo "GPU 0 to 3, or cpu"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; NAME=${4:-$1}
C=${3:-$R/$(echo $1 | tr _ -)-d384-e330/pretrain/tiny.pt}; [ -f $C ] || { echo "no checkpoint $C"; exit 1; }
KEEP=${KEEP:-$R/programs}; REPORT=${REPORT:-/home/minjun_dev/toy-NEO/docs/reports/neo-on-arc}; mkdir -p $KEEP $REPORT
OWN=$E/mdl_work/$1; [ -d $OWN/src ] || { echo "no copy of the code $OWN/src"; exit 1; }
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=${PROGRAM:-codes} MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
[ ! -f $OWN/specs/neo/$1.environment.json ] || while IFS= read -r V; do export "$V"; done < <($E/venv_mdl211/bin/python -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $OWN/specs/neo/$1.environment.json)
if [ "$2" = cpu ]; then
  export CUDA_VISIBLE_DEVICES=; HOW="--cpu --threads $OMP_NUM_THREADS --tasks 60 --grids 5 --task-tokens 1100 --grid-tokens 350 --edit-tokens 450 --edit-grids 4 --tokens 6000"
else
  export CUDA_VISIBLE_DEVICES=${U[$2]}; HOW=
  FREE=$(($(nvidia-smi --id=${U[$2]} --query-gpu=memory.free --format=csv,noheader,nounits) / 1024)); [ $FREE -ge 12 ] || { echo "GPU $2 has $FREE GiB free, this needs 12"; exit 1; }
fi
cd /home/minjun_dev/toy-NEO
$E/venv_mdl211/bin/python scripts/arc/mdl_primitives.py --code $OWN/src --rules $E/mdlARC_neo_spliced/src --assets $OWN/assets --checkpoint $C --out $KEEP/$NAME-primitives.json $HOW "${@:5}"
# The repository keeps the results; the single answers stay on the big disk.
$E/venv_mdl211/bin/python -c 'import json, sys; json.dump({k: v for k, v in json.load(open(sys.argv[1])).items() if not k.startswith("rows")}, open(sys.argv[2], "w"), indent=1)' $KEEP/$NAME-primitives.json $REPORT/$NAME-primitives.json
echo "$(TZ=Asia/Seoul date +%H:%M) measured the primitives of $NAME"
