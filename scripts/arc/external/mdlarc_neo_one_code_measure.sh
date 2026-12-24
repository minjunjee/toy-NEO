#!/bin/bash
# mdlarc_neo_one_code_measure.sh <run> <GPU 0-3> [checkpoint, a path] [name of the results]
# Which code of an operation's program decides what is done (docs/reports/2026-12-23-neo-on-arc-design.md, section 13)? For runs with SPLICED_PLACE=off.
# docs/reports/neo-on-arc/<name>-one-code.json. 5 GiB of a GPU, 3 to 10 minutes.
set -e
[ "$2" -ge 0 ] && [ "$2" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; OWN=$E/mdl_work/$1; NAME=${4:-$1}
C=${3:-$R/$(echo $1 | tr _ -)-d384-e330/pretrain/tiny.pt}; REPORT=${REPORT:-/home/minjun_dev/toy-NEO/docs/reports/neo-on-arc}
for F in $C $OWN/src/common.py $OWN/specs/neo/$1.environment.json; do [ -f $F ] || { echo "no $F"; exit 1; }; done
while IFS= read -r V; do export "$V"; done < <($E/venv_mdl211/bin/python -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $OWN/specs/neo/$1.environment.json)
export CUDA_VISIBLE_DEVICES=${U[$2]} OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
FREE=$(($(nvidia-smi --id=${U[$2]} --query-gpu=memory.free --format=csv,noheader,nounits) / 1024)); [ $FREE -ge 10 ] || { echo "GPU $2 has $FREE GiB free, this needs 10"; exit 1; }
cd /home/minjun_dev/toy-NEO
$E/venv_mdl211/bin/python scripts/arc/mdl_one_code.py --code $OWN/src --rules $E/mdlARC_neo_spliced/src --assets $OWN/assets --checkpoint $C --out $REPORT/$NAME-one-code.json
echo "$(TZ=Asia/Seoul date +%H:%M) measured the codes of the operations of $NAME"
