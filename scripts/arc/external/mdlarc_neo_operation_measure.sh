#!/bin/bash
# mdlarc_neo_operation_measure.sh <run> <GPU 0-3> <program: codes|vectors>
# Does a finished run of NEO on ARC hold an added operation in a code of its own? (docs/reports/2026-12-23-neo-on-arc-design.md, section 8)
# docs/reports/neo-on-arc/<run>-operations.json and runs_mdlarc/programs/<run>-operations.npz, for mdl_operation_use.py --compare.
set -e
[ "$2" -ge 0 ] && [ "$2" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc
C=$R/$(echo $1 | tr _ -)-d384-e330/pretrain/tiny.pt; [ -f $C ] || { echo "no checkpoint $C"; exit 1; }
cd /home/minjun_dev/toy-NEO; mkdir -p docs/reports/neo-on-arc $R/programs
OWN=$E/mdl_work/$1; SRC=$E/mdl_work/neo_on_arc_base_s42/src
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=$3 MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32 CUDA_VISIBLE_DEVICES=${U[$2]} OMP_NUM_THREADS=4
if [ -f $OWN/specs/neo/$1.environment.json ]; then
  SRC=$OWN/src
  while IFS= read -r V; do export "$V"; done < <($E/venv_mdl211/bin/python -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $OWN/specs/neo/$1.environment.json)
  [ "$MDLARC_NEO_PROGRAM" = "$3" ] || { echo "$1 was trained with a program of $MDLARC_NEO_PROGRAM, not $3"; exit 1; }
fi
$E/venv_mdl211/bin/python scripts/arc/mdl_operation_use.py --code $SRC --rules $E/mdlARC_neo_next/src --checkpoint $C --memory 0.25 --out $R/programs/$1-operations.json
# The repository keeps the results; the answers to every single question stay beside the reading.
$E/venv_mdl211/bin/python -c 'import json, sys; json.dump({k: v for k, v in json.load(open(sys.argv[1])).items() if not k.startswith(("rows", "put in, task"))}, open(sys.argv[2], "w"), indent=1)' $R/programs/$1-operations.json docs/reports/neo-on-arc/$1-operations.json
echo "$(TZ=Asia/Seoul date +%H:%M) measured the operations of $1"
