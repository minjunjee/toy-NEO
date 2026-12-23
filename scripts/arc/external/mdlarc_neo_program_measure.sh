#!/bin/bash
# mdlarc_neo_program_measure.sh <run> <GPU 0-3> <program: codes|vectors|off> [codebook entries] [checkpoint, a path] [name of the results]
# What the program of a finished run of NEO on ARC is used for and what its codes mean (docs/reports/2026-12-23-neo-on-arc-design.md, section 4):
# docs/reports/neo-on-arc/<name>-use.json and the reading runs_mdlarc/programs/<name>.npz, 32 views a task, for mdl_programs.py compare.
# `off` is the comparison model that passes one free vector a pair; it has no program to replace, so it is only read.
set -e
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}   # without it torch takes all 256 cores and crawls when others use them
[ "$2" -ge 0 ] && [ "$2" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; NAME=${6:-$1}
C=${5:-$R/$(echo $1 | tr _ -)-d384-e330/pretrain/tiny.pt}
[ -f $C ] || { echo "no checkpoint $C"; exit 1; }
cd /home/minjun_dev/toy-NEO; mkdir -p docs/reports/neo-on-arc $R/programs
# A run started since 2026-12-23 20:59 wrote down its switches; it is measured under those and with its own copy of the code.
OWN=$E/mdl_work/$1; SRC=$E/mdl_work/neo_on_arc_base_s42/src
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=$3 MDLARC_NEO_BOOK_ENTRIES=${4:-512} MDLARC_NEO_BOOK_SIZE=32 CUDA_VISIBLE_DEVICES=${U[$2]}
if [ -f $OWN/specs/neo/$1.environment.json ]; then
  SRC=$OWN/src
  while IFS= read -r V; do export "$V"; done < <($E/venv_mdl211/bin/python -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $OWN/specs/neo/$1.environment.json)
  [ "$MDLARC_NEO_PROGRAM" = "$3" ] || { echo "$1 was trained with a program of $MDLARC_NEO_PROGRAM, not $3"; exit 1; }
fi
$E/venv_mdl211/bin/python scripts/arc/mdl_programs.py read --code $SRC --checkpoint $C --out $R/programs/$NAME.npz
[ $3 = off ] || $E/venv_mdl211/bin/python scripts/arc/mdl_program_use.py --code $SRC --checkpoint $C --reading $R/programs/$NAME.npz --out docs/reports/neo-on-arc/$NAME-use.json
echo "$(TZ=Asia/Seoul date +%H:%M) measured $NAME"
