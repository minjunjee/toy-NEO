#!/bin/bash
# run.sh <run> <GPU 0-3> <script.py> [arguments]     a script of this folder on a trained run, under the switches the run was trained with (a run before 2026-12-23 20:59 wrote none: NEO with 512 codes)
#   run.sh neo_on_arc_rearc_spliced_off_s42 1 colour_codes.py            is there one code for each colour, and does it mean that colour in ARC's own rules? 2 GiB, a minute; docs/reports/neo-on-arc/<run>-colours.json
#   CKPT=tiny.epoch100.pt run.sh ..                                      a checkpoint in the middle of training
[ $# -ge 3 ] && [[ $2 =~ ^[0-3]$ ]] || { echo "run.sh <run> <GPU 0-3> <script.py> [arguments]"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; F=$E/mdl_work/$1/specs/neo/$1.environment.json
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32
[ ! -f $F ] || while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $F)
export CUDA_VISIBLE_DEVICES=${U[$2]} OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
exec $E/venv_mdl211/bin/python -B "$(dirname "$0")/$3" "$1" "${@:4}"
