#!/bin/bash
# run.sh <run> <GPU 0-3> <script.py> [arguments]    a script of this folder on a trained run, under its own switches, not without 8 GiB free, not longer than 30 minutes (table.py goes on where it stopped)
#   colour.py   colour codes of other rules put in: painted in that colour?      table.py   how many of the 400 tasks are written in two shared parts, by what the parts do      number.py   the same by equal numbers
#   geometry.py, rounding.py   what the vectors hold before a code is chosen. Results in /data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes/out
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31); [[ $2 =~ ^[0-3]$ ]] || { echo "GPU 0 to 3 only"; exit 1; }; G=${U[$2]}; H=$(cd "$(dirname "$0")" && pwd); E=/data/minjun_dev/toy-NEO/arc/external; F=$E/mdl_work/$1/specs/neo/$1.environment.json
for i in $(seq 40); do FREE=$(($(nvidia-smi --id=$G --query-gpu=memory.free --format=csv,noheader,nounits) / 1024)); [ $FREE -ge 8 ] && break; sleep 30; done; [ $FREE -ge 8 ] || { echo "GPU $2 has $FREE GiB free, this needs 8"; exit 1; }
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32
[ ! -f $F ] || while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $F)
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
exec timeout 1780 $E/venv_mdl211/bin/python -B "$H/$3" "$1" "${@:4}"
