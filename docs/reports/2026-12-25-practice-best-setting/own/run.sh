#!/bin/bash
# run.sh <run> <script.py> [arguments]    a script of this folder on a trained run, under the switches it was trained with; GPU 1 only, and only if 15 GiB stay free beside my 7.   CKPT=tiny.epoch200.pt before it: another checkpoint
G=GPU-50776127-27b1-9aa1-3419-85b292da4f04; H=$(cd "$(dirname "$0")" && pwd); E=/data/minjun_dev/toy-NEO/arc/external; F=$E/mdl_work/$1/specs/neo/$1.environment.json
FREE=$(($(nvidia-smi --id=$G --query-gpu=memory.free --format=csv,noheader,nounits) / 1024)); [ $FREE -ge 22 ] || { echo "GPU 1 has $FREE GiB free, this needs 22"; exit 1; }
if [ -f "$F" ]; then while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' "$F")
else export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32; fi
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$H/tools
exec $E/venv_mdl211/bin/python -B "$H/$2" "$1" "${@:3}"
