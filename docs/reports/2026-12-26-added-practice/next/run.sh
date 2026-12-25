#!/bin/bash
# run.sh <run> <script.py> [arguments]   GPU 0 only; waits for 14 GiB free (8 for it, 6 left over)
U=GPU-c861f2ac-33da-9aee-cb8c-422d510234b8; H=$(cd "$(dirname "$0")" && pwd); E=/data/minjun_dev/toy-NEO/arc/external; F=$E/mdl_work/$1/specs/neo/$1.environment.json
for i in $(seq 60); do FREE=$(($(nvidia-smi --id=$U --query-gpu=memory.free --format=csv,noheader,nounits) / 1024)); [ $FREE -ge 14 ] && break; sleep 20; done; [ $FREE -ge 14 ] || { echo "GPU 0 has $FREE GiB free, this needs 14"; exit 1; }
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once
[ $1 = neo_once_rearc ] || export MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32
[ ! -f $F ] || while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $F)
export CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
echo "start $(TZ=Asia/Seoul date '+%F %H:%M:%S') KST $* free $FREE GiB pid $$"
exec $E/venv_mdl211/bin/python -B "$H/$2" "$1" "${@:3}"
