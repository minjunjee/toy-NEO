#!/bin/bash
# run.sh <run> <script> [args]    under the run's own switches, GPU 2 only, not without 16 GiB free (6 for us, 10 to spare)
G=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9; E=/data/minjun_dev/toy-NEO/arc/external; F=$E/mdl_work/$1/specs/neo/$1.environment.json; H=$(cd "$(dirname "$0")" && pwd)
FREE=$(nvidia-smi --id=$G --query-gpu=memory.free --format=csv,noheader,nounits); [ $FREE -ge 16384 ] || { echo "only $FREE MiB free on GPU 2"; exit 1; }
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32
[[ $1 != *vectors* ]] || export MDLARC_NEO_PROGRAM=vectors
[ $1 != neo_once_rearc ] || export MDLARC_NEO_PROGRAM=off
[ ! -f $F ] || while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $F)
export RUN=$1 CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
echo "$(TZ=Asia/Seoul date +%H:%M) $1 ${CKPT:-tiny.pt} $2 ${*:3} ($FREE MiB free)" >> $H/runs.log
cd $H; exec timeout 1750 $E/venv_mdl211/bin/python -B "$2" "${@:3}"
