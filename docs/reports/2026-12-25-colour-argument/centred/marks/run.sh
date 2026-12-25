#!/bin/bash
# run.sh <run> <script.py> [arguments]    a script of this folder on a trained run under its own switches. GPU=0..3 (2 unless set), at most 6 GiB, waits until 12 GiB are free, stops after 29 minutes.
#   CHECKPOINT=tiny.epoch150.pt    another checkpoint than the last; tiny.rolling.pt is the newest of a run in training
#   <run> is a name of the launcher or the whole path of a trial's folder; neo_once_rearc and neo_once_base are the runs with one free vector a pair
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31); G=${U[${GPU:-2}]}
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; H=$(cd "$(dirname "$0")" && pwd)
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=${MDLARC_NEO_PROGRAM:-codes} MDLARC_NEO_BOOK_ENTRIES=${MDLARC_NEO_BOOK_ENTRIES:-512} MDLARC_NEO_BOOK_SIZE=${MDLARC_NEO_BOOK_SIZE:-32}
if [[ $1 = /* ]]; then J=$1/environment.json; export RUN=$(basename $1) SRC=${SRC:-$1/source/src} PRETRAIN=${PRETRAIN:-$1/pretrain}
else J=$E/mdl_work/$1/specs/neo/$1.environment.json; export RUN=$1 SRC=${SRC:-$E/mdl_work/$1/src} PRETRAIN=${PRETRAIN:-$R/${1//_/-}-d384-e330/pretrain}; fi
case $1 in neo_once_rearc) export MDLARC_NEO_PROGRAM=off SRC=$E/mdl_work/neo_on_arc_base_s42/src PRETRAIN=$R/neo-once-rearc-rearc-d384-e330/pretrain;;
           neo_once_base) export MDLARC_NEO_PROGRAM=off SRC=$E/mdl_work/neo_on_arc_base_s42/src PRETRAIN=$R/neo-once-base-d384-e330/pretrain;; esac
[ ! -f "$J" ] || while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' "$J")
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
for i in $(seq 60); do FREE=$(nvidia-smi --id=$G --query-gpu=memory.free --format=csv,noheader,nounits); [ $FREE -ge 12000 ] && break; sleep 20; done; [ $FREE -ge 12000 ] || { echo "GPU ${GPU:-2} has $FREE MiB free, this needs 12000"; exit 1; }
exec timeout 1740 $E/venv_mdl211/bin/python -B "$H/$2" "${@:3}"
