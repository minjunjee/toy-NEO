#!/bin/bash
# run.sh <run> <GPU 0-3> <script.py> [arguments]     a script of this folder on a run of NEO, under the switches the run was trained with. One job at a time on a card (gpuN.lock), 9 GiB at most, wants 12 GiB free.
# CKPT=tiny.epoch150.pt before it: a checkpoint in the middle. The card also carries a training: every minute here slows that one.
[ $# -ge 3 ] && [[ $2 =~ ^[0-3]$ ]] || { sed -n 2,3p "$0"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
H=$(cd "$(dirname "$0")" && pwd); E=/data/minjun_dev/toy-NEO/arc/external; F=${MDL_WORK:-$E/mdl_work}/$1/specs/neo/$1.environment.json; LOCKS=$H/../..; [ -e $LOCKS/gpu1.lock ] || LOCKS=$H      # beside the other agents' locks while this folder stands in many_tasks/final
unset ${!MDLARC_NEO_@}; [ -f $F ] || { echo "no $F"; exit 1; }
while IFS= read -r V; do export "$V"; done < <(python3 -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $F)
export CUDA_VISIBLE_DEVICES=${U[$2]} OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$H:$H/tools
echo "waits for the card $(TZ=Asia/Seoul date '+%H:%M:%S') KST: $*"
exec flock $LOCKS/gpu$2.lock bash -c 'FREE=$(($(nvidia-smi --id=$CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits) / 1024)); echo "start $(TZ=Asia/Seoul date +%H:%M:%S) KST, $FREE GiB free"; [ $FREE -ge 12 ] || { echo "too little memory free"; exit 1; }; S=$(date +%s); "$@"; R=$?; echo "end $(TZ=Asia/Seoul date +%H:%M:%S) KST, $(($(date +%s) - S)) s on the card"; exit $R' x $E/venv_mdl211/bin/python -B "$H/$3" "$1" "${@:4}"
