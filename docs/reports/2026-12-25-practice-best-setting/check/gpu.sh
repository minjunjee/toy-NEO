#!/bin/bash
# gpu.sh <command ..>: on GPU 1, if 15 GiB stay free beside my 7
U=GPU-50776127-27b1-9aa1-3419-85b292da4f04; F=$(($(nvidia-smi --id=$U --query-gpu=memory.free --format=csv,noheader,nounits) / 1024)); echo "$(TZ=Asia/Seoul date +%T) KST, GPU 1 has $F GiB free"
[ $F -ge 22 ] || { echo "too little"; exit 1; }
CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 exec "$@"
