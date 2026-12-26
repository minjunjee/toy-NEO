#!/bin/bash
# gpu.sh <GiB wanted> <command>...     card 2 alone, under its lock, when so much is free
W=$1; shift; exec 9> /tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/closed_steps/build/gpu2.lock; flock 9
export CUDA_VISIBLE_DEVICES=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 OMP_NUM_THREADS=8
for i in $(seq 60); do F=$(nvidia-smi --id=$CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits); [ $F -ge $((W * 1024)) ] && break; sleep 5; done; echo "$(TZ=Asia/Seoul date +%H:%M:%S) lock taken, $F MiB free"; [ $F -ge $((W * 1024)) ] || exit 1
nice -n 10 "$@"; R=$?; echo "$(TZ=Asia/Seoul date +%H:%M:%S) ended with $R"; exit $R
