#!/bin/bash
# gpu.sh <GiB that have to be free> <minutes at most> <command ...>   one job on card 2 behind gpu2.lock; writes when and how long into tests/out/gpu_time.txt
B=$(cd "$(dirname "$0")/.." && pwd); U=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9; need=$1; most=$2; shift 2
exec 9>> $B/gpu2.lock; flock 9; free=$(nvidia-smi --id=$U --query-gpu=memory.free --format=csv,noheader,nounits); [ "$free" -ge $((need * 1024)) ] || { echo "only $free MiB free, not started"; exit 1; }
t=$(date +%s); CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True} timeout $((most * 60)) nice -n 10 "$@" 9>&-; r=$?
echo "$(TZ=Asia/Seoul date '+%F %T') $(( $(date +%s) - t )) s exit $r: $*" | cut -c1-300 >> $B/tests/out/gpu_time.txt; exit $r
