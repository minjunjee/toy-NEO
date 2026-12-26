#!/bin/bash
# ./gpu.sh <1|3> "<args of train.py>" ["<args>" ...]   several short trainings side by side under one lock, at most 24 minutes; all of them together 9 GiB
G=$1; shift
W=$(cd "$(dirname "$0")" && pwd); S=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks
case $G in 1) U=GPU-50776127-27b1-9aa1-3419-85b292da4f04;; 3) U=GPU-a7b392fa-70f7-934d-38c5-898360e57d31;; *) echo "card 1 or 3"; exit 1;; esac
export CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python
exec 9>>$S/gpu$G.lock; flock 9
free=$(nvidia-smi --id=$U --query-gpu=memory.free --format=csv,noheader,nounits)
if [ "$free" -lt 11264 ]; then echo "card $G has $free MiB free, not started"; exit 1; fi
mem=$(awk "BEGIN{print 9/$#}")
t0=$(date +%s); cd $W
for a in "$@"; do
  set -- $a
  if [[ $1 == *.py ]]; then timeout 1450 nice -n 10 $PY -B $a 9>&- & else timeout 1450 nice -n 10 $PY -B train.py --mem $mem $a 9>&- & fi
done
wait
t1=$(date +%s); echo "$(TZ=Asia/Seoul date '+%F %T') card $G $(( (t1-t0+30)/60 )) min $((t1-t0)) s" >> $W/logs/gpu_time.txt
