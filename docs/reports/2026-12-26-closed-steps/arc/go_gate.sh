#!/bin/bash
# go_gate.sh <minutes of this turn> <updates in all> : both arms of gate.py side by side on card 3, one turn, at most 10.4 GiB together. Call it again until both say "turn over at update N of N". ARMS=whole for one alone (4.4 GiB).
S=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks; W=$(cd "$(dirname "$0")" && pwd); U=${CARD:-GPU-a7b392fa-70f7-934d-38c5-898360e57d31}
export CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python
exec 9>>$S/gpu3.lock; flock 9; free=$(nvidia-smi --id=$U --query-gpu=memory.free --format=csv,noheader,nounits); [ "$free" -lt 12288 ] && { echo "only $free MiB free, not started"; exit 1; }
t0=$(date +%s); cd $W; echo "start $(TZ=Asia/Seoul date '+%F %T')"
for a in ${ARMS:-whole half}; do nice -n 10 $PY -B gate.py $a $1 $2 >> logs/gate_$a.txt 2>&1 9>&- & done; wait
echo "$(TZ=Asia/Seoul date '+%F %T') card 3 $(( $(date +%s) - t0 )) s: gate.py ${ARMS:-whole half} $1 $2" | tee -a logs/gpu_time.txt; tail -n 2 logs/gate_*.txt
