#!/bin/bash
# go_gate2.sh <minutes of this turn> <updates in all> <card UUID> : the four arms of LIMITS.md side by side, one turn, each at most 6 GiB (about 4.4 in fact). Call it again until all say "turn over at update N of N".
# An arm is <colour|few>_<cost|right>: 256 or 64 first codes; another task's code is taken under 4 nats as in the first gate, or also when every cell comes out right with it. ARMS="colour_right few_right" for some of them.
# The lock for small jobs of card 2 is NOT taken: the turn is long, and the card has room for it beside a small test.
W=$(cd "$(dirname "$0")" && pwd); U=$3; [[ $U =~ ^GPU-[0-9a-f-]{36}$ ]] || { echo "third argument: the UUID of the card"; exit 1; }; ARMS=${ARMS:-colour_cost colour_right few_cost few_right}
export CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MIX=1 FIRST=${FIRST:-1000}; PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python
free=$(nvidia-smi --id=$U --query-gpu=memory.free --format=csv,noheader,nounits); need=$(( $(wc -w <<< "$ARMS") * 6144 + 1024 )); [ "$free" -lt $need ] && { echo "only $free MiB free, $need wanted, not started"; exit 3; }
t0=$(date +%s); cd $W; mkdir -p logs; echo "start $(TZ=Asia/Seoul date '+%F %T') $ARMS"; P=(); bad=0
for a in $ARMS; do TAKE=${a#*_} NAME=_${a#*_} nice -n 5 $PY -B gate2.py ${a%_*} $1 $2 >> logs/gate2_$a.txt 2>&1 & P+=($!); done; echo "processes ${P[*]}"; for p in ${P[@]}; do wait $p || bad=1; done
echo "$(TZ=Asia/Seoul date '+%F %T') $U $(( $(date +%s) - t0 )) s: gate2.py $ARMS $1 $2" | tee -a logs/gpu_time.txt; for a in $ARMS; do tail -n 1 logs/gate2_$a.txt; done; exit $bad
