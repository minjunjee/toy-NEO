#!/bin/bash
# go_gate3.sh <minutes of this turn> <updates in all> <card UUID> : the arms of LIMITS.md side by side, one turn, each capped at 10 GiB (about 4.4 in fact; 6 an arm and 1 more must be free at the start, else exit 3). Call it again until all say "turn over at update N of N".
# An arm is <few|colour>_<practice|untold|plain>: 64 or 256 first codes; practice: 8 of 24 tasks practised, each choice twice in a batch, and the colour told, there and in the ordinary one-colour tasks; untold: practised, nothing told; plain: gate 2's arm "right" again. TWICE, ONE, NAMES, WEIGHT as in gate3.py; an arm goes on only with the same ones. ARMS="few_practice" for one of them.
W=$(cd "$(dirname "$0")" && pwd); U=$3; [[ $U =~ ^GPU-[0-9a-f-]{36}$ ]] || { echo "third argument: the UUID of the card"; exit 1; }; ARMS=${ARMS:-few_practice colour_practice}
export CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MIX=1 TAKE=right FIRST=${FIRST:-1000} WEIGHT=${WEIGHT:-.1}; unset SMOKE NET; PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python; X=${TRIAL:+_trial}
free=$(nvidia-smi --id=$U --query-gpu=memory.free --format=csv,noheader,nounits); need=$(( $(wc -w <<< "$ARMS") * 6144 + 1024 )); [ "$free" -lt $need ] && { echo "only $free MiB free, $need wanted, not started"; exit 3; }
t0=$(date +%s); cd $W; mkdir -p logs; echo "start $(TZ=Asia/Seoul date '+%F %T') $ARMS"; P=(); bad=0
for a in $ARMS; do case ${a#*_} in practice) p=8 t=1;; untold) p=8 t=0;; plain) p=0 t=0;; *) echo "no such arm: $a"; exit 1;; esac
  PRACTICE=$p TELL=$t NAME=_${a#*_}$X nice -n 5 $PY -B gate3.py ${a%_*} $1 $2 >> logs/gate3_$a$X.txt 2>&1 & P+=($!); done; echo "processes ${P[*]}"; for p in ${P[@]}; do wait $p || bad=1; done
echo "$(TZ=Asia/Seoul date '+%F %T') $U $(( $(date +%s) - t0 )) s: gate3.py $ARMS$X $1 $2" | tee -a logs/gpu_time.txt; for a in $ARMS; do tail -n 1 logs/gate3_$a$X.txt; done; exit $bad
