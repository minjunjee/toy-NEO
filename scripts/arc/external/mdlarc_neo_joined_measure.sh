#!/bin/bash
# mdlarc_neo_joined_measure.sh <run> <GPU 0-3> [every|final|sleep|e050]
# Can the run carry out programs put together from the readings of other tasks, and do tasks that share a part share its codes? scripts/arc/mdl_joined.py on the
# checkpoints of the pretraining, every fifty epochs and the last (every, the default) or the last alone (final), on the network after its sleep (sleep), or on one
# kept checkpoint while the run goes on (e050, e100, ..). The kept checkpoints tell how the answers to tasks never met change while tasks go by. Results: docs/reports/neo-on-arc/<run>_<e050|..|last|sleep>-joined.json, with the
# answers one by one for the last and the sleep.
set -e
[ "$2" -ge 0 ] && [ "$2" -le 3 ] || { echo "GPU 0 to 3 only"; exit 1; }
U=(GPU-c861f2ac-33da-9aee-cb8c-422d510234b8 GPU-50776127-27b1-9aa1-3419-85b292da4f04 GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 GPU-a7b392fa-70f7-934d-38c5-898360e57d31)
E=/data/minjun_dev/toy-NEO/arc/external; R=/data/minjun_dev/toy-NEO/runs_mdlarc; J=${JOINED:-/data/minjun_dev/toy-NEO/arc/joined}; OWN=$E/mdl_work/$1
REPORT=${REPORT:-/home/minjun_dev/toy-NEO/docs/reports/neo-on-arc}; mkdir -p $REPORT $R/programs
P=$(ls -d $R/$(echo $1 | tr _ -)-d384-e*); S=$P/finetunes/sleep/tiny.pt; P=$P/pretrain; WHAT=${3:-every}
case $WHAT in every) L="$(ls $P/tiny.epoch*.pt 2>/dev/null || true) $P/tiny.pt";; final) L=$P/tiny.pt;; sleep) L=$S;; e[0-9][0-9][0-9]) L=$P/tiny.epoch${WHAT#e}.pt;;
  *) echo "every, final, sleep or e050"; exit 1;; esac
for C in $L; do [ -f $C ] || { echo "no checkpoint $C"; exit 1; }; done
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=${U[$2]}
while IFS= read -r V; do export "$V"; done < <($E/venv_mdl211/bin/python -c 'import json, sys; [print(f"{k}={v}") for k, v in json.load(open(sys.argv[1])).items()]' $OWN/specs/neo/$1.environment.json)
cd /home/minjun_dev/toy-NEO
PRACTICE=; [ -n "$MDLARC_NEO_JOINED" ] && [ -f $MDLARC_NEO_JOINED/practice.json ] && PRACTICE="--practice $MDLARC_NEO_JOINED/practice.json"
for C in $L; do
  N=$(basename $C .pt | sed 's/tiny.epoch/e/; s/^tiny$/last/'); [ $WHAT = sleep ] && N=sleep
  $E/venv_mdl211/bin/python scripts/arc/mdl_joined.py --code $OWN/src --checkpoint $C --tasks $J/test_packed $PRACTICE --out $R/programs/$1_$N-joined.json
  $E/venv_mdl211/bin/python -c 'import json, sys; json.dump({k: v for k, v in json.load(open(sys.argv[1])).items() if k not in ("right", "families") or sys.argv[3] in ("last", "sleep")}, open(sys.argv[2], "w"))' $R/programs/$1_$N-joined.json $REPORT/$1_$N-joined.json $N
done
echo "$(TZ=Asia/Seoul date +%H:%M) measured $1"
