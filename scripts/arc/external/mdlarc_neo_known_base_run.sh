#!/bin/bash
# mdlarc_neo_known_base_run.sh <name> <GPU 0-3> <known|new> [epochs] [seed]
# mdlarc_neo_known_run.sh and mdlarc_neo_replay_run.sh for the base setting (no RE-ARC): NEO that learns the 907 known tasks and practises operations, and meets the 400 evaluation tasks only afterwards.
#   known   the finished run it is compared with, with the demonstrations of the 400 evaluation tasks left out and nothing else changed; 330 epochs; then all 400 are read and answered with every weight as it is
#             neo_on_arc_base_spliced_off_bank_all6_known_arc_s42    compared with neo_on_arc_base_spliced_off_bank_all6_s42
#             neo_on_arc_base_spliced_off_all6_known_arc_s42         the control without the 22 practised kinds, compared with neo_on_arc_base_spliced_off_all6_s42
#   new     goes on from the network of <name>: 180 epochs on known and evaluation tasks together, with the recipe of the two-stage run without codes (twostage_base), the practice going on as before and the codebook
#           kept (MDLARC_NEO_BOOK_KEPT=1, mdlarc_neo_kept.patch; KEPT=0 frees it). It is called <name>_learned_replayed; kept_tasks.py and mdl_paired.py find it
# Task files, specification and switches are read from the finished run by mdlarc_neo_known_base.py, which stops when anything else would differ.
# Beside another training: BATCH=16 and _b16 in the name take half the memory. As many sequences and practised questions an update, but in smaller batches, so no longer the finished run's batches.
# VIEWS=2 decodes 2 views instead of 80, for a short test. MDL_WORK and MDL_RUNS name other folders, for a test too.
# Refused when the run exists, when another training holds the GPU (BESIDE=1 allows it), or when the GPU has less free than NEED. Prints the pid of the training itself and how to stop it, never by a pattern (mdlarc_neo_held.sh).
set -e
unset ${!MDLARC_NEO_@}
[[ $2 =~ ^[0-3]$ ]] || { echo "GPU 0 to 3 only"; exit 1; }
[[ $1 =~ ^neo_on_arc_base_spliced_off(_bank)?_all6_known_arc(_b16)?_s[0-9]+$ ]] || { echo "the name is neo_on_arc_base_spliced_off[_bank]_all6_known_arc[_b16]_s<seed>, not $1"; exit 1; }
[[ $3 =~ ^(known|new)$ ]] || { echo "known or new"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd); E=/data/minjun_dev/toy-NEO/arc/external; M=${MDL_WORK:-$E/mdl_work}; R=${MDL_RUNS:-/data/minjun_dev/toy-NEO/runs_mdlarc}; PY=$E/venv_mdl211/bin/python; CODE=$E/mdlARC_neo_bank
PATCH=$HERE/mdlarc_neo_kept.patch; CHECK=$HERE/mdlarc_neo_kept_check.py; [ -f "$PATCH" ] && [ -f "$CHECK" ] || { echo "no mdlarc_neo_kept.patch and its check"; exit 1; }
. $HERE/mdlarc_neo_held.sh
SEED=${5:-${1##*_s}}; [ "$SEED" = "${1##*_s}" ] || { echo "the name says another seed than $SEED"; exit 1; }
BATCH=${BATCH:-32}; VIEWS=${VIEWS:-80}; KEPT=${KEPT:-1}
if [[ $1 == *_b16_* ]]; then [ "$BATCH" = 16 ] || { echo "_b16 in the name, but BATCH is $BATCH"; exit 1; }; elif [ -z "$MDL_WORK" ]; then [ "$BATCH" = 32 ] || { echo "BATCH=$BATCH needs _b16 in the name"; exit 1; }; fi
if [ "$3" = known ]; then NAME=$1; EPOCHS=${4:-330}; NETWORK=-
else
  [ "$KEPT" = 1 ] && NAME=$1_learned_replayed || NAME=$1_learned_replayed_free
  EPOCHS=${4:-180}; [ -f $M/$1/specs/neo/$1.json ] || { echo "no first training $1"; exit 1; }
  NETWORK=$R/$($PY -c 'import json, sys; print(json.load(open(sys.argv[1]))["run_name"])' $M/$1/specs/neo/$1.json)/pretrain/tiny.pt; [ -f $NETWORK ] || { echo "$1 has no last network yet: $NETWORK"; exit 1; }
fi
W=$M/$NAME; [ -d $W ] && { echo "$W exists"; exit 1; }
[ -n "$BESIDE" ] || for P in $(pgrep -u "$(id -u)" -f "launch_run.py --config"); do grep -qz "^CUDA_VISIBLE_DEVICES=${U[$2]}" /proc/$P/environ 2>/dev/null && { echo "GPU $2 is held by pid $P"; exit 1; }; done
[ "$BATCH" -ge 32 ] && NEED=${NEED:-60} || NEED=${NEED:-30}                       # 59.4 GiB of the card measured on 25 December in training, 55.9 of them reserved by it; 57 GiB are kept for decoding. Batches of 16 were not tried
HOLD=${HOLD:-$([ "$BATCH" -ge 32 ] && { [[ $1 == *_bank_* ]] && echo 55 || echo 51; } || echo 0)}         # GiB that the training takes for itself as soon as it starts (reserve/sitecustomize.py); 0 for none
FREE=$(($(nvidia-smi --id=${U[$2]} --query-gpu=memory.free --format=csv,noheader,nounits) / 1024)); [ $FREE -ge $NEED ] || { echo "GPU $2 has $FREE GiB free, this run needs $NEED"; exit 1; }
export MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_CROSS_TAIL=1 MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=512 MDLARC_NEO_BOOK_SIZE=32 MDLARC_NEO_OUTPUT_RULES=0
export MDLARC_NEO_PROGRAM_READ=all MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_PLACE=off
[[ $1 != *_bank_* ]] || export MDLARC_NEO_BANK=$((12 * BATCH / 32))
[ "$3" = known ] || export MDLARC_NEO_BOOK_KEPT=$KEPT
trap '[ -n "$DONE" ] || { [ -d "$W" ] && mv "$W" "$W.refused.$(date +%s)" && echo "not started; what was made of it stands in $W.refused.*"; }' EXIT
mkdir -p $W $R; rsync -a --exclude runs --exclude assets --exclude __pycache__ $CODE/ $W/; patch -s -d $W -p1 --no-backup-if-mismatch < $PATCH
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY -I $CHECK $W $CODE
L=$E/mdl_work/neo_on_arc_base_spliced_off_bank_all6_s42                           # code: that of the finished run with practice, and one file with the patch. Without MDLARC_NEO_BANK it is the control's (scripts/arc/lists/test_loader.py)
for F in $(cd $L && ls launch_run.py src/*.py src/bank_index.npz); do [ $F = src/neo_program.py ] || cmp -s $L/$F $W/$F || { echo "$F is not the one ${L##*/} was trained with"; exit 1; }; done
ln -sfn $E/mdlARC/assets_tmp $W/assets_tmp
$PY -B $HERE/mdlarc_neo_known_base.py $3 $W $NETWORK $EPOCHS $SEED $BATCH $VIEWS $KEPT
[ -z "$ONLY_FILES" ] || { DONE=1; echo "files made in $W, nothing started"; exit 0; }
reserve $HOLD
cd $W; MDLARC_RUNS_DIR=$R CUDA_VISIBLE_DEVICES=${U[$2]} nohup $PY launch_run.py --config specs/neo/$NAME.json > $R/$NAME.log 2>&1 &
BACK=$!; DONE=1; echo "$NAME ($3 tasks, $EPOCHS epochs, seed $SEED, batches of $BATCH) on GPU $2, log $R/$NAME.log"
pids $BACK $NAME
